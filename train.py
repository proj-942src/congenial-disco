"""
train.py — MVP entrypoint tying together E0 (naive), E1 (EWC-LoRA, InfLoRA),
and E2 (LG-NSP, ours). AM-LoRA / I-LoRA and full GUI-AiF RFT reproduction are
intentionally NOT included here (phase-2 scope, per the reviewer's advice to
keep the first round small).

Usage (on your remote GPU box):

    python train.py --method naive      --protocol domain --data_root /path/to/screenspot
    python train.py --method ewc        --protocol domain --data_root /path/to/screenspot
    python train.py --method inflora    --protocol domain --data_root /path/to/screenspot
    python train.py --method lgnsp      --protocol domain --data_root /path/to/screenspot
    python train.py --method lgnsp      --protocol resolution --data_root /path/to/screenspot --anchor_strategy high_jacobian_norm

Before running: fill in model_interface.build_model() and the TWO TODOs in
data_interface.py (task list construction + dataloader construction) to
point at your actual GUI-AiF / ScreenSpot setup. Nothing in this file should
need to change once those two files are filled in.
"""

import argparse
import copy
import gc
import random
import time

import numpy as np
import torch


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

from model_interface import LGAModelWrapper, build_model, regression_loss, box_accuracy
from cl_utils import run_cl_protocol
from ewc import diag_fisher, lowrank_fisher_subspace, ewc_penalty
from inflora import compute_input_subspaces, project_lora_grad_inflora
from lgnsp import compute_localization_jacobian, top_localization_subspace, apply_lgnsp_projection
from las import STRATEGIES

# TODO: point this at your real data module (see data_interface.py stub).
from data_interface import (
    build_task_stream, LOSS_TARGET_KEY, parse_box_1000, point_in_box_acc, _get_processor,
)  # noqa: F401


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["naive", "ewc", "inflora", "lgnsp"], required=True)
    ap.add_argument("--protocol", choices=["domain", "resolution", "domain_fine"], required=True)
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--lora_rank", type=int, default=8)
    ap.add_argument("--subspace_rank", type=int, default=8)
    ap.add_argument("--anchor_k", type=int, default=10)
    ap.add_argument("--anchor_strategy", choices=list(STRATEGIES.keys()), default="high_jacobian_norm")
    ap.add_argument("--no_nsp", action="store_true",
                     help="E4 ablation: keep LAS anchor selection + anchor replay, but skip the "
                          "LG-NSP null-space gradient projection (plain joint fine-tuning on "
                          "current task + replayed anchors). Only meaningful with --method lgnsp.")
    ap.add_argument("--no_replay", action="store_true",
                     help="E6 control: keep LAS anchor selection AND LG-NSP projection, but skip "
                          "mixing past-task anchors into the training batch. Anchors are used only "
                          "to estimate the localization-Jacobian subspace after each task, then "
                          "discarded -- isolates LG-NSP's geometry-projection mechanism from anchor "
                          "replay, for a rehearsal-free comparison against InfLoRA (also a null-space "
                          "projection method, but built from an input-activation subspace instead of "
                          "the localization Jacobian). Only meaningful with --method lgnsp.")
    ap.add_argument("--run_tag", type=str, default="",
                     help="Appended to the method name in printed summaries and the saved "
                          "results_<method><run_tag>_<protocol>.npz filename, so ablation runs "
                          "(--no_nsp, --anchor_strategy random) don't overwrite the main E2 results.")
    ap.add_argument("--epochs_per_task", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=2)
    # 1e-4 made the GroundingHead's sigmoid output saturate (pred stuck
    # near a corner, grad_norm -> ~0) within 2 steps -- verified empirically
    # via diag_loss.py before this default was lowered.
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--ewc_lambda", type=float, default=1e4)
    ap.add_argument("--inflora_layers", nargs="*", default=None,
                     help="Names of LoRA-adapted linear layers to protect, e.g. "
                          "'model.layers.10.self_attn.q_proj'. Required for --method inflora.")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--checkpoint_dir", type=str, default=None,
                     help="If set, saves model.state_dict() after each task to "
                          "{checkpoint_dir}/task_{i}.pt (needed later for run_geometry_e5.py, "
                          "which expects an EWC run's checkpoints).")
    ap.add_argument("--seed", type=int, default=42,
                     help="Fixes LoRA A-matrix init, DataLoader shuffle order, and anchor "
                          "sampling so different --method runs are comparable on task 0, where "
                          "every method's code path is identical (no CL penalty/projection has "
                          "any history to act on yet) -- without a shared seed, task-0 accuracy "
                          "varies by random init/shuffle alone, confounding any later cross-"
                          "method comparison.")
    ap.add_argument("--dual_head", action="store_true",
                     help="Train the LoRA backbone primarily via the native Qwen2.5-VL "
                          "grounding-token decode loss (L_decode), with the existing regression "
                          "head kept trainable (small LR, --head_lr) as a differentiable probe "
                          "for LG-NSP's Jacobian only -- loss = L_decode + lambda_reg * L_reg. "
                          "Forgetting is then measured via generate()-based click accuracy "
                          "(point-in-box), not the regression head's fixed-radius box_accuracy. "
                          "Default OFF: without this flag, behavior is byte-for-byte identical "
                          "to every previously-reported result in this repo (regression-loss-only "
                          "training, head frozen after task 0, box_accuracy as the CL metric).")
    ap.add_argument("--lambda_reg", type=float, default=0.1,
                     help="Weight on the regression-head loss when --dual_head is set. 0.1 is a "
                          "safe default (decode loss dominates, head stays a lightweight probe); "
                          "see docs/dual_head_notes.md for the {0.05, 0.1, 0.3} sweep rationale.")
    ap.add_argument("--head_lr", type=float, default=4e-6,
                     help="LR for the regression head when --dual_head is set (much smaller than "
                          "--lr so the head tracks the backbone's current geometry without "
                          "dominating it). Unused when --dual_head is not set.")
    return ap.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_optimizer(wrapper: LGAModelWrapper, args):
    """Two param groups when --dual_head: LoRA at args.lr, the regression
    head at the much smaller args.head_lr so it tracks the backbone's
    current geometry without dominating it (see --dual_head help text).
    Identical to the pre-dual-head single-group optimizer otherwise."""
    lora_params = [p for n, p in wrapper.model.named_parameters() if p.requires_grad and "lora_" in n]
    if args.dual_head:
        head_params = list(wrapper.model.head.parameters())
        return torch.optim.AdamW([
            {"params": lora_params, "lr": args.lr},
            {"params": head_params, "lr": args.head_lr},
        ])
    return torch.optim.AdamW(
        [p for p in wrapper.model.parameters() if p.requires_grad], lr=args.lr
    )


def compute_step_loss(wrapper: LGAModelWrapper, batch, args):
    """loss, pred for one main-task training step. Under --dual_head, loss
    is L_decode (native grounding-token cross-entropy) + lambda_reg * L_reg
    (the existing regression-head loss, kept small so it stays a probe
    rather than shaping the backbone). Without --dual_head, identical to
    every previously-reported result: pure regression_loss."""
    if args.dual_head:
        pred, l_decode = wrapper.predict_with_decode_loss(batch)
        loss = l_decode + args.lambda_reg * regression_loss(pred, batch["target"])
    else:
        pred = wrapper.predict(batch)
        loss = regression_loss(pred, batch["target"])
    return loss, pred


def train_one_task(wrapper: LGAModelWrapper, loader, args, epochs: int):
    optimizer = make_optimizer(wrapper, args)
    wrapper.model.train()
    for epoch in range(epochs):
        loss_sum, n_steps = 0.0, 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss, _ = compute_step_loss(wrapper, batch, args)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in wrapper.model.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()
            loss_sum += loss.item()
            n_steps += 1
        _log(f"    epoch {epoch + 1}/{epochs}: avg_loss={loss_sum / max(n_steps, 1):.4f} ({n_steps} steps)")
    return optimizer


def main():
    args = parse_args()
    set_seed(args.seed)
    wrapper = build_model(args.base_model, lora_rank=args.lora_rank, device=args.device)

    _log(f"build_task_stream start (protocol={args.protocol})")
    task_stream = build_task_stream(args.data_root, protocol=args.protocol, model_path=args.base_model, batch_size=args.batch_size)
    # task_stream: list of dicts, each with at least
    #   {"name": str, "train_loader": DataLoader, "eval_loader": DataLoader,
    #    "anchor_pool": List[single-example batches]}
    for t in task_stream:
        _log(f"  stage {t['name']!r}: train={len(t['train_loader'].dataset)} "
             f"eval={len(t['eval_loader'].dataset)} anchors={len(t['anchor_pool'])}")
    _log("build_task_stream done")

    # ---- method-specific state kept across tasks ----
    ewc_fisher_list, ewc_star_list = [], []          # for --method ewc
    inflora_subspaces_over_time = []                 # for --method inflora
    lgnsp_subspace_bases = []                        # for --method lgnsp
    saved_anchor_pools = []                           # anchors kept from each finished task (for LAS)

    def task_train_fn(i: int):
        task = task_stream[i]
        loader = task["train_loader"]
        _log(f"=== task {i} ({task['name']!r}) start: method={args.method} ===")

        if args.method == "naive":
            train_one_task(wrapper, loader, args, args.epochs_per_task)

        elif args.method == "ewc":
            def step_with_ewc():
                optimizer = make_optimizer(wrapper, args)
                wrapper.model.train()
                for epoch in range(args.epochs_per_task):
                    loss_sum, n_steps = 0.0, 0
                    for batch in loader:
                        optimizer.zero_grad(set_to_none=True)
                        loss, pred = compute_step_loss(wrapper, batch, args)
                        loss = loss + ewc_penalty(wrapper, ewc_fisher_list, ewc_star_list, lam=args.ewc_lambda)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in wrapper.model.parameters() if p.requires_grad], max_norm=1.0
                        )
                        optimizer.step()
                        loss_sum += loss.item()
                        n_steps += 1
                    _log(f"    epoch {epoch + 1}/{args.epochs_per_task}: avg_loss={loss_sum / max(n_steps, 1):.4f} ({n_steps} steps)")

            step_with_ewc()
            # after training on this task: snapshot params + Fisher for future penalties
            _log("  computing diagonal Fisher for EWC penalty...")
            ewc_star_list.append(wrapper.lora_param_vector().detach().clone())
            fisher = diag_fisher(wrapper, task["anchor_pool"])
            ewc_fisher_list.append(fisher)
            _log("  Fisher computation done")

        elif args.method == "inflora":
            assert args.inflora_layers, "--inflora_layers is required for --method inflora"
            def step_with_inflora():
                optimizer = make_optimizer(wrapper, args)
                wrapper.model.train()
                for epoch in range(args.epochs_per_task):
                    loss_sum, n_steps = 0.0, 0
                    for batch in loader:
                        optimizer.zero_grad(set_to_none=True)
                        loss, pred = compute_step_loss(wrapper, batch, args)
                        loss.backward()
                        for subspaces in inflora_subspaces_over_time:
                            project_lora_grad_inflora(wrapper, subspaces, args.inflora_layers)
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in wrapper.model.parameters() if p.requires_grad], max_norm=1.0
                        )
                        optimizer.step()
                        loss_sum += loss.item()
                        n_steps += 1
                    _log(f"    epoch {epoch + 1}/{args.epochs_per_task}: avg_loss={loss_sum / max(n_steps, 1):.4f} ({n_steps} steps)")

            step_with_inflora()
            _log("  computing InfLoRA input-activation subspaces...")
            new_subspaces = compute_input_subspaces(
                wrapper, args.inflora_layers, task["anchor_pool"], rank=args.subspace_rank
            )
            inflora_subspaces_over_time.append(new_subspaces)
            _log("  InfLoRA subspace computation done")

        elif args.method == "lgnsp":
            # select anchors for THIS task's contribution to the protected subspace,
            # using whichever strategy was requested (random / high_loss / high_jacobian_norm)
            _log(f"  LAS anchor selection (strategy={args.anchor_strategy}, k={args.anchor_k})...")
            strategy_fn = STRATEGIES[args.anchor_strategy]
            anchors = strategy_fn(wrapper, task["anchor_pool"], args.anchor_k)
            saved_anchor_pools.append(anchors)
            _log(f"  LAS anchor selection done ({len(anchors)} anchors picked)")
            # high_jacobian_norm scores every anchor-pool candidate (up to
            # 300) via its own jacrev call, each of which peaks around 40GB+
            # allocated on this model -- that plateaus rather than growing,
            # but nothing brings it back down to baseline before training
            # starts, so step_with_lgnsp() below would otherwise begin from
            # an already-elevated baseline instead of the ~16GB a fresh
            # model uses.
            gc.collect()
            torch.cuda.empty_cache()

            # mix a small number of anchors from PAST tasks into this task's training data
            # -- unless --no_replay (E6): anchors are then used only to estimate
            # the Jacobian subspace below, never mixed into the training batch.
            past_anchors = [] if args.no_replay else [a for pool in saved_anchor_pools[:-1] for a in pool]
            _log(f"  replaying {len(past_anchors)} anchors from {len(saved_anchor_pools) - 1} past task(s), "
                 f"no_nsp={args.no_nsp}, no_replay={args.no_replay}")

            def step_with_lgnsp():
                optimizer = make_optimizer(wrapper, args)
                wrapper.model.train()
                for epoch in range(args.epochs_per_task):
                    loss_sum, n_steps = 0.0, 0
                    for batch in loader:
                        optimizer.zero_grad(set_to_none=True)
                        # Anchor replay stays on the plain regression_loss even
                        # under --dual_head: anchors exist specifically to
                        # protect the regression head's Jacobian-relevant
                        # geometry (LG-NSP's actual mechanism), not to teach
                        # the decode path -- see docs/dual_head_notes.md.
                        loss, pred = compute_step_loss(wrapper, batch, args)
                        # Backward the main-task loss and each anchor's replay
                        # loss SEPARATELY (gradients accumulate into .grad
                        # across multiple backward() calls, same result as
                        # summing them into one graph first) rather than
                        # summing every anchor's forward into one giant graph
                        # -- with up to 2*anchor_k anchors replayed by the
                        # last task, keeping all of their activations alive
                        # simultaneously OOM'd an 80GB GPU.
                        loss.backward()
                        for anchor in past_anchors:
                            pred_a = wrapper.predict(anchor)
                            loss_a = regression_loss(pred_a, anchor["target"]) / max(len(past_anchors), 1)
                            loss_a.backward()
                        if not args.no_nsp:
                            apply_lgnsp_projection(wrapper, lgnsp_subspace_bases)
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in wrapper.model.parameters() if p.requires_grad], max_norm=1.0
                        )
                        optimizer.step()
                        loss_sum += loss.item()
                        n_steps += 1
                    _log(f"    epoch {epoch + 1}/{args.epochs_per_task}: avg_loss={loss_sum / max(n_steps, 1):.4f} ({n_steps} steps)")

            step_with_lgnsp()
            gc.collect()
            torch.cuda.empty_cache()  # release cached blocks before jacrev's own allocations
            _log("  computing localization Jacobian for LG-NSP subspace...")
            J = compute_localization_jacobian(wrapper, anchors)  # list of single-example dicts
            basis = top_localization_subspace(J, rank=args.subspace_rank)
            lgnsp_subspace_bases.append(basis)
            _log("  localization Jacobian computation done")

        # Freeze the auxiliary GroundingHead after task 0, for EVERY method
        # -- UNLESS --dual_head, where the head must stay trainable (with its
        # own small LR, see make_optimizer) so it keeps tracking the
        # backbone's current localization geometry; a frozen head would drift
        # out of sync as the backbone changes under later tasks, making its
        # Jacobian stop reflecting the backbone's actual behavior. Under
        # --dual_head the isolation argument moves to the decode path
        # instead: forgetting is measured via the native token-decode head,
        # which has no separate trainable readout parameters at all (the
        # coordinates come directly from the backbone's own language head),
        # so decode-path forgetting is attributable to backbone drift by
        # construction, without needing a frozen probe.
        if i == 0 and not args.dual_head:
            wrapper.freeze_head()

        if args.checkpoint_dir:
            import os
            os.makedirs(args.checkpoint_dir, exist_ok=True)
            torch.save(wrapper.model.state_dict(), f"{args.checkpoint_dir}/task_{i}.pt")
            _log(f"  checkpoint saved to {args.checkpoint_dir}/task_{i}.pt")
        _log(f"=== task {i} ({task['name']!r}) done ===")

    if args.dual_head:
        # Primary CL metric under --dual_head: native token-decode click
        # accuracy (point-in-box), NOT the regression head's fixed-radius
        # box_accuracy -- see --dual_head help text and the "Freeze the
        # auxiliary GroundingHead" comment above for why.
        processor = _get_processor(args.base_model)

        def decode_eval_fn(model, batch):
            gen_text = wrapper.generate_box(batch, processor)
            pred_box = parse_box_1000(gen_text)
            correct = point_in_box_acc(pred_box, batch["bbox"], batch["W"], batch["H"])
            return correct, 1

        eval_loaders = [t["decode_eval_loader"] for t in task_stream]
        eval_fn = decode_eval_fn
    else:
        eval_loaders = [t["eval_loader"] for t in task_stream]
        eval_fn = lambda model, batch: box_accuracy(wrapper.predict(batch), batch["target"])

    method_label = f"{args.method}{args.run_tag}"
    result = run_cl_protocol(
        method_name=method_label,
        protocol=args.protocol,
        task_train_fn=task_train_fn,
        task_eval_loaders=eval_loaders,
        eval_fn=eval_fn,
        model=wrapper.model,
    )
    _log(result.summary())

    out_path = f"results_{method_label}_{args.protocol}.npz"
    np.savez(out_path, A=result.A)
    _log(f"saved accuracy matrix to {out_path}")



if __name__ == "__main__":
    main()
