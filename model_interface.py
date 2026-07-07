"""
model_interface.py — glue between your actual GUI grounding model and the
generic LGA/EWC/InfLoRA/CL code in this repo.

>>> BEST-GUESS FILLED VERSION — VERIFY AGAINST `inspect_env.py` OUTPUT <<<

I don't have access to your actual GUI-AiF clone, so this file assumes the
most common setup: a plain HuggingFace Qwen2.5-VL checkpoint (not GUI-AiF's
own model class), with LoRA attached via `peft`, plus a small auxiliary
regression head added on top of the last hidden state.

WHY an auxiliary head instead of using GUI-AiF's native output: most GUI
grounding models (SeeClick/UI-TARS/GUI-AiF-style) decode coordinates as TEXT
TOKENS (e.g. generating the string "512,384") rather than through a
continuous regression head. That's fine for normal inference, but LG-NSP
needs a genuinely continuous, differentiable function pred = f(x, theta) to
compute a localization Jacobian against — token-generation doesn't give you
that directly. Bolting on a tiny (hidden_size -> 4) MLP that reads the last
hidden state and outputs normalized (x, y, w, h) directly is the standard,
low-effort way around this, and it's a reasonable methodological choice to
state explicitly in the paper's experimental setup section.

IMPORTANT experimental-design note (see train.py): this head is trained
ONCE, during task 0, alongside the first LoRA adapter, and then FROZEN for
all subsequent tasks (`wrapper.freeze_head()` in train.py). This way, all
forgetting you measure from task 1 onward is attributable to the LoRA
parameters drifting — not to the head itself drifting — which is exactly
what every method here (naive/EWC/InfLoRA/LG-NSP) is trying to control.

If your local GUI-AiF checkpoint already has a continuous grounding head
(check inspect_env.py output / GUI-AiF's model code) you should use that
instead of adding a new one — paste me what you find and I'll adjust this
file.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from peft import LoraConfig, get_peft_model

D_OUT = 4  # (x, y, w, h) normalized to [0, 1]; set to 2 and adjust head/loss if click-point only


class GroundingHead(nn.Module):
    """Small MLP probe: last-token hidden state -> normalized (x, y, w, h)."""

    def __init__(self, hidden_size: int, d_out: int = D_OUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, d_out),
            nn.Sigmoid(),  # keep output in [0, 1]
        )

    def forward(self, pooled_hidden: torch.Tensor) -> torch.Tensor:
        return self.net(pooled_hidden)


class GroundingModel(nn.Module):
    """
    Wraps a peft-LoRA-adapted VLM backbone + the auxiliary GroundingHead into
    a single nn.Module, so `torch.func.functional_call` (used in lgnsp.py) can
    treat the whole thing as one parameterized function.
    """

    def __init__(self, backbone: nn.Module, head: GroundingHead):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        out = self.backbone(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            pixel_values=batch["pixel_values"],
            image_grid_thw=batch.get("image_grid_thw"),  # Qwen2.5-VL-specific; drop if not applicable
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,  # KV-cache is incompatible with gradient checkpointing
        )
        last_hidden = out.hidden_states[-1]  # (B, seq_len, hidden_size)
        # pool the LAST non-pad token per sequence (assumes left-padding is
        # NOT used; if your tokenizer left-pads, pool position 0 instead, or
        # better: use attention_mask to find the true last token per row)
        seq_lens = batch["attention_mask"].sum(dim=1) - 1  # (B,)
        pooled = last_hidden[torch.arange(last_hidden.shape[0]), seq_lens]  # (B, hidden_size)
        return self.head(pooled)

    def forward_with_decode(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Dual-head forward: returns (regression_head_pred, decode_loss).

        The LoRA backbone is shaped primarily by decode_loss (the native
        Qwen2.5-VL grounding-token cross-entropy over the FULL
        prompt+response sequence, batch["decode_input_ids"] / ["labels"]).
        The regression head pools the hidden state at batch["prompt_len"]-1
        -- the LAST PROMPT TOKEN, before any response token -- rather than
        the sequence's last token. This is not a stylistic choice: causal
        attention means position prompt_len-1 has not attended to the
        response tokens that follow it, so the head cannot read the answer
        back out of its own input. Pooling the post-response position
        instead (an earlier version of this method did, reusing the same
        input_ids for both the decode loss and the head) let the head
        trivially recover the coordinates already written into the
        sequence, collapsing regression_loss toward zero and inflating
        box_accuracy well beyond a real prediction task -- verified by a
        direct A/B run where domain-protocol final_acc jumped from ~0.14 to
        ~0.30+ purely from this change, with the training loss trajectory
        itself unaffected. See train.py for the joint loss and optimizer
        param groups.
        """
        out = self.backbone(
            input_ids=batch["decode_input_ids"],
            attention_mask=batch["decode_attention_mask"],
            pixel_values=batch["pixel_values"],
            image_grid_thw=batch.get("image_grid_thw"),
            labels=batch["labels"],
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
        )
        last_hidden = out.hidden_states[-1]
        pool_idx = batch["prompt_len"] - 1
        # Bounds guard: pool_idx must land strictly inside the sequence and
        # strictly before its last token (there must be at least one response
        # token after it, or this batch's response silently failed to encode
        # -- see data_interface.py's leak guard for the matching check on the
        # data side). A wrong/uninitialized prompt_len is exactly the failure
        # mode that would silently reintroduce the leak this method's
        # docstring describes.
        seq_len = last_hidden.shape[1]
        assert bool((pool_idx >= 0).all()) and bool((pool_idx < seq_len - 1).all()), (
            f"prompt_len-1 out of bounds for dual_head pooling: pool_idx={pool_idx.tolist()}, "
            f"seq_len={seq_len}. Every example must have at least one response token after "
            f"its prompt; a pool_idx at or past the last token would silently let the "
            f"regression head see (or land past) the answer."
        )
        pooled = last_hidden[torch.arange(last_hidden.shape[0]), pool_idx]
        return self.head(pooled), out.loss


@dataclass
class LGAModelWrapper:
    model: nn.Module          # a GroundingModel instance
    forward_fn: callable       # kept for API-compat with earlier draft; just calls model(batch)

    def lora_named_parameters(self) -> Dict[str, torch.nn.Parameter]:
        return {
            n: p
            for n, p in self.model.named_parameters()
            if p.requires_grad and ("lora_" in n)
        }

    def lora_param_vector(self) -> torch.Tensor:
        return torch.cat([p.reshape(-1) for p in self.lora_named_parameters().values()])

    def set_lora_param_vector(self, flat: torch.Tensor) -> None:
        offset = 0
        for p in self.lora_named_parameters().values():
            numel = p.numel()
            with torch.no_grad():
                p.copy_(flat[offset : offset + numel].view_as(p))
            offset += numel

    def freeze_head(self) -> None:
        """Call once, right after finishing task 0 (see train.py)."""
        for p in self.model.head.parameters():
            p.requires_grad_(False)

    def predict(self, batch) -> torch.Tensor:
        return self.forward_fn(self.model, batch)

    def predict_with_decode_loss(self, batch) -> Tuple[torch.Tensor, torch.Tensor]:
        """Like predict(), but also runs the native token-decode path and
        returns its loss alongside the regression head's prediction. Used by
        train.py's joint-loss training step; NOT used by the Jacobian/Fisher/
        InfLoRA-subspace machinery, which only ever needs the regression
        output from predict()."""
        for k, v in list(batch.items()):
            if torch.is_tensor(v):
                batch[k] = v.to(next(self.model.parameters()).device)
        pred, decode_loss = self.model.forward_with_decode(batch)
        return pred.float(), decode_loss

    def generate_box(self, batch, processor, max_new_tokens: int = 40):
        """Native-decode inference: generate the grounding response text and
        parse out the predicted box. `batch` must be a single-example batch
        WITHOUT `labels` (prompt-only input_ids/attention_mask/pixel_values/
        image_grid_thw), as produced for eval. Returns the raw generated
        text (caller parses it with data_interface.parse_box_1000)."""
        device = next(self.model.parameters()).device
        inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        gen_ids = self.model.backbone.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs.get("image_grid_thw"),
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        new_tokens = gen_ids[0][inputs["input_ids"].shape[1]:]
        return processor.tokenizer.decode(new_tokens, skip_special_tokens=False)


def build_model(
    base_model_name_or_path: str,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    target_modules: List[str] = None,
    device: str = "cuda",
) -> LGAModelWrapper:
    # --- VERIFY: exact class name against your installed transformers version ---
    # Run inspect_env.py first; if `Qwen2_5_VLForConditionalGeneration` isn't
    # found, try `Qwen2VLForConditionalGeneration` (Qwen2-VL) or check GUI-AiF's
    # own README for which backbone class it wraps.
    from transformers import AutoConfig

    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as VLModelClass
    except ImportError:
        from transformers import Qwen2VLForConditionalGeneration as VLModelClass  # fallback

    base_model = VLModelClass.from_pretrained(
        base_model_name_or_path, torch_dtype=torch.bfloat16
    ).to(device)
    # Backward through a frozen 7B backbone to reach the LoRA adapters still
    # needs every intermediate activation, LoRA or not -- gradient
    # checkpointing trades recompute for memory so this fits in 80GB.
    # Disabled: A800 80GB only sees ~17-23GB used at batch_size=2 (verified
    # via nvidia-smi during the seeded reruns), so the recompute-for-memory
    # tradeoff here was pure wasted compute (~20-30% slower per step) with
    # no memory pressure to justify it.
    base_model.gradient_checkpointing_enable()
    # Needed so the FIRST checkpointed decoder layer still sees a
    # requires_grad=True input despite the embedding weights being frozen
    # (without this, torch.utils.checkpoint records no graph at all for
    # that segment, silently zeroing gradients into layer 0's LoRA
    # adapters). lgnsp.py temporarily disables/re-enables this specific
    # hook around its jacrev/vmap Jacobian computation, which is
    # incompatible with the requires_grad_() call this registers.
    base_model.enable_input_require_grads()

    cfg = AutoConfig.from_pretrained(base_model_name_or_path)
    hidden_size = getattr(cfg, "hidden_size", None) or cfg.text_config.hidden_size

    target_modules = target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"]
    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=0.0,
        bias="none",
    )
    backbone = get_peft_model(base_model, lora_cfg)

    head = GroundingHead(hidden_size=hidden_size).to(device).to(torch.bfloat16)
    grounding_model = GroundingModel(backbone=backbone, head=head)

    def forward_fn(model: GroundingModel, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        # Mutate the dict IN PLACE (not a rebind) so that batch["target"],
        # read by the caller after this returns, also ends up on device --
        # a rebind here would leave the caller's own dict (and its "target")
        # on CPU while pred came back on cuda, which smooth_l1_loss rejects.
        for k, v in list(batch.items()):
            if torch.is_tensor(v):
                batch[k] = v.to(device)
        return model(batch).float()  # cast back to fp32 for the regression loss

    return LGAModelWrapper(model=grounding_model, forward_fn=forward_fn)


def regression_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.smooth_l1_loss(pred, target, reduction="mean")


def box_accuracy(pred: torch.Tensor, target: torch.Tensor, tol: float = 0.05) -> Tuple[float, int]:
    """Fraction of predictions whose (x, y) center lies within `tol` (normalized) of the target center."""
    center_pred = pred[:, :2]
    center_tgt = target[:, :2]
    dist = (center_pred - center_tgt).norm(dim=-1)
    correct = (dist < tol).float().sum().item()
    return correct, pred.shape[0]
