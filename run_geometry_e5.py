"""
run_geometry_e5.py — E5 driver.

Run this AFTER you've run `train.py --method ewc` and `train.py --method
lgnsp` for a given protocol (they save the Fisher/Jacobian statistics you
need here). This script recomputes the three subspaces (diagonal Fisher,
low-rank empirical Fisher, localization Jacobian) at the checkpoint saved
after each task, computes principal angles / Grassmann distance between
them, and correlates against the retention drop you already measured in E1.

Usage:
    python run_geometry_e5.py --protocol domain --data_root /path/to/screenspot \
        --checkpoint_dir ./checkpoints_ewc --lgnsp_checkpoint_dir ./checkpoints_lgnsp
"""

import argparse

import numpy as np
import torch

from model_interface import build_model
from data_interface import build_task_stream
from ewc import diag_fisher, lowrank_fisher_subspace
from lgnsp import compute_localization_jacobian, top_localization_subspace
from geometry_analysis import diag_fisher_to_subspace, run_e5_report


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["domain", "resolution", "domain_fine"], required=True)
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--checkpoint_dir", type=str, required=True,
                     help="Directory with one checkpoint per task, saved during the EWC run "
                          "(you'll need to add checkpoint saving to train.py's task_train_fn "
                          "if it isn't there yet — one line: torch.save(wrapper.model.state_dict(), ...)).")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--ewc_results", type=str, default="results_ewc_domain.npz")
    return ap.parse_args()


def main():
    args = parse_args()
    wrapper = build_model(args.base_model, device="cuda")
    task_stream = build_task_stream(args.data_root, protocol=args.protocol, model_path=args.base_model, batch_size=2)

    ewc_A = np.load(args.ewc_results)["A"]
    T = len(task_stream)

    diag_subspaces, lowrank_subspaces, jac_subspaces = [], [], []
    pair_names, retention_drops = [], []

    for i in range(T - 1):
        ckpt_path = f"{args.checkpoint_dir}/task_{i}.pt"
        wrapper.model.load_state_dict(torch.load(ckpt_path, weights_only=True), strict=False)

        anchors = task_stream[i]["anchor_pool"]
        fisher_diag = diag_fisher(wrapper, anchors)
        diag_subspaces.append(diag_fisher_to_subspace(fisher_diag, rank=args.rank))
        lowrank_subspaces.append(lowrank_fisher_subspace(wrapper, anchors[:50], rank=args.rank).cpu().numpy())

        J = compute_localization_jacobian(wrapper, anchors[:32])  # list of single-example dicts
        jac_subspaces.append(top_localization_subspace(J, rank=args.rank).cpu().numpy())

        pair_names.append(f"{task_stream[i]['name']}->{task_stream[i+1]['name']}")
        best_seen = max(ewc_A[t, i] for t in range(i, T))
        retention_drops.append(best_seen - ewc_A[T - 1, i])

    run_e5_report(pair_names, diag_subspaces, lowrank_subspaces, jac_subspaces, retention_drops)


if __name__ == "__main__":
    main()
