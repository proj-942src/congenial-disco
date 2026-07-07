"""
cl_utils.py — shared continual-learning evaluation utilities.

Used by every experiment (E0/E1/E2/E5). Produces the CL accuracy matrix
A[i][j] = accuracy on task j, evaluated right after finishing training on
task i (only defined for j <= i). This is the single output format every
method in this repo is compared on.
"""

from dataclasses import dataclass, field
from typing import Callable, List, Sequence

import time

import numpy as np
import torch


@dataclass
class CLResult:
    method_name: str
    protocol: str  # "domain" or "resolution"
    A: np.ndarray = field(repr=False)  # (T, T) lower-triangular accuracy matrix

    @property
    def T(self) -> int:
        return self.A.shape[0]

    def final_acc(self) -> float:
        return float(self.A[self.T - 1, : self.T].mean())

    def forgetting(self) -> float:
        """Average of (best-seen-accuracy - final-accuracy) over all but the last task."""
        T = self.T
        if T <= 1:
            return 0.0
        vals = []
        for j in range(T - 1):
            best = max(self.A[i, j] for i in range(j, T))
            vals.append(best - self.A[T - 1, j])
        return float(np.mean(vals))

    def retention(self) -> List[float]:
        """Per-task retention RATIO: acc_after_all_tasks / acc_right_after_training_on_it.
        Sensitive to the denominator: two runs that end at the identical
        final accuracy for a task can get very different retention values
        if their initial accuracy on that task differed (small-N noise in
        the denominator gets amplified by the division). See
        backward_transfer() for a difference-based alternative that does
        not have this failure mode."""
        T = self.T
        out = []
        for j in range(T - 1):
            denom = self.A[j, j]
            out.append(float(self.A[T - 1, j] / denom) if denom > 1e-8 else float("nan"))
        return out

    def backward_transfer(self) -> List[float]:
        """Per-task BWT: acc_after_all_tasks - acc_right_after_training_on_it.
        Standard continual-learning metric (Lopez-Paz &amp; Ranzato, 2017).
        Unlike retention(), this is an absolute difference, so it is not
        distorted by a high or low initial accuracy: two runs ending at the
        same final accuracy always get the same BWT for that task,
        regardless of where they started."""
        T = self.T
        return [float(self.A[T - 1, j] - self.A[j, j]) for j in range(T - 1)]

    def summary(self) -> str:
        r = self.retention()
        bwt = self.backward_transfer()
        r_str = ", ".join(f"{x:.3f}" for x in r)
        bwt_str = ", ".join(f"{x:+.3f}" for x in bwt)
        return (
            f"[{self.method_name} | {self.protocol}] "
            f"final_acc={self.final_acc():.4f} forgetting={self.forgetting():.4f} "
            f"retention=[{r_str}] BWT=[{bwt_str}]"
        )


@torch.no_grad()
def evaluate_task(model, eval_fn: Callable, dataloader) -> float:
    """
    eval_fn(model, batch) -> (num_correct_or_score_sum, num_examples)
    Kept generic so you can swap in click-point-in-box accuracy, IoU@0.5, etc.
    """
    model.eval()
    total_score, total_n = 0.0, 0
    for batch in dataloader:
        score, n = eval_fn(model, batch)
        total_score += score
        total_n += n
    return total_score / max(total_n, 1)


def run_cl_protocol(
    method_name: str,
    protocol: str,
    task_train_fn: Callable[[int], None],
    task_eval_loaders: Sequence,
    eval_fn: Callable,
    model,
    verbose: bool = True,
) -> CLResult:
    """
    Generic driver: for each task index i in order, calls task_train_fn(i) to
    train on task i (this is where naive/EWC/InfLoRA/LG-NSP differ), then
    evaluates on all tasks 0..i and fills in A[i][j].

    task_train_fn is expected to internally handle whatever bookkeeping the
    specific method needs (e.g. updating Fisher/Jacobian subspaces after each
    task) — see train.py for how each method wires this up.
    """
    T = len(task_eval_loaders)
    A = np.zeros((T, T))
    for i in range(T):
        task_train_fn(i)
        for j in range(i + 1):
            acc = evaluate_task(model, eval_fn, task_eval_loaders[j])
            A[i, j] = acc
        if verbose:
            row = " ".join(f"acc{j}={A[i, j]:.4f}" for j in range(i + 1))
            print(f"[{time.strftime('%H:%M:%S')}] [{method_name}|{protocol}] after task {i}: {row}", flush=True)
    return CLResult(method_name=method_name, protocol=protocol, A=A)
