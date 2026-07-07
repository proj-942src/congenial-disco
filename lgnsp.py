"""
lgnsp.py — Localization-Geometry Null-space Projection (E2, our method).

Estimates the localization Jacobian J = d(pred)/d(theta_LoRA) on a small
anchor set, takes its top singular subspace (~ Gauss-Newton curvature
J^T J's top eigenspace), and projects new-task LoRA gradients onto the
approximate null-space of that subspace before each optimizer step.

Computes each output coordinate's gradient with a plain, separate
`backward()` call (D_OUT=4 per anchor) rather than `torch.func.jacrev`/
`vmap`. That's not just a style choice: on this model, jacrev's internal
vmap over the D_OUT one-hot vjps forces attention into a fallback ("math")
kernel that materializes the full O(seq_len^2) attention matrix for
backward instead of recomputing it (as the fused/flash kernel does),
inflating a single anchor's Jacobian from ~24GB to ~78GB and OOM'ing an
80GB GPU once the LoRA weights are no longer all-zero (i.e. after any
training has actually happened). Four independent backward() calls hit the
normal (non-vmap'd) attention backward path and stay flat around ~24GB
regardless of how many examples are processed, with the added benefit of
being fully compatible with gradient checkpointing (no need to disable it
or its input-require-grad hooks for this call, unlike the jacrev version).
"""

from typing import Dict, List

import torch

from model_interface import LGAModelWrapper, D_OUT


def _unflatten(flat: torch.Tensor, shapes: Dict[str, torch.Size], names: List[str]) -> Dict[str, torch.Tensor]:
    out = {}
    offset = 0
    for n in names:
        numel = shapes[n].numel()
        out[n] = flat[offset : offset + numel].view(shapes[n])
        offset += numel
    return out


def compute_localization_jacobian(
    wrapper: LGAModelWrapper, anchor_examples, max_anchor_samples: int = 32
) -> torch.Tensor:
    """
    Returns J with shape (n_anchors * D_OUT, d_lora): for each anchor sample,
    the D_OUT rows are d(pred_k)/d(theta_lora) for k in {x, y, w, h}.

    `anchor_examples`: a list of single-example dicts (as produced by
    data_interface._to_single_example_batch -- i.e. what las.py / train.py's
    anchor_pool already contains), OR a single such dict.
    """
    if isinstance(anchor_examples, dict):
        anchor_examples = [anchor_examples]
    anchor_examples = anchor_examples[:max_anchor_samples]

    lora_params = list(wrapper.lora_named_parameters().values())
    rows = []
    for example in anchor_examples:
        for o in range(D_OUT):
            wrapper.model.zero_grad(set_to_none=True)
            pred = wrapper.predict(example)  # re-forward each time; backward() frees the graph
            pred.reshape(-1)[o].backward(retain_graph=False)
            rows.append(torch.cat([
                (p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1))
                for p in lora_params
            ]))
    wrapper.model.zero_grad(set_to_none=True)
    return torch.stack(rows, dim=0)  # (n*D_OUT, d_lora)


def top_localization_subspace(J: torch.Tensor, rank: int = 8) -> torch.Tensor:
    # cusolver's Jacobi SVD driver (gesvdj) can raise CUSOLVER_STATUS_INVALID_VALUE
    # on these very "wide" (few rows, millions of columns) matrices even when
    # the input has no NaN/Inf -- doing the SVD on CPU sidesteps that driver-
    # specific issue entirely (the matrix has only a handful of rows, so this
    # is still fast; bf16 is also unsupported by CPU SVD, hence .float() too).
    U, S, Vt = torch.linalg.svd(J.float().cpu(), full_matrices=False)
    return Vt[:rank].to(J.device)  # (rank, d_lora)


def project_grad_onto_nullspace(grad_flat: torch.Tensor, subspace_bases: List[torch.Tensor]) -> torch.Tensor:
    """
    subspace_bases: list of (rank_t, d) orthonormal bases, one per previously
    seen task. We re-orthonormalize their union each call (cheap relative to
    the Jacobian computation itself) and project grad_flat onto the null-space.
    """
    if not subspace_bases:
        return grad_flat
    combined = torch.cat(subspace_bases, dim=0)  # (sum(rank_t), d)
    # re-orthonormalize the union via SVD to avoid double-counting overlapping directions.
    # CPU SVD sidesteps the same cusolver wide-matrix issue as top_localization_subspace().
    U, S, Vt = torch.linalg.svd(combined.float().cpu(), full_matrices=False)
    keep = (S > 1e-6).sum().item()
    basis = Vt[:keep].to(grad_flat.device)  # (keep, d)
    coeff = basis @ grad_flat
    return grad_flat - basis.T @ coeff


def apply_lgnsp_projection(wrapper: LGAModelWrapper, subspace_bases: List[torch.Tensor]) -> None:
    """Call after loss.backward(), before optimizer.step()."""
    lora_params = wrapper.lora_named_parameters()
    names = list(lora_params.keys())
    shapes = {n: p.shape for n, p in lora_params.items()}

    grad_flat = torch.cat([p.grad.reshape(-1) for p in lora_params.values()])
    projected = project_grad_onto_nullspace(grad_flat, subspace_bases)
    projected_dict = _unflatten(projected, shapes, names)

    for n, p in lora_params.items():
        p.grad.copy_(projected_dict[n])
