"""
ewc.py — EWC-LoRA baseline (E1), with TWO curvature estimators:

  1. diag_fisher():      the usual EWC "empirical Fisher" diagonal approximation
                          (squared per-parameter gradient of the task loss,
                          averaged over anchor samples). Cheap, but Kunstner et
                          al. (NeurIPS 2019, "Limitations of the Empirical
                          Fisher Approximation") show this diagonal empirical
                          Fisher can be a poor proxy for the true curvature
                          away from convergence — exactly the continual-
                          learning regime we're in.

  2. lowrank_fisher():   a less crude version: stack the per-sample gradients
                          of the regression loss into a matrix G (N x d), and
                          use the top singular vectors of G as the protected
                          subspace. This is the "low-rank empirical Fisher
                          G^T G" version the reviewer suggested — it is a full
                          (non-diagonal) low-rank curvature estimate, which is
                          the fairer thing to compare against the localization
                          Jacobian subspace in E5 (both are then low-rank
                          subspaces of the same dimensionality, so principal
                          angles are an apples-to-apples comparison).

Both estimators only ever touch the LoRA parameters (not the full backbone),
so this stays cheap even for a multi-billion-parameter VLM.
"""

from typing import Dict, List

import torch

from model_interface import LGAModelWrapper, regression_loss


@torch.no_grad()
def _flatten_grads(named_grads: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([g.reshape(-1) for g in named_grads.values()])


def diag_fisher(wrapper: LGAModelWrapper, anchor_loader) -> torch.Tensor:
    """
    Standard EWC diagonal empirical Fisher: F_i ≈ mean over anchors of
    (dL/dtheta_i)^2. Returns a flat (d,) tensor aligned with
    wrapper.lora_param_vector() ordering.
    """
    params = list(wrapper.lora_named_parameters().values())
    fisher_sum = None
    n_batches = 0

    for batch in anchor_loader:
        wrapper.model.zero_grad(set_to_none=True)
        pred = wrapper.predict(batch)
        loss = regression_loss(pred, batch["target"])
        loss.backward()

        grad_flat = torch.cat([p.grad.detach().reshape(-1) for p in params])
        sq = grad_flat**2
        fisher_sum = sq if fisher_sum is None else fisher_sum + sq
        n_batches += 1

    return fisher_sum / max(n_batches, 1)


def lowrank_fisher_subspace(wrapper: LGAModelWrapper, anchor_loader, rank: int = 8) -> torch.Tensor:
    """
    Builds G (N x d): per-SAMPLE gradient of the regression loss w.r.t. LoRA
    params (not averaged over the batch), then returns the top-`rank`
    right-singular vectors of G (i.e. the eigenvectors of G^T G with the
    largest eigenvalues) as a (rank, d) orthonormal basis.

    NOTE: this requires per-sample gradients. If your batch size for anchors
    is small (which it should be — anchors are meant to be a handful of
    samples, see las.py), the simplest correct approach is a python loop with
    batch_size=1. For larger anchor sets, switch to `torch.func.vmap` +
    `torch.func.grad` for a vectorized per-sample gradient, mirroring the
    Jacobian computation in lgnsp.py.
    """
    params = list(wrapper.lora_named_parameters().values())
    per_sample_grads: List[torch.Tensor] = []

    for sample in anchor_loader:  # expects an iterable of single-example batches
        wrapper.model.zero_grad(set_to_none=True)
        pred = wrapper.predict(sample)
        loss = regression_loss(pred, sample["target"])
        loss.backward()
        g = torch.cat([p.grad.detach().reshape(-1) for p in params])
        per_sample_grads.append(g)

    G = torch.stack(per_sample_grads, dim=0).float()  # (N, d) -- fp32 for SVD (bf16 unsupported)
    # top-`rank` right singular vectors of G == eigenvectors of G^T G (largest eigenvalues).
    # CPU SVD sidesteps a cusolver gesvdj issue on these very "wide" (few rows,
    # millions of columns) matrices -- see lgnsp.top_localization_subspace.
    U, S, Vt = torch.linalg.svd(G.cpu(), full_matrices=False)
    return Vt[:rank].to(G.device)  # (rank, d)


def ewc_penalty(
    wrapper: LGAModelWrapper,
    fisher_list: List[torch.Tensor],
    star_params_list: List[torch.Tensor],
    lam: float = 1e4,
) -> torch.Tensor:
    """
    Standard EWC quadratic penalty using whichever Fisher list you pass in
    (one entry per previously-seen task). `star_params_list[t]` is the flat
    LoRA parameter vector right after finishing task t.
    """
    current = wrapper.lora_param_vector()
    penalty = current.new_zeros(())
    for fisher, star in zip(fisher_list, star_params_list):
        penalty = penalty + (fisher * (current - star) ** 2).sum()
    return lam * penalty
