"""
las.py — Localization Anchor Set selection (E2 / E4 ablation).

Per the reviewer's simplification: ship three cheap strategies first, and
only build the full "marginal contribution to the Jacobian subspace" greedy
selection (commented out at the bottom) once `random` vs `high_jacobian_norm`
has shown LAS beats random selection at all. Don't over-engineer this before
you know the effect exists.

  - random:            uniform sample from the candidate pool. The control.
  - high_loss:         samples with the largest current regression loss.
                        Cheap (one forward pass), a reasonable "hard example"
                        proxy that doesn't need any Jacobian machinery.
  - high_jacobian_norm: samples whose localization-Jacobian row norm is
                        largest, i.e. small parameter perturbations move
                        their prediction the most. This is the version that
                        is actually aligned with what LG-NSP protects, so it
                        should — if the hypothesis is right — outperform the
                        other two.
"""

import random
from typing import List

import torch

from model_interface import LGAModelWrapper, regression_loss
from lgnsp import compute_localization_jacobian


def select_random(candidate_pool: List, k: int) -> List:
    return random.sample(candidate_pool, k)


@torch.no_grad()
def select_high_loss(wrapper: LGAModelWrapper, candidate_pool: List, k: int) -> List:
    # eval() disables dropout: this is a scoring pass, not training, and
    # (with a fixed random seed) leaving the model in train() mode here
    # consumes RNG state that a method with no anchor-selection step
    # (naive, EWC, InfLoRA) never touches, silently desynchronizing task-0
    # results across methods that should be code-path-identical there.
    wrapper.model.eval()
    scored = []
    for sample in candidate_pool:
        pred = wrapper.predict(sample)
        loss = regression_loss(pred, sample["target"]).item()
        scored.append((loss, sample))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [s for _, s in scored[:k]]


def select_high_jacobian_norm(wrapper: LGAModelWrapper, candidate_pool: List, k: int) -> List:
    """
    Computes each candidate's own localization-Jacobian row-norm (treating it
    as a single-example anchor batch) and keeps the top-k. This does one
    Jacobian call per candidate — fine for a pool of a few hundred, but if
    your candidate pool is large, first sub-sample a few hundred candidates
    with select_random(), then rank only within that subset.
    """
    # See select_high_loss above for why eval() matters here beyond the
    # obvious (dropout, if any, would otherwise consume RNG state that
    # methods without an anchor-selection step never touch).
    wrapper.model.eval()
    scored = []
    for sample in candidate_pool:
        # `sample` is already a single-example dict (from
        # data_interface._to_single_example_batch); pass it straight
        # through. The old `v[:1]` slice here was wrong for pixel_values
        # (shape (num_patches, dim), no batch dim) -- it kept only the
        # first patch and threw away the rest of the image.
        J = compute_localization_jacobian(wrapper, sample, max_anchor_samples=1)
        scored.append((J.norm().item(), sample))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [s for _, s in scored[:k]]


STRATEGIES = {
    "random": lambda wrapper, pool, k: select_random(pool, k),
    "high_loss": select_high_loss,
    "high_jacobian_norm": select_high_jacobian_norm,
}


# ---------------------------------------------------------------------------
# Phase-2 (not needed for the MVP): true marginal-contribution greedy
# selection against the Jacobian subspace, as originally sketched in the
# implementation guide. Only build this once E2 shows high_jacobian_norm
# clearly beats random — otherwise it's engineering effort spent on a
# refinement of an unproven effect.
# ---------------------------------------------------------------------------
# def select_marginal_contribution(wrapper, candidate_pool, k, rank=8): ...
