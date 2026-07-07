"""
geometry_analysis.py — E5 mechanism analysis.

Computes, for each consecutive task pair (i -> i+1):
  1. principal angles between the classification/EWC-style Fisher subspace
     and the localization Jacobian subspace (both the diagonal-Fisher
     version AND the fairer low-rank-empirical-Fisher G^T G version — see
     ewc.py for why both are provided).
  2. CKA similarity between intermediate-layer features before/after
     training on the new task.
  3. Grassmann distance between the two subspaces (a second, complementary
     way of quantifying "how misaligned" they are, in one number instead of
     `rank` angles).

Then correlates these geometry numbers against the retention numbers you
already have from E1 (see cl_utils.CLResult.retention()), to test whether
"more misaligned" tracks "more forgetting" — this is the core evidence for
the paper's central proposition, and it's an honest empirical question: if
the correlation isn't there, report that too (see proposal risk-mitigation
notes for how to frame a null result).
"""

from typing import List, Tuple

import numpy as np
import torch
from scipy.linalg import subspace_angles
from scipy.stats import pearsonr, spearmanr


def diag_fisher_to_subspace(fisher_diag: torch.Tensor, rank: int = 8) -> np.ndarray:
    """
    Turns a diagonal Fisher vector into a (rank, d) orthonormal basis by
    taking the top-`rank` coordinate directions (standard basis vectors at
    the indices of the largest Fisher values). This is the crude version —
    prefer the low-rank empirical Fisher (ewc.lowrank_fisher_subspace) for
    the actual principal-angle comparison; keep this one only as a baseline
    / sanity check since it's what a literal EWC implementation is doing
    under the hood.
    """
    d = fisher_diag.shape[0]
    idx = torch.argsort(fisher_diag, descending=True)[:rank].cpu().numpy()
    basis = np.zeros((rank, d))
    for i, j in enumerate(idx):
        basis[i, j] = 1.0
    return basis


def principal_angles_deg(basis_a: np.ndarray, basis_b: np.ndarray) -> np.ndarray:
    """basis_a, basis_b: (rank, d) orthonormal row bases. Returns angles in degrees."""
    angles_rad = subspace_angles(basis_a.T, basis_b.T)
    return np.degrees(angles_rad)


def random_subspace(dim: int, rank: int, seed: int) -> np.ndarray:
    """Returns a (rank, dim) random orthonormal basis (via QR of a Gaussian
    matrix), for use as a null-model control: if the diagonal-Fisher/
    low-rank-Fisher subspaces were no more aligned with the localization-
    Jacobian subspace than a subspace with no relationship to the model at
    all, that would undercut the mismatch claim. Comparing against several
    such random subspaces (different seeds) gives an empirical baseline for
    "how misaligned do two unrelated rank-`rank` subspaces of this
    dimensionality look by chance."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((dim, rank))
    q, _ = np.linalg.qr(g)
    return q[:, :rank].T  # (rank, dim)


def grassmann_distance(basis_a: np.ndarray, basis_b: np.ndarray) -> float:
    M = basis_a @ basis_b.T
    S = np.linalg.svd(M, compute_uv=False)
    S = np.clip(S, -1.0, 1.0)
    theta = np.arccos(S)
    return float(np.sqrt((theta**2).sum()))


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """X: (N, d1), Y: (N, d2) — features from the same N inputs, two different checkpoints/layers."""
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)
    hsic = (X.T @ Y).norm() ** 2
    norm_x = (X.T @ X).norm()
    norm_y = (Y.T @ Y).norm()
    return (hsic / (norm_x * norm_y + 1e-12)).item()


def correlate_geometry_with_forgetting(
    geometry_scores: List[float], forgetting_scores: List[float]
) -> Tuple[float, float, float, float]:
    """
    Returns (pearson_r, pearson_p, spearman_r, spearman_p) between a geometry
    misalignment score (e.g. mean principal angle, or Grassmann distance) and
    the observed retention drop for the same task pairs. Report both — with
    the handful of task pairs you'll realistically have (a handful of
    consecutive pairs per protocol), Spearman is more robust to outliers.
    """
    pr, pp = pearsonr(geometry_scores, forgetting_scores)
    sr, sp = spearmanr(geometry_scores, forgetting_scores)
    return pr, pp, sr, sp


def run_e5_report(
    task_pair_names: List[str],
    diag_fisher_subspaces: List[np.ndarray],
    lowrank_fisher_subspaces: List[np.ndarray],
    jacobian_subspaces: List[np.ndarray],
    retention_drops: List[float],
    n_random_trials: int = 3,
) -> None:
    """
    Convenience printer tying everything together. Call this once you have,
    for each consecutive task pair, the three subspaces (computed via
    ewc.diag_fisher + diag_fisher_to_subspace, ewc.lowrank_fisher_subspace,
    and lgnsp.compute_localization_jacobian + lgnsp.top_localization_subspace)
    and the corresponding retention drop from cl_utils.CLResult.retention().

    Also reports a random-subspace control: `n_random_trials` random
    orthonormal bases of the same rank and dimensionality, scored against
    each task pair's Jacobian subspace, to show how misaligned two
    unrelated subspaces look "by chance" -- the diagonal-Fisher angle
    should sit close to this random baseline if the mismatch is genuine,
    and the low-rank-Fisher angle should sit clearly below it.
    """
    print(f"{'pair':<12}{'angle(diagF,J)':<18}{'angle(lowrankF,J)':<20}{'grassmann(lowrankF,J)':<24}{'retention_drop'}")
    mean_angle_diag, mean_angle_lowrank, grass = [], [], []
    for name, Ud, Ul, Uj, drop in zip(
        task_pair_names, diag_fisher_subspaces, lowrank_fisher_subspaces, jacobian_subspaces, retention_drops
    ):
        a_diag = principal_angles_deg(Ud, Uj).mean()
        a_low = principal_angles_deg(Ul, Uj).mean()
        g = grassmann_distance(Ul, Uj)
        mean_angle_diag.append(a_diag)
        mean_angle_lowrank.append(a_low)
        grass.append(g)
        print(f"{name:<12}{a_diag:<18.2f}{a_low:<20.2f}{g:<24.3f}{drop:.4f}")

        dim = Uj.shape[1]
        rank = Uj.shape[0]
        random_angles = [
            principal_angles_deg(random_subspace(dim, rank, seed=1000 * i + 7), Uj).mean()
            for i in range(n_random_trials)
        ]
        print(f"  [random-subspace control, n={n_random_trials}] "
              f"angles={[f'{a:.2f}' for a in random_angles]}, "
              f"mean={np.mean(random_angles):.2f}")

    if len(retention_drops) >= 3:  # correlation is only meaningful with a few points
        for label, scores in [
            ("mean angle (diag Fisher vs J)", mean_angle_diag),
            ("mean angle (low-rank Fisher vs J)", mean_angle_lowrank),
            ("Grassmann distance (low-rank Fisher vs J)", grass),
        ]:
            pr, pp, sr, sp = correlate_geometry_with_forgetting(scores, retention_drops)
            print(f"\ncorrelation[{label} vs retention_drop]: pearson r={pr:.3f} (p={pp:.3f}), "
                  f"spearman r={sr:.3f} (p={sp:.3f})")
    else:
        print("\n(fewer than 3 task pairs — report the raw numbers above, skip formal correlation)")
