"""
Numpy-only toy sanity check for the LGA (Localization Geometry Alignment) pipeline.

No torch required. This does NOT replace the real GPU experiments — it's a minimal
synthetic simulation used only to verify that the core algorithmic logic (diagonal
Fisher, low-rank empirical Fisher G^T G, Jacobian-based subspace, principal angle,
null-space projection, naive-vs-projected retention) behaves the way the proposal
claims, before porting it to torch/peft on the real GUI grounding model.

Setup:
  - A single linear "backbone+adapter" model: pred = W @ x, where W is the only
    trainable parameter (stand-in for a LoRA delta).
  - Two "heads" sharing the same backbone:
      * a classification head (softmax over C classes) -> used to build the
        "generic PEFT-CL" baseline (EWC-LoRA-style diagonal Fisher, and a
        low-rank empirical Fisher G^T G), matching what EWC/InfLoRA-style
        methods would compute if grounding were treated as classification.
      * a localization head (regression to (x, y, w, h)) -> the actual task.
  - Three sequential "domains" with different input distributions simulate
    domain-in-flux.

What we check:
  1. Naive sequential fine-tuning forgets domain 1 after training on domain 3.
  2. The classification-Fisher null-space and the localization-Jacobian
     null-space are NOT well aligned (large principal angles) -- this is the
     "geometry mismatch" claim.
  3. Projecting new-domain gradients onto the *localization* Jacobian's
     approximate null-space (LG-NSP) retains domain-1 performance much better
     than naive fine-tuning, while projecting onto the *classification*
     Fisher's null-space (mimicking EWC/InfLoRA-style reasoning) helps much
     less.
"""

import numpy as np

rng = np.random.default_rng(0)

D_IN = 16      # input feature dim
D_OUT_LOC = 4  # (x, y, w, h)
D_OUT_CLS = 5  # number of pseudo-classes for the classification head

N_TRAIN = 200
N_EVAL = 200
N_DOMAINS = 3
LR = 0.05
EPOCHS = 60


# ---------------------------------------------------------------------------
# Synthetic domains: each domain has its own ground-truth linear map + a
# distinct input subspace, simulating "new domain arrives" (domain-in-flux).
# ---------------------------------------------------------------------------
def make_domain(seed):
    r = np.random.default_rng(seed)
    W_true = r.normal(scale=1.0, size=(D_OUT_LOC, D_IN))
    # each domain's inputs concentrate on a random low-rank subspace of R^D_IN
    basis = r.normal(size=(D_IN, 6))
    basis, _ = np.linalg.qr(basis)

    def sample(n):
        z = r.normal(size=(n, 6))
        X = z @ basis.T  # (n, D_IN), lives in a 6-dim subspace
        Y = X @ W_true.T + 0.01 * r.normal(size=(n, D_OUT_LOC))
        return X, Y

    return sample


domains = [make_domain(seed=100 + i) for i in range(N_DOMAINS)]


# ---------------------------------------------------------------------------
# Model: pred = W @ x  (W is the only trainable parameter, stand-in for LoRA)
# Localization loss: L2 regression on (x, y, w, h)
# Classification "head": softmax(C @ W @ x) with a FIXED random readout C,
# used only to build the generic-PEFT-CL statistics (Fisher etc.), exactly as
# EWC-LoRA/InfLoRA would if naively applied to a task that is "secretly" a
# regression problem.
# ---------------------------------------------------------------------------
C_readout = rng.normal(scale=1.0, size=(D_OUT_CLS, D_OUT_LOC))


def loc_pred(W, X):
    return X @ W.T  # (n, D_OUT_LOC)


def cls_logits(W, X):
    return loc_pred(W, X) @ C_readout.T  # (n, D_OUT_CLS)


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def loc_loss_and_grad(W, X, Y):
    pred = loc_pred(W, X)
    err = pred - Y                      # (n, D_OUT_LOC)
    loss = 0.5 * np.mean(np.sum(err ** 2, axis=1))
    grad = (err.T @ X) / X.shape[0]     # (D_OUT_LOC, D_IN) == dL/dW
    return loss, grad


def per_sample_loc_grad(W, X, Y):
    """Per-sample gradient dL_i/dW, flattened, shape (n, D_OUT_LOC*D_IN)."""
    pred = loc_pred(W, X)
    err = pred - Y  # (n, D_OUT_LOC)
    # dL_i/dW = outer(err_i, x_i)
    G = np.einsum("no,ni->noi", err, X)  # (n, D_OUT_LOC, D_IN)
    return G.reshape(X.shape[0], -1)


def per_sample_cls_grad(W, X, y_pseudo_labels):
    """Per-sample gradient of cross-entropy w.r.t. W, flattened."""
    logits = cls_logits(W, X)
    probs = softmax(logits)
    onehot = np.eye(D_OUT_CLS)[y_pseudo_labels]
    dlogits = probs - onehot                       # (n, D_OUT_CLS)
    # logits = (X @ W.T) @ C.T  => dlogits/dW involves C and X
    # dL_i/dW = C.T @ dlogits_i outer x_i  (shape D_OUT_LOC x D_IN)
    dloc = dlogits @ C_readout               # (n, D_OUT_LOC)
    G = np.einsum("no,ni->noi", dloc, X)
    return G.reshape(X.shape[0], -1)


def localization_jacobian(W, X):
    """
    J_i = d pred_i / d W, flattened per sample -> (n, D_OUT_LOC*D_IN) rows,
    but each sample contributes D_OUT_LOC rows (one per output coordinate).
    We stack them as (n*D_OUT_LOC, D_IN*D_OUT_LOC) for SVD.
    """
    n = X.shape[0]
    rows = []
    for i in range(n):
        x = X[i]
        for o in range(D_OUT_LOC):
            j = np.zeros((D_OUT_LOC, D_IN))
            j[o, :] = x
            rows.append(j.reshape(-1))
    return np.stack(rows, axis=0)  # (n*D_OUT_LOC, D_IN*D_OUT_LOC)


def top_subspace(mat, rank=6):
    U, S, Vt = np.linalg.svd(mat, full_matrices=False)
    return Vt[:rank]  # (rank, dim)


def project_out(vec_flat, basis):
    """Project vec_flat onto the null-space of `basis` (remove basis directions)."""
    coeff = basis @ vec_flat
    return vec_flat - basis.T @ coeff


def eval_loss(W, sample_fn):
    X, Y = sample_fn(N_EVAL)
    loss, _ = loc_loss_and_grad(W, X, Y)
    return loss


def train_sequential(method, rank=6, lam=50.0, verbose=False):
    """
    method in {"naive", "cls_fisher_nsp", "loc_jacobian_nsp", "loc_lowrank_fisher_nsp"}
    Returns the CL loss matrix A[i][j] (lower -> better retention; we report
    loss, not accuracy, so LOWER is better here).
    """
    W = np.zeros((D_OUT_LOC, D_IN))
    A = np.zeros((N_DOMAINS, N_DOMAINS))
    protect_bases = []  # list of (rank, dim) orthonormal bases to project out

    for d in range(N_DOMAINS):
        X, Y = domains[d](N_TRAIN)
        pseudo_labels = rng.integers(0, D_OUT_CLS, size=N_TRAIN)

        for epoch in range(EPOCHS):
            loss, grad = loc_loss_and_grad(W, X, Y)
            g_flat = grad.reshape(-1)

            if method == "naive":
                pass  # no protection
            elif protect_bases:
                combined = np.concatenate(protect_bases, axis=0)
                combined = top_subspace(combined, rank=min(rank * len(protect_bases), combined.shape[1] - 1))
                g_flat = project_out(g_flat, combined)

            W = W - LR * g_flat.reshape(D_OUT_LOC, D_IN)

        # after finishing domain d, build the protection subspace to carry forward
        if method == "cls_fisher_nsp":
            G = per_sample_cls_grad(W, X, pseudo_labels)      # classification-style gradients
            basis = top_subspace(G, rank=rank)
        elif method == "loc_jacobian_nsp":
            J = localization_jacobian(W, X[:30])              # small anchor subset, keep it cheap
            basis = top_subspace(J, rank=rank)
        elif method == "loc_lowrank_fisher_nsp":
            G = per_sample_loc_grad(W, X, Y)                   # low-rank empirical Fisher: G^T G's
            basis = top_subspace(G, rank=rank)                 # top eigenvectors == top singular vecs of G
        else:
            basis = None

        if basis is not None:
            protect_bases.append(basis)

        # evaluate on all domains seen so far
        for j in range(d + 1):
            A[d][j] = eval_loss(W, domains[j])

        if verbose:
            print(f"[{method}] after domain {d}: " + " ".join(f"L{j}={A[d][j]:.4f}" for j in range(d + 1)))

    return A


def retention_report(A):
    T = A.shape[0]
    final_row = A[T - 1]
    # "retention" for loss: how much the loss on domain j INCREASED after
    # training on later domains, relative to its loss right after domain j.
    diag = np.diag(A)
    increase = [(final_row[j] - diag[j]) for j in range(T - 1)]
    return increase  # smaller is better (less forgetting)


if __name__ == "__main__":
    print("=" * 70)
    print("1) Naive sequential fine-tuning (expect large forgetting on domain 0)")
    A_naive = train_sequential("naive", verbose=True)
    print("loss increase on old domains (naive):", retention_report(A_naive))

    print("\n" + "=" * 70)
    print("2) Classification-Fisher null-space projection (EWC/InfLoRA-style,")
    print("   built from a classification readout of the same features)")
    A_clsfisher = train_sequential("cls_fisher_nsp", verbose=True)
    print("loss increase on old domains (cls-Fisher NSP):", retention_report(A_clsfisher))

    print("\n" + "=" * 70)
    print("3) Low-rank empirical Fisher G^T G null-space projection")
    print("   (regression-loss gradients, still NOT the output Jacobian)")
    A_lowrank = train_sequential("loc_lowrank_fisher_nsp", verbose=True)
    print("loss increase on old domains (low-rank empirical Fisher NSP):", retention_report(A_lowrank))

    print("\n" + "=" * 70)
    print("4) Localization-Jacobian null-space projection (LG-NSP, ours)")
    A_locjac = train_sequential("loc_jacobian_nsp", verbose=True)
    print("loss increase on old domains (LG-NSP, ours):", retention_report(A_locjac))

    # ------------------------------------------------------------------
    # Geometry check: principal angles between the classification-Fisher
    # subspace and the localization-Jacobian subspace, computed at the
    # SAME parameter point (after domain 0), so the comparison is fair.
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("5) Principal angles between subspaces (geometry mismatch check)")
    from scipy.linalg import subspace_angles

    W0 = np.zeros((D_OUT_LOC, D_IN))
    X0, Y0 = domains[0](N_TRAIN)
    pseudo0 = rng.integers(0, D_OUT_CLS, size=N_TRAIN)
    for _ in range(EPOCHS):
        _, grad = loc_loss_and_grad(W0, X0, Y0)
        W0 = W0 - LR * grad

    G_cls = per_sample_cls_grad(W0, X0, pseudo0)
    G_reg = per_sample_loc_grad(W0, X0, Y0)
    J_loc = localization_jacobian(W0, X0[:30])

    U_cls = top_subspace(G_cls, rank=6).T          # classification Fisher subspace
    U_reg_fisher = top_subspace(G_reg, rank=6).T   # low-rank empirical Fisher (regression grad)
    U_jac = top_subspace(J_loc, rank=6).T          # true localization Jacobian subspace

    angles_cls_vs_jac = np.degrees(subspace_angles(U_cls, U_jac))
    angles_regfisher_vs_jac = np.degrees(subspace_angles(U_reg_fisher, U_jac))

    print("principal angles: classification-Fisher subspace vs Jacobian subspace (deg):")
    print(np.round(angles_cls_vs_jac, 1))
    print("principal angles: low-rank empirical-Fisher (regression grad) vs Jacobian subspace (deg):")
    print(np.round(angles_regfisher_vs_jac, 1))
    print("\n(interpretation: angles closer to 90 = more misaligned;")
    print(" expect classification-Fisher vs Jacobian to be MORE misaligned")
    print(" than regression-empirical-Fisher vs Jacobian, since the latter")
    print(" at least uses the correct loss, just not the correct curvature object.)")

    print("\n" + "=" * 70)
    print("SUMMARY (mean loss increase on old domains, lower = better retention)")
    print(f"  naive               : {np.mean(retention_report(A_naive)):.4f}")
    print(f"  cls-Fisher NSP       : {np.mean(retention_report(A_clsfisher)):.4f}")
    print(f"  low-rank Fisher NSP  : {np.mean(retention_report(A_lowrank)):.4f}")
    print(f"  LG-NSP (ours)        : {np.mean(retention_report(A_locjac)):.4f}")
