from dataclasses import dataclass
import time

import numpy as np
import scipy.sparse as sp

from scipy.linalg import eigh
from scipy.stats import spearmanr, kendalltau
from sklearn.cluster import MiniBatchKMeans, kmeans_plusplus
from sklearn.metrics.pairwise import euclidean_distances


@dataclass
class Config:
    method: str = "clfs"
    landmarks: int = 256
    rank: int = 64
    k0: int = 8
    kmax: int = 20
    step: int = 4
    strategy: str = "minibatch"
    refinement: str = "sensitivity"
    local_sigma: bool = True
    bandwidth_multiplier: float = 1.0
    tolerance: float = 0.005
    seed: int = 42
    block: int = 512
    feature_block: int = 256
    refine_fraction: float = 0.25
    delta: float = 1e-12


def dense(X):
    return X.toarray() if sp.issparse(X) else np.asarray(X)


def distances(X, Y):
    return np.maximum(
        euclidean_distances(X, Y, squared=True), 0
    )



def bandwidth(X, seed=42, pairs=20000):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    d = X.shape[1]

    a = rng.integers(0, n, pairs)
    b = rng.integers(0, n, pairs)

    output = np.empty(pairs, dtype=np.float64)

    block = min(
        1024,
        max(1, 2000000 // max(d, 1))
    )

    for i in range(0, pairs, block):
        j = min(i + block, pairs)

        diff = X[a[i:j]] - X[b[i:j]]

        if sp.issparse(diff):
            output[i:j] = np.asarray(
                diff.multiply(diff).sum(axis=1)
            ).ravel()

        else:
            output[i:j] = np.einsum(
                "ij,ij->i", diff, diff
            )

    valid = output[output > 0]

    return max(
        float(np.median(valid))
        if valid.size else 1.0,
        1e-12
    )


def kernel(D2, sigma2):
    return np.exp(-D2 / max(sigma2, 1e-12))


def landmarks(X, cfg):
    n = X.shape[0]
    m = min(cfg.landmarks, n)
    rng = np.random.default_rng(cfg.seed)

    if cfg.strategy == "random":
        ids = rng.choice(n, m, replace=False)
        return dense(X[ids])

    if cfg.strategy == "kmeans++":
        A, _ = kmeans_plusplus(
            X, n_clusters=m, random_state=cfg.seed
        )
        return A

    if cfg.strategy in ("minibatch", "minibatch_random"):
        model = MiniBatchKMeans(
            n_clusters=m,
            random_state=cfg.seed,
            init=(
                "random"
                if cfg.strategy == "minibatch_random"
                else "k-means++"
            ),
            batch_size=min(4096, n),
            n_init=3,
            max_iter=100
        )
        model.fit(X)
        return model.cluster_centers_

    if cfg.strategy == "farthest":
        ids = [int(rng.integers(n))]
        nearest = distances(X, X[ids]).ravel()

        for _ in range(1, m):
            nearest[ids] = -1
            j = int(np.argmax(nearest))
            ids.append(j)
            nearest = np.minimum(
                nearest,
                distances(X, X[[j]]).ravel()
            )

        return dense(X[ids])

    raise NotImplementedError(cfg.strategy)


def nearest_anchors(X, A, k, block=512):
    n = X.shape[0]
    k = min(k, A.shape[0])

    indices = np.empty((n, k), dtype=np.int32)
    values = np.empty((n, k), dtype=np.float64)

    for i in range(0, n, block):
        j = min(i + block, n)

        D = distances(X[i:j], A)
        ids = np.argpartition(D, k - 1, axis=1)[:, :k]

        vals = np.take_along_axis(D, ids, axis=1)
        order = np.argsort(vals, axis=1)

        indices[i:j] = np.take_along_axis(
            ids, order, axis=1
        )
        values[i:j] = np.take_along_axis(
            vals, order, axis=1
        )

    return indices, values


def assignment(ids, d2, widths, m, sigma2, local):
    n, kmax = ids.shape

    widths = np.clip(
        np.asarray(widths, dtype=np.int32), 1, kmax
    )

    mask = np.arange(kmax)[None, :] < widths[:, None]

    if local:
        scale = np.maximum(
            d2[np.arange(n), widths - 1],
            1e-12
        )[:, None]
    else:
        scale = sigma2

    weights = np.exp(
        np.clip(-d2 / scale, -700, 0)
    )

    weights *= mask
    weights /= np.maximum(
        weights.sum(axis=1, keepdims=True),
        1e-300
    )

    rows = np.broadcast_to(
        np.arange(n)[:, None], ids.shape
    )

    Z = sp.csr_matrix(
        (
            weights[mask],
            (rows[mask], ids[mask])
        ),
        shape=(n, m)
    )

    Z.eliminate_zeros()
    return Z


def spectral_factor(A, sigma2, q, inverse=False):
    B = kernel(distances(A, A), sigma2)

    vals, U = eigh(B)

    order = np.argsort(vals)[::-1]
    order = order[:min(q, len(vals))]

    vals = vals[order]
    U = U[:, order]

    threshold = max(
        float(np.max(vals)) * 1e-10,
        1e-12
    )

    keep = vals > threshold

    vals = vals[keep]
    U = U[:, keep]

    if inverse:
        return U / np.sqrt(vals)[None, :]

    return U * np.sqrt(vals)[None, :]



def weighted_moments(X, degree):
    degree = np.asarray(
        degree, dtype=np.float64
    ).ravel()

    total = degree.sum()

    if total <= 0:
        raise ValueError("Non-positive total degree")

    d = X.shape[1]

    mean = np.zeros(d, dtype=np.float64)
    variance = np.zeros(d, dtype=np.float64)

    block = min(
        128,
        max(1, 4000000 // max(X.shape[0], 1))
    )

    for a in range(0, d, block):
        b = min(a + block, d)

        V = X[:, a:b]

        mu = np.asarray(
            V.T @ degree
        ).ravel() / total

        if sp.issparse(V):
            second = np.asarray(
                V.multiply(V).T @ degree
            ).ravel()

        else:
            second = np.asarray(
                (V * V).T @ degree
            ).ravel()

        mean[a:b] = mu

        variance[a:b] = np.maximum(
            second - total * mu**2,
            0
        )

    return mean, variance


def scores_factor(X, Z, F, cfg):
    """
    W = Z F F^T Z^T

    Computes feature scores without materializing W.
    """

    n, d = X.shape

    mass = np.asarray(Z.sum(axis=0)).ravel()

    degree = np.asarray(
        Z @ (F @ (F.T @ mass))
    ).ravel()

    if np.min(degree) < -1e-9:
        raise ValueError("Negative approximate degree")

    degree = np.maximum(degree, 0)

    mean, variance = weighted_moments(X, degree)

    energy = np.empty(d, dtype=np.float64)

    for i in range(0, d, cfg.feature_block):
        j = min(i + cfg.feature_block, d)

        G = dense(Z.T @ X[:, i:j])

        G -= mass[:, None] * mean[None, i:j]

        P = F.T @ G

        affinity = np.sum(P * P, axis=0)

        energy[i:j] = variance[i:j] - affinity

    scores = energy / (variance + cfg.delta)

    scores[variance <= cfg.delta] = np.nan

    return {
        "scores": scores,
        "energy": energy,
        "variance": variance,
        "degree": degree,
        "mean": mean
    }


def exact_ls(X, cfg, device="cpu"):
    """
    Exact dense-RBF reference evaluated in row blocks.
    Uses float64 arithmetic.

    Time remains quadratic in sample count.
    """

    n, d = X.shape

    sigma2 = (
        bandwidth(X, cfg.seed)
        * cfg.bandwidth_multiplier**2
    )

    degree = np.zeros(n, dtype=np.float64)
    affinity = np.zeros(d, dtype=np.float64)

    if device == "cuda" and not sp.issparse(X):
        import torch

        T = torch.as_tensor(
            X, dtype=torch.float64, device="cuda"
        )

        norms = (T * T).sum(dim=1)

        for i in range(0, n, cfg.block):
            j = min(i + cfg.block, n)

            D = (
                norms[i:j, None]
                + norms[None, :]
                - 2 * T[i:j] @ T.T
            ).clamp_min_(0)

            W = torch.exp(-D / sigma2)

            degree[i:j] = (
                W.sum(dim=1).cpu().numpy()
            )

            for a in range(0, d, cfg.feature_block):
                b = min(a + cfg.feature_block, d)

                V = W @ T[:, a:b]

                affinity[a:b] += (
                    (T[i:j, a:b] * V)
                    .sum(dim=0).cpu().numpy()
                )

            del W, D

        del T

    else:
        for i in range(0, n, cfg.block):
            j = min(i + cfg.block, n)

            W = kernel(
                distances(X[i:j], X), sigma2
            )

            degree[i:j] = W.sum(axis=1)

            for a in range(0, d, cfg.feature_block):
                b = min(a + cfg.feature_block, d)

                XB = X[:, a:b]

                V = (
                    XB.T @ W.T
                ).T if sp.issparse(XB) else W @ XB

                affinity[a:b] += np.sum(
                    dense(XB[i:j]) * V,
                    axis=0
                )

    mean, variance = weighted_moments(X, degree)

    centered_affinity = (
        affinity - degree.sum() * mean**2
    )

    energy = variance - centered_affinity

    scores = energy / (variance + cfg.delta)
    scores[variance <= cfg.delta] = np.nan

    return {
        "scores": scores,
        "energy": energy,
        "variance": variance,
        "degree": degree,
        "mean": mean,
        "sigma2": sigma2
    }


def top_set(scores, k):
    scores = np.asarray(scores)
    valid = np.flatnonzero(np.isfinite(scores))

    order = valid[
        np.argsort(scores[valid], kind="stable")
    ]

    return order[:min(k, len(order))]


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)


def sensitivity(X, Z, result, ids, widths, cfg):
    n, d = X.shape

    valid = np.flatnonzero(
        np.isfinite(result["scores"])
    )

    if not valid.size:
        return np.zeros(n)

    order = top_set(
        result["scores"],
        min(60, valid.size)
    )

    # Candidate features near the top-50 boundary.
    selected = order[max(0, len(order) - 20):]

    XF = dense(X[:, selected])

    mass = np.asarray(Z.sum(axis=0)).ravel()

    averages = dense(Z.T @ XF)
    averages /= np.maximum(
        mass[:, None], 1e-12
    )

    denominator = np.maximum(
        result["variance"][selected],
        cfg.delta
    )

    priority = np.zeros(n)

    for a in range(0, n, cfg.block):
        b = min(a + cfg.block, n)

        rows = np.arange(a, b)

        for k in range(ids.shape[1]):
            active = widths[rows] > k

            if not active.any():
                continue

            r = rows[active]
            anchor = ids[r, k]

            w = np.asarray(
                Z[r, anchor]
            ).ravel()

            diff = XF[r] - averages[anchor]

            priority[r] += w * np.sum(
                diff**2 / denominator,
                axis=1
            )

    return priority


def approximate_ls(X, cfg):
    start = time.perf_counter()
    timing = {}

    sigma2 = (
        bandwidth(X, cfg.seed)
        * cfg.bandwidth_multiplier**2
    )

    t = time.perf_counter()
    A = landmarks(X, cfg)
    timing["landmarks"] = time.perf_counter() - t

    n = X.shape[0]
    m = A.shape[0]

    t = time.perf_counter()

    if cfg.method == "anchor":
        F = np.eye(m)
    else:
        F = spectral_factor(
            A, sigma2, cfg.rank,
            inverse=(cfg.method == "nystrom")
        )

    timing["spectral"] = time.perf_counter() - t

    if cfg.method == "nystrom":
        # Standard Nyström C B^dagger C^T.
        # This version retains the full C matrix.
        t = time.perf_counter()

        C = np.empty((n, m), dtype=np.float64)

        for i in range(0, n, cfg.block):
            j = min(i + cfg.block, n)

            C[i:j] = kernel(
                distances(X[i:j], A),
                sigma2
            )

        timing["kernel"] = time.perf_counter() - t

        t = time.perf_counter()

        result = scores_factor(X, C, F, cfg)

        timing["scoring"] = time.perf_counter() - t

        result.update({
            "timing": timing,
            "runtime": time.perf_counter() - start,
            "graph_bytes": C.nbytes + F.nbytes,
            "history": [],
            "landmarks": m
        })

        return result

    t = time.perf_counter()

    ids, d2 = nearest_anchors(
        X, A, cfg.kmax, cfg.block
    )

    timing["kernel"] = time.perf_counter() - t

    widths = np.full(
        n, min(cfg.k0, m), dtype=np.int32
    )

    history = []
    rng = np.random.default_rng(cfg.seed)

    previous = None
    scoring_time = 0.0
    refinement_time = 0.0

    max_steps = (
        int(np.ceil(
            max(cfg.kmax - cfg.k0, 0)
            / max(cfg.step, 1)
        ))
        * int(np.ceil(
            1 / max(cfg.refine_fraction, 1e-6)
        ))
    )

    if cfg.refinement == "none":
        max_steps = 0

    for iteration in range(max_steps + 1):
        t = time.perf_counter()

        Z = assignment(
            ids, d2, widths, m,
            sigma2, cfg.local_sigma
        )

        result = scores_factor(X, Z, F, cfg)

        scoring_time += time.perf_counter() - t

        scores = result["scores"]

        change = None
        overlap = None

        if previous is not None:
            valid = (
                np.isfinite(previous)
                & np.isfinite(scores)
            )

            if valid.any():
                change = float(
                    np.max(
                        np.abs(
                            scores[valid] - previous[valid]
                        )
                    )
                )

            overlap = jaccard(
                top_set(previous, 50),
                top_set(scores, 50)
            )

        history.append({
            "iteration": iteration,
            "nnz": int(Z.nnz),
            "mean_width": float(widths.mean()),
            "max_width": int(widths.max()),
            "score_change": change,
            "top50_stability": overlap,
            "scores": scores.copy()
        })

        if iteration == max_steps:
            break

        if (
            change is not None
            and change <= cfg.tolerance
            and overlap == 1.0
        ):
            break

        eligible = np.flatnonzero(
            widths < min(cfg.kmax, m)
        )

        if not eligible.size:
            break

        t = time.perf_counter()

        if cfg.refinement == "random":
            priority = rng.random(n)

        elif cfg.refinement == "distance":
            priority = d2[:, 0]

        elif cfg.refinement == "residual":
            priority = d2[
                np.arange(n),
                np.minimum(widths, ids.shape[1]) - 1
            ]

        elif cfg.refinement == "sensitivity":
            priority = sensitivity(
                X, Z, result, ids, widths, cfg
            )

        else:
            raise NotImplementedError(cfg.refinement)

        count = min(
            len(eligible),
            max(1, int(n * cfg.refine_fraction))
        )

        selected = eligible[
            np.argsort(
                priority[eligible],
                kind="stable"
            )[-count:]
        ]

        previous = scores.copy()

        widths[selected] = np.minimum(
            widths[selected] + cfg.step,
            min(cfg.kmax, m)
        )

        refinement_time += time.perf_counter() - t

    timing["scoring"] = scoring_time
    timing["refinement"] = refinement_time

    result.update({
        "timing": timing,
        "runtime": time.perf_counter() - start,
        "graph_bytes": (
            Z.data.nbytes
            + Z.indices.nbytes
            + Z.indptr.nbytes
            + F.nbytes
        ),
        "history": history,
        "landmarks": m,
        "nnz": int(Z.nnz),
        "mean_width": float(widths.mean())
    })

    return result


def compare(reference, candidate):
    a = np.asarray(reference)
    b = np.asarray(candidate)

    valid = np.isfinite(a) & np.isfinite(b)

    a, b = a[valid], b[valid]

    if len(a) < 2:
        return {"valid_features": len(a)}

    out = {
        "valid_features": len(a),
        "spearman": float(
            spearmanr(a, b).statistic
        ),
        "kendall": float(
            kendalltau(a, b).statistic
        ),
        "score_mae": float(
            np.mean(np.abs(a - b))
        ),
        "score_rmse": float(
            np.sqrt(np.mean((a - b)**2))
        ),
        "score_relative_l2": float(
            np.linalg.norm(a - b)
            / max(np.linalg.norm(a), 1e-12)
        )
    }

    for k in (20, 50, 100, 200):
        if k >= len(a):
            continue

        aa = top_set(a, k)
        bb = top_set(b, k)

        out[f"jaccard_{k}"] = jaccard(aa, bb)

        out[f"precision_{k}"] = (
            len(set(aa) & set(bb)) / k
        )

    for fraction in (0.05, 0.10, 0.20, 0.50):
        k = max(1, int(len(a) * fraction))

        out[f"jaccard_fraction_{fraction}"] = (
            jaccard(top_set(a, k), top_set(b, k))
        )

    return out


def certificate_diagnostic(reference, candidate, delta=1e-12):
    """
    Oracle feature-subspace diagnostic.

    Uses exact energies and centered variances.
    Not a scalable independently available certificate.
    """

    E = np.asarray(reference["energy"])
    V = np.asarray(reference["variance"]) + delta

    Eh = np.asarray(candidate["energy"])
    Vh = np.asarray(candidate["variance"]) + delta

    exact = np.asarray(reference["scores"])
    approx = np.asarray(candidate["scores"])

    valid = (
        np.isfinite(exact)
        & np.isfinite(approx)
        & (E > 1e-10)
        & (Eh >= 0)
        & (V > delta)
        & (Vh > delta)
    )

    if not valid.any():
        return {"applicable": False}

    eL = float(
        np.max(np.abs(Eh[valid] / E[valid] - 1))
    )

    eD = float(
        np.max(np.abs(Vh[valid] / V[valid] - 1))
    )

    out = {
        "type": "oracle_featurewise_diagnostic",
        "epsilon_L": eL,
        "epsilon_D": eD,
        "applicable": eL < 1 and eD < 1,
        "valid_features": int(valid.sum()),
        "excluded_features": int((~valid).sum())
    }

    if not out["applicable"]:
        return out

    lower = approx * (1 - eD) / (1 + eL)
    upper = approx * (1 + eD) / (1 - eL)

    covered = (
        (exact[valid] >= lower[valid] - 1e-10)
        & (exact[valid] <= upper[valid] + 1e-10)
    )

    out["interval_coverage"] = float(
        covered.mean()
    )

    out["mean_interval_width"] = float(
        np.mean(upper[valid] - lower[valid])
    )

    for k in (20, 50, 100, 200):
        if k >= valid.sum():
            continue

        ids = np.flatnonzero(valid)
        selected = ids[
            np.argsort(approx[ids])[:k]
        ]

        remaining = np.setdiff1d(ids, selected)

        certified = bool(
            valid.all()
            and upper[selected].max()
            < lower[remaining].min()
        )

        correct = (
            set(top_set(exact, k))
            == set(top_set(approx, k))
        )

        out[f"oracle_certified_{k}"] = certified
        out[f"correct_{k}"] = correct
        out[f"violation_{k}"] = (
            certified and not correct
        )

    return out


if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.preprocessing import StandardScaler

    X, y = make_classification(
        n_samples=1000,
        n_features=64,
        n_informative=16,
        random_state=42
    )

    X = StandardScaler().fit_transform(X)

    cfg = Config()

    reference = exact_ls(X, cfg)

    for method in ("anchor", "nystrom", "clfs"):
        cfg = Config(
            method=method,
            refinement=(
                "sensitivity"
                if method == "clfs"
                else "none"
            )
        )

        result = approximate_ls(X, cfg)

        print(
            method,
            compare(
                reference["scores"],
                result["scores"]
            ),
            flush=True
        )

        print(
            "CERTIFICATE:",
            certificate_diagnostic(reference, result),
            flush=True
        )

    print("CORE SMOKE TEST FINISHED", flush=True)

