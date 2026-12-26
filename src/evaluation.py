"""Metrik evaluasi internal unsupervised dan stabilitas klasterisasi."""

import numpy as np
from scipy.spatial.distance import cdist


def silhouette_samples_np(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    d_mat = cdist(X, X, metric="euclidean")
    n = len(labels)
    s = np.zeros(n, dtype=np.float64)
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return s
    a = np.zeros(n, dtype=np.float64)
    b = np.full(n, np.inf, dtype=np.float64)
    for u in uniq:
        mask = labels == u
        cnt = int(np.sum(mask))
        # Mean distance from every point to cluster u
        d_to_u = np.sum(d_mat[:, mask], axis=1)
        if cnt > 1:
            a[mask] = d_to_u[mask] / (cnt - 1)
        mean_other = d_to_u[~mask] / max(cnt, 1)
        b[~mask] = np.minimum(b[~mask], mean_other)
    denom = np.maximum(np.maximum(a, b), 1e-12)
    singletons = np.array([np.sum(labels == c) <= 1 for c in labels])
    s = np.where(singletons, 0.0, (b - a) / denom)
    return s


def davies_bouldin_np(X: np.ndarray, labels: np.ndarray) -> float:
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return float("inf")
    cents = np.array([X[labels == u].mean(axis=0) for u in uniq])
    s_i = np.array([np.mean(np.linalg.norm(X[labels == u] - cents[idx], axis=1)) for idx, u in enumerate(uniq)])
    m_ij = cdist(cents, cents)
    np.fill_diagonal(m_ij, np.inf)
    r_ij = (s_i[:, None] + s_i[None, :]) / m_ij
    return float(np.mean(np.max(r_ij, axis=1)))


def calinski_harabasz_np(X: np.ndarray, labels: np.ndarray) -> float:
    uniq = np.unique(labels)
    k, n = len(uniq), len(X)
    if k < 2 or n <= k:
        return 0.0
    g_mean = X.mean(axis=0)
    bgss, wgss = 0.0, 0.0
    for u in uniq:
        pts = X[labels == u]
        c = pts.mean(axis=0)
        bgss += len(pts) * np.sum((c - g_mean) ** 2)
        wgss += np.sum((pts - c) ** 2)
    return float((bgss / (k - 1)) / max(wgss / (n - k), 1e-12))


def adjusted_rand_index(l1: np.ndarray, l2: np.ndarray) -> float:
    u1, i1 = np.unique(l1, return_inverse=True)
    u2, i2 = np.unique(l2, return_inverse=True)
    n = len(l1)
    m = np.zeros((len(u1), len(u2)), dtype=np.int64)
    np.add.at(m, (i1, i2), 1)
    comb2 = lambda x: x * (x - 1) / 2.0
    sum_nij = np.sum(comb2(m))
    sum_ai = np.sum(comb2(np.sum(m, axis=1)))
    sum_bj = np.sum(comb2(np.sum(m, axis=0)))
    expected = (sum_ai * sum_bj) / comb2(n)
    denom = 0.5 * (sum_ai + sum_bj) - expected
    return float((sum_nij - expected) / denom) if denom > 0 else 1.0


def align_cluster_labels(ref_lbl: np.ndarray, new_lbl: np.ndarray, k: int | None = None) -> np.ndarray:
    """Menyelaraskan permutasi label klaster baru terhadap label referensi secara optimal."""
    from itertools import permutations

    if k is None:
        k = int(max(np.max(ref_lbl), np.max(new_lbl)) + 1)
    best_acc, best_map = -1.0, new_lbl
    for perm in permutations(range(k)):
        mapped = np.array([perm[int(x)] for x in new_lbl])
        acc = float(np.mean(mapped == ref_lbl))
        if acc > best_acc:
            best_acc, best_map = acc, mapped
    return best_map
