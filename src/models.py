"""Implementasi kandidat model klasterisasi: Hybrid Outlier-Gated K-Means++, FCM, dan GMM."""

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from scipy.special import logsumexp


class HybridOutlierGatedKMeans:
    """Model Final Proyek B01: Mahalanobis Outlier Gating + Multi-Start K-Means++."""

    def __init__(self, k: int = 3, q_gate: float = 0.99, n_init: int = 12, seed: int = 42):
        self.k, self.q_gate, self.n_init, self.seed = k, q_gate, n_init, seed

    def _maha(self, X: np.ndarray) -> np.ndarray:
        diff = X - self.mu_
        return np.sqrt(np.maximum(np.sum((diff @ self.inv_cov_) * diff, axis=1), 0.0))

    def fit(self, X: np.ndarray):
        self.mu_ = np.mean(X, axis=0)
        cov = np.cov(X, rowvar=False) + 1e-4 * np.eye(X.shape[1])
        self.inv_cov_ = np.linalg.inv(cov)
        if self.q_gate < 1.0:
            d_tr = self._maha(X)
            self.thresh_ = float(np.quantile(d_tr, self.q_gate))
            core = X[d_tr <= self.thresh_]
        else:
            self.thresh_ = np.inf
            core = X
        best_iner, best_c = np.inf, None
        for r in range(self.n_init):
            np.random.seed(self.seed + r * 17)
            c, lbl = kmeans2(core, self.k, iter=30, minit="++")
            iner = float(np.sum((core - c[lbl]) ** 2))
            if iner < best_iner:
                best_iner, best_c = iner, c.copy()
        self.centroids_ = best_c
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmin(cdist(X, self.centroids_), axis=1)

    def detect_outliers(self, X: np.ndarray) -> np.ndarray:
        return self._maha(X) > self.thresh_


class FuzzyCMeans:
    """Kandidat Pendamping: Fuzzy C-Means dengan skor derajat keanggotaan lunak & deferral."""

    def __init__(self, k: int = 3, m: float = 1.35, tau: float = 0.80, seed: int = 42, max_iter: int = 40):
        self.k, self.m, self.tau, self.seed, self.max_iter = k, m, tau, seed, max_iter

    def _u(self, X, c):
        d = np.maximum(cdist(X, c), 1e-10)
        inv = (1.0 / d) ** (2.0 / (self.m - 1.0))
        return inv / np.sum(inv, axis=1, keepdims=True)

    def fit(self, X):
        np.random.seed(self.seed)
        c, _ = kmeans2(X, self.k, iter=15, minit="++")
        for _ in range(self.max_iter):
            u = self._u(X, c)
            um = u ** self.m
            cn = (um.T @ X) / np.sum(um, axis=0)[:, None]
            if np.linalg.norm(cn - c) < 1e-3:
                c = cn
                break
            c = cn
        self.c_ = c
        return self

    def predict_proba(self, X):
        return self._u(X, self.c_)

    def predict(self, X):
        return np.argmax(self._u(X, self.c_), axis=1)

    def predict_with_deferral(self, X, tau: float | None = None):
        """Mengembalikan label (-1 jika deferred karena max keanggotaan < tau) & masker confident."""
        thr = self.tau if tau is None else tau
        u = self._u(X, self.c_)
        max_u = np.max(u, axis=1)
        lbl = np.argmax(u, axis=1)
        confident = max_u >= thr
        lbl_def = np.where(confident, lbl, -1)
        return lbl_def, confident


class GMMModel:
    """Kandidat Generatif: Gaussian Mixture Model (EM diagonal/full covariance)."""

    def __init__(self, k: int = 3, cov_type: str = "diagonal", seed: int = 42, reg: float = 1e-4, max_iter: int = 30):
        self.k, self.cov_type, self.seed, self.reg, self.max_iter = k, cov_type, seed, reg, max_iter

    def _lp(self, X):
        n, d = X.shape
        lp = np.zeros((n, self.k))
        for k in range(self.k):
            diff = X - self.means_[k]
            if self.cov_type == "diagonal":
                var = self.vars_[k]
                lp[:, k] = np.log(self.w_[k] + 1e-15) - 0.5 * (
                    d * np.log(2 * np.pi) + np.sum(np.log(var)) + np.sum((diff ** 2) / var, axis=1)
                )
            else:
                cov = self.covs_[k]
                _, logdet = np.linalg.slogdet(cov)
                inv_cov = np.linalg.inv(cov)
                maha = np.sum((diff @ inv_cov) * diff, axis=1)
                lp[:, k] = np.log(self.w_[k] + 1e-15) - 0.5 * (d * np.log(2 * np.pi) + logdet + maha)
        return lp

    def fit(self, X):
        n, d = X.shape
        np.random.seed(self.seed)
        self.means_, lbl = kmeans2(X, self.k, iter=15, minit="++")
        self.w_ = np.array([max(np.mean(lbl == k), 1e-4) for k in range(self.k)])
        self.w_ /= np.sum(self.w_)
        if self.cov_type == "diagonal":
            self.vars_ = np.array([np.var(X[lbl == k], axis=0) + self.reg if np.any(lbl == k) else np.ones(d) for k in range(self.k)])
        else:
            self.covs_ = np.array([np.cov(X[lbl == k], rowvar=False) + self.reg * np.eye(d) if np.sum(lbl == k) > d else np.eye(d) for k in range(self.k)])
        for _ in range(self.max_iter):
            lp = self._lp(X)
            resp = np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
            nk = np.maximum(np.sum(resp, axis=0), 1e-6)
            self.w_ = nk / n
            self.means_ = (resp.T @ X) / nk[:, None]
            for k in range(self.k):
                diff = X - self.means_[k]
                if self.cov_type == "diagonal":
                    self.vars_[k] = np.sum(resp[:, k:k+1] * (diff ** 2), axis=0) / nk[k] + self.reg
                else:
                    self.covs_[k] = ((resp[:, k:k+1] * diff).T @ diff) / nk[k] + self.reg * np.eye(d)
        return self

    def predict(self, X):
        return np.argmax(self._lp(X), axis=1)
