"""Seleksi fitur unsupervised (varians & kolinearitas) dan proyeksi PCA berbasis SVD."""

import numpy as np
from .feature_engineering import FITUR_KAT_ASLI, buat_fitur_domain


class PipelineFiturM3:
    """Pipeline imputasi, Robust IQR scaling, one-hot encoding, dan seleksi fitur anti-leakage."""

    def __init__(self, var_thresh: float = 0.02, corr_thresh: float = 0.85):
        self.var_thresh = var_thresh
        self.corr_thresh = corr_thresh

    def fit(self, df_latih):
        df, self.num_cols_ = buat_fitur_domain(df_latih)
        self.kat_cols_ = list(FITUR_KAT_ASLI)
        self.median_ = df[self.num_cols_].median()
        x_num = df[self.num_cols_].fillna(self.median_)
        self.iqr_ = (x_num.quantile(0.75) - x_num.quantile(0.25)).replace(0, 1.0)
        self.modus_ = df[self.kat_cols_].mode().iloc[0]
        x_kat = df[self.kat_cols_].fillna(self.modus_).astype(int).astype(str)
        self.kategori_ = {k: sorted(x_kat[k].unique()) for k in self.kat_cols_}
        self.nama_awal_ = list(self.num_cols_) + [f"{k}_{v}" for k in self.kat_cols_ for v in self.kategori_[k]]

        x_raw = self._encode(df)
        vars_col = np.var(x_raw, axis=0)
        keep_var = np.where(vars_col >= self.var_thresh)[0]
        x_v = x_raw[:, keep_var]
        corr = np.abs(np.corrcoef(x_v, rowvar=False))
        np.fill_diagonal(corr, 0.0)
        drop_rel = set()
        for i in range(len(keep_var)):
            if i in drop_rel:
                continue
            for j in range(i + 1, len(keep_var)):
                if j not in drop_rel and corr[i, j] > self.corr_thresh:
                    if vars_col[keep_var[j]] <= vars_col[keep_var[i]]:
                        drop_rel.add(j)
                    else:
                        drop_rel.add(i)
                        break
        self.selected_idx_ = [keep_var[i] for i in range(len(keep_var)) if i not in drop_rel]
        self.nama_terpilih_ = [self.nama_awal_[i] for i in self.selected_idx_]
        return self

    def _encode(self, df):
        x_num = df[self.num_cols_].fillna(self.median_)
        m_num = ((x_num - self.median_) / self.iqr_).to_numpy(dtype=np.float64)
        x_kat = df[self.kat_cols_].fillna(self.modus_).astype(int).astype(str)
        ohe = [(x_kat[k] == v).to_numpy(dtype=np.float64)[:, None] for k in self.kat_cols_ for v in self.kategori_[k]]
        return np.hstack([m_num, np.hstack(ohe)])

    def transform(self, df_data):
        df, _ = buat_fitur_domain(df_data)
        return self._encode(df)[:, self.selected_idx_]


class ProyeksiPCA_Full:
    """Proyeksi Principal Component Analysis berbasis SVD murni NumPy."""

    def fit(self, X: np.ndarray):
        self.mean_ = np.mean(X, axis=0)
        _, s_vals, vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        self.Vt_ = vt
        v = (s_vals ** 2) / (len(X) - 1)
        self.var_ratio_ = v / np.sum(v)
        return self

    def transform(self, X: np.ndarray, n_comp: int = 6) -> np.ndarray:
        return np.dot(X - self.mean_, self.Vt_[:n_comp].T)
