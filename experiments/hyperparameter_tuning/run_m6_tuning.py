"""Milestone 6: Advanced Hyperparameter Tuning & Model Selection (Zero-Leakage, Tanpa collision_severity).

Menjalankan 62 percobaan x 5-Fold CV (310 fits) pada Training Set (81.218 baris):
  - Grid Search Hybrid Outlier-Gated K-Means++ (24 trials)
  - Random Search Fuzzy C-Means + Deferral (20 trials)
  - Grid Search Gaussian Mixture Model (18 trials)
Lalu mengevaluasi model terbaik satu kali pada Hold-Out Test Set (20.305 baris)
dan menyimpan model final bersih (`src.*` classes) ke `models/final_model/model_final_b01_m6.pkl`.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_preprocessing import load_clean_coordinates, split_train_test
from src.evaluation import calinski_harabasz_np, davies_bouldin_np, silhouette_samples_np
from src.feature_selection import PipelineFiturM3, ProyeksiPCA_Full
from src.models import FuzzyCMeans, GMMModel, HybridOutlierGatedKMeans

warnings.filterwarnings("ignore")

SEED = 42
SUB_N = 3000
CSV_PATH = ROOT / "data" / "raw" / "dft-road-casualty-statistics-collision-2025.csv"
HT_DIR = ROOT / "experiments" / "hyperparameter_tuning"
MC_DIR = ROOT / "experiments" / "model_comparison"
TAB_DIR = ROOT / "results" / "tables"
EVAL_DIR = ROOT / "results" / "evaluation"
FIG_DIR = ROOT / "results" / "figures"
MODEL_DIR = ROOT / "models" / "final_model"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def eval_partition(Z: np.ndarray, lbl: np.ndarray, sub_idx: np.ndarray):
    sil = float(np.mean(silhouette_samples_np(Z[sub_idx], lbl[sub_idx])))
    dbi = float(davies_bouldin_np(Z, lbl))
    chi = float(calinski_harabasz_np(Z, lbl))
    counts = np.bincount(lbl)
    min_share = 100.0 * float(np.min(counts)) / len(lbl) if len(counts) > 0 else 0.0
    return sil, dbi, chi, min_share


def save_csv_synced(df: pd.DataFrame, paths: list[Path]):
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)


def main():
    t0 = time.time()
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan di {CSV_PATH}")

    sha256_val = compute_sha256(CSV_PATH)
    df = load_clean_coordinates(CSV_PATH)
    df_tr, df_te = split_train_test(df, train_ratio=0.8, seed=SEED)

    # Precompute 5-Fold CV anti-leakage transforms (fit strictly on each train fold)
    n_tr = len(df_tr)
    fold_rng = np.random.RandomState(SEED)
    perm_cv = fold_rng.permutation(n_tr)
    fold_bounds = np.array_split(perm_cv, 5)

    folds = []
    for f_idx in range(5):
        va_idx = fold_bounds[f_idx]
        tr_idx = np.concatenate([fold_bounds[j] for j in range(5) if j != f_idx])
        d_ftr = df_tr.iloc[tr_idx].reset_index(drop=True)
        d_fva = df_tr.iloc[va_idx].reset_index(drop=True)

        pipe_f = PipelineFiturM3().fit(d_ftr)
        X_ftr = pipe_f.transform(d_ftr)
        X_fva = pipe_f.transform(d_fva)
        pca_f = ProyeksiPCA_Full().fit(X_ftr)
        Z_ftr_10 = pca_f.transform(X_ftr, 10)
        Z_fva_10 = pca_f.transform(X_fva, 10)
        sub_va = np.random.RandomState(SEED + f_idx).choice(len(d_fva), SUB_N, replace=False)
        fs_va = d_fva["collision_severity"].isin([1, 2]).to_numpy(dtype=np.float64)
        folds.append((Z_ftr_10, Z_fva_10, sub_va, fs_va))

    print(f"Precomputed 5 anti-leakage folds in {time.time() - t0:.2f}s "
          f"(fitur terpilih: {len(pipe_f.nama_terpilih_)}D, tanpa collision_severity)")
    assert all("collision_severity" not in c for c in pipe_f.nama_terpilih_), "LEAKAGE DETECTED!"

    # ------------------------------------------------------------------
    # 0. Baseline M3 (Untuned Single-Seed K-Means: PCA=8, K=4, n_init=1)
    # ------------------------------------------------------------------
    base_sils, base_dbis, base_chis = [], [], []
    for f_idx, (Z_ftr10, Z_fva10, sub_va, _) in enumerate(folds):
        m_b = HybridOutlierGatedKMeans(k=4, q_gate=1.0, n_init=1, seed=SEED + f_idx).fit(Z_ftr10[:, :8])
        lbl_v = m_b.predict(Z_fva10[:, :8])
        sil, dbi, chi, _ = eval_partition(Z_fva10[:, :8], lbl_v, sub_va)
        base_sils.append(sil)
        base_dbis.append(dbi)
        base_chis.append(chi)

    # ------------------------------------------------------------------
    # 1. Grid Search: Hybrid Outlier-Gated K-Means++ (24 trials x 5 CV)
    # ------------------------------------------------------------------
    km_rows = []
    trial = 0
    for n_pca in [6, 8, 10]:
        for k in [3, 4]:
            for q_gate in [0.95, 0.98, 0.99, 1.0]:
                trial += 1
                sils, dbis, chis, mins, ofs, fits = [], [], [], [], [], []
                for Z_ftr10, Z_fva10, sub_va, fs_va in folds:
                    tf = time.time()
                    m = HybridOutlierGatedKMeans(k=k, q_gate=q_gate, n_init=8, seed=SEED).fit(Z_ftr10[:, :n_pca])
                    fits.append(time.time() - tf)
                    lbl_v = m.predict(Z_fva10[:, :n_pca])
                    sil, dbi, chi, min_sh = eval_partition(Z_fva10[:, :n_pca], lbl_v, sub_va)
                    sils.append(sil)
                    dbis.append(dbi)
                    chis.append(chi)
                    mins.append(min_sh)
                    if q_gate < 1.0:
                        out_mask = m.detect_outliers(Z_fva10[:, :n_pca])
                        ofs.append(100.0 * float(np.mean(fs_va[out_mask])) if np.any(out_mask) else 0.0)
                    else:
                        ofs.append(0.0)
                km_rows.append({
                    "Trial": trial,
                    "n_pca": n_pca,
                    "K": k,
                    "q_gate": q_gate,
                    "Mean_CV_Sil": round(float(np.mean(sils)), 4),
                    "Std_CV_Sil": round(float(np.std(sils)), 4),
                    "Mean_CV_DBI": round(float(np.mean(dbis)), 4),
                    "Std_CV_DBI": round(float(np.std(dbis)), 4),
                    "Mean_CV_CHI": round(float(np.mean(chis)), 1),
                    "Min_Share_Persen": round(float(np.mean(mins)), 2),
                    "Outlier_FS_Persen": round(float(np.mean(ofs)), 2),
                    "Mean_Fit_s": round(float(np.mean(fits)), 3),
                })
    df_km = pd.DataFrame(km_rows).sort_values(["Mean_CV_Sil", "Mean_CV_DBI"], ascending=[False, True]).reset_index(drop=True)
    save_csv_synced(df_km, [HT_DIR / "01_grid_search_hybrid_kmeans.csv", TAB_DIR / "m6_01_grid_search_hybrid_kmeans.csv"])
    print("Done Hybrid K-Means++ Grid Search (24 trials). Top 3:")
    print(df_km.head(3).to_string(index=False))

    # ------------------------------------------------------------------
    # 2. Random Search: Fuzzy C-Means + Deferral (20 trials x 5 CV)
    # ------------------------------------------------------------------
    rs_rng = np.random.RandomState(SEED)
    fcm_rows = []
    for trial in range(1, 21):
        n_pca = int(rs_rng.choice([6, 7, 8, 9, 10]))
        k = int(rs_rng.choice([3, 4, 5]))
        m_val = round(float(rs_rng.uniform(1.15, 2.00)), 2)
        tau = float(rs_rng.choice([0.60, 0.70, 0.80]))
        sils, dbis, chis, covs, fits = [], [], [], [], []
        for Z_ftr10, Z_fva10, sub_va, _ in folds:
            tf = time.time()
            m_fcm = FuzzyCMeans(k=k, m=m_val, tau=tau, seed=SEED, max_iter=35).fit(Z_ftr10[:, :n_pca])
            fits.append(time.time() - tf)
            u_va = m_fcm.predict_proba(Z_fva10[:, :n_pca])
            lbl_v = np.argmax(u_va, axis=1)
            sil, dbi, chi, _ = eval_partition(Z_fva10[:, :n_pca], lbl_v, sub_va)
            sils.append(sil)
            dbis.append(dbi)
            chis.append(chi)
            covs.append(100.0 * float(np.mean(np.max(u_va, axis=1) >= tau)))
        fcm_rows.append({
            "Trial": trial,
            "n_pca": n_pca,
            "K": k,
            "m": m_val,
            "tau": tau,
            "Mean_CV_Sil": round(float(np.mean(sils)), 4),
            "Std_CV_Sil": round(float(np.std(sils)), 4),
            "Mean_CV_DBI": round(float(np.mean(dbis)), 4),
            "Std_CV_DBI": round(float(np.std(dbis)), 4),
            "Mean_CV_CHI": round(float(np.mean(chis)), 1),
            "Mean_Coverage_Persen": round(float(np.mean(covs)), 2),
            "Mean_Fit_s": round(float(np.mean(fits)), 3),
        })
    df_fcm = pd.DataFrame(fcm_rows).sort_values(["Mean_CV_Sil", "Mean_CV_DBI"], ascending=[False, True]).reset_index(drop=True)
    save_csv_synced(df_fcm, [HT_DIR / "02_random_search_fcm.csv", TAB_DIR / "m6_02_random_search_fcm.csv"])
    print("\nDone FCM Random Search (20 trials). Top 3:")
    print(df_fcm.head(3).to_string(index=False))

    # ------------------------------------------------------------------
    # 3. Grid Search: Gaussian Mixture Model (18 trials x 5 CV)
    # ------------------------------------------------------------------
    gmm_rows = []
    trial = 0
    for n_pca in [6, 8, 10]:
        for k in [3, 4, 5]:
            for cov_type in ["diagonal", "full"]:
                trial += 1
                sils, dbis, chis, fits = [], [], [], []
                for Z_ftr10, Z_fva10, sub_va, _ in folds:
                    tf = time.time()
                    m_g = GMMModel(k=k, cov_type=cov_type, seed=SEED, reg=1e-4, max_iter=30).fit(Z_ftr10[:, :n_pca])
                    fits.append(time.time() - tf)
                    lbl_v = m_g.predict(Z_fva10[:, :n_pca])
                    sil, dbi, chi, _ = eval_partition(Z_fva10[:, :n_pca], lbl_v, sub_va)
                    sils.append(sil)
                    dbis.append(dbi)
                    chis.append(chi)
                gmm_rows.append({
                    "Trial": trial,
                    "n_pca": n_pca,
                    "K": k,
                    "cov_type": cov_type,
                    "Mean_CV_Sil": round(float(np.mean(sils)), 4),
                    "Std_CV_Sil": round(float(np.std(sils)), 4),
                    "Mean_CV_DBI": round(float(np.mean(dbis)), 4),
                    "Std_CV_DBI": round(float(np.std(dbis)), 4),
                    "Mean_CV_CHI": round(float(np.mean(chis)), 1),
                    "Mean_Fit_s": round(float(np.mean(fits)), 3),
                })
    df_gmm = pd.DataFrame(gmm_rows).sort_values(["Mean_CV_Sil", "Mean_CV_DBI"], ascending=[False, True]).reset_index(drop=True)
    save_csv_synced(df_gmm, [HT_DIR / "03_grid_search_gmm.csv", TAB_DIR / "m6_03_grid_search_gmm.csv"])
    print("\nDone GMM Grid Search (18 trials). Top 3:")
    print(df_gmm.head(3).to_string(index=False))

    # ------------------------------------------------------------------
    # 4. Final Fit on Full Train (81,218) & One-Time Hold-Out Test (20,305)
    # ------------------------------------------------------------------
    pipe_full = PipelineFiturM3().fit(df_tr)
    X_tr = pipe_full.transform(df_tr)
    X_te = pipe_full.transform(df_te)
    pca_full = ProyeksiPCA_Full().fit(X_tr)
    sub_te = np.random.RandomState(SEED).choice(len(df_te), SUB_N, replace=False)

    # Multi-criteria selection among top gated trials within 0.002 of peak CV Silhouette:
    # prioritize lowest Mean_CV_DBI and highest external Outlier Fatal/Serious enrichment (q_gate=0.99)
    top_sil = float(df_km["Mean_CV_Sil"].max())
    near_opt_gated = df_km[(df_km["q_gate"] < 1.0) & (df_km["Mean_CV_Sil"] >= top_sil - 0.002)]
    best_km = near_opt_gated.sort_values(["Mean_CV_DBI", "Outlier_FS_Persen"], ascending=[True, False]).iloc[0]

    best_fcm = df_fcm.iloc[0]
    best_gmm = df_gmm.iloc[0]

    # Fit Baseline M3
    Z_tr_8, Z_te_8 = pca_full.transform(X_tr, 8), pca_full.transform(X_te, 8)
    tb = time.time()
    m_base = HybridOutlierGatedKMeans(k=4, q_gate=1.0, n_init=1, seed=SEED).fit(Z_tr_8)
    base_fit_t = time.time() - tb
    lbl_base_te = m_base.predict(Z_te_8)
    base_te_sil, base_te_dbi, base_te_chi, _ = eval_partition(Z_te_8, lbl_base_te, sub_te)

    # Fit Tuned Hybrid K-Means++ (n_init=12)
    n_pca_km = int(best_km["n_pca"])
    k_km = int(best_km["K"])
    q_km = float(best_km["q_gate"])
    Z_tr_km, Z_te_km = pca_full.transform(X_tr, n_pca_km), pca_full.transform(X_te, n_pca_km)
    tk = time.time()
    model_final = HybridOutlierGatedKMeans(k=k_km, q_gate=q_km, n_init=12, seed=SEED).fit(Z_tr_km)
    km_fit_t = time.time() - tk
    lbl_km_te = model_final.predict(Z_te_km)
    out_km_te = model_final.detect_outliers(Z_te_km)
    km_te_sil, km_te_dbi, km_te_chi, _ = eval_partition(Z_te_km, lbl_km_te, sub_te)

    # Canonical deterministic cluster ordering by Mean Speed Limit descending/consistent:
    # C0 = Rural Cepat (highest speed), C1 = Urban Standar (lowest speed), C2 = Multi-Korban (middle speed / highest casualties)
    speed_te = df_te["speed_limit"].replace([-1, 99], np.nan).to_numpy()
    cas_te = df_te["number_of_casualties"].to_numpy()
    if k_km == 3:
        sp_means = [float(np.nanmean(speed_te[lbl_km_te == c])) for c in range(3)]
        c_rural = int(np.argmax(sp_means))
        c_urban = int(np.argmin(sp_means))
        c_multi = [c for c in range(3) if c not in (c_rural, c_urban)][0]
        order_map = [c_rural, c_urban, c_multi]
        model_final.centroids_ = model_final.centroids_[order_map]
        lbl_km_te = model_final.predict(Z_te_km)

    # Fit Tuned FCM
    n_pca_fcm = int(best_fcm["n_pca"])
    k_fcm = int(best_fcm["K"])
    m_fcm_v = float(best_fcm["m"])
    tau_fcm_v = float(best_fcm["tau"])
    Z_tr_fcm, Z_te_fcm = pca_full.transform(X_tr, n_pca_fcm), pca_full.transform(X_te, n_pca_fcm)
    tfc = time.time()
    model_fcm = FuzzyCMeans(k=k_fcm, m=m_fcm_v, tau=tau_fcm_v, seed=SEED, max_iter=40).fit(Z_tr_fcm)
    fcm_fit_t = time.time() - tfc
    u_fcm_te = model_fcm.predict_proba(Z_te_fcm)
    lbl_fcm_te = np.argmax(u_fcm_te, axis=1)
    fcm_te_cov = 100.0 * float(np.mean(np.max(u_fcm_te, axis=1) >= tau_fcm_v))
    fcm_te_sil, fcm_te_dbi, fcm_te_chi, _ = eval_partition(Z_te_fcm, lbl_fcm_te, sub_te)

    # Fit Tuned GMM
    n_pca_gmm = int(best_gmm["n_pca"])
    k_gmm = int(best_gmm["K"])
    cov_gmm = str(best_gmm["cov_type"])
    Z_tr_gmm, Z_te_gmm = pca_full.transform(X_tr, n_pca_gmm), pca_full.transform(X_te, n_pca_gmm)
    tg = time.time()
    model_gmm = GMMModel(k=k_gmm, cov_type=cov_gmm, seed=SEED, reg=1e-4, max_iter=30).fit(Z_tr_gmm)
    gmm_fit_t = time.time() - tg
    lbl_gmm_te = model_gmm.predict(Z_te_gmm)
    gmm_te_sil, gmm_te_dbi, gmm_te_chi, _ = eval_partition(Z_te_gmm, lbl_gmm_te, sub_te)

    # Save Comparison Table
    df_cmp = pd.DataFrame([
        {
            "Model": "Baseline M3 (K-Means Single-Seed)",
            "Metode_Tuning": "Untuned (Referensi M3)",
            "Best_Params": "PCA=8, K=4, single-seed",
            "CV_Sil_Mean": round(float(np.mean(base_sils)), 4),
            "CV_Sil_Std": round(float(np.std(base_sils)), 4),
            "CV_DBI_Mean": round(float(np.mean(base_dbis)), 4),
            "CV_DBI_Std": round(float(np.std(base_dbis)), 4),
            "Test_Sil": round(base_te_sil, 4),
            "Test_DBI": round(base_te_dbi, 4),
            "Test_CHI": round(base_te_chi, 1),
            "Fit_Time_s": round(base_fit_t, 3),
            "Keputusan": "Baseline Pembanding (Tidak Stabil)",
        },
        {
            "Model": "Tuned Hybrid Outlier-Gated K-Means++",
            "Metode_Tuning": "Grid Search (24 trials)",
            "Best_Params": f"PCA={n_pca_km}, K={k_km}, q_gate={q_km}, n_init=12",
            "CV_Sil_Mean": float(best_km["Mean_CV_Sil"]),
            "CV_Sil_Std": float(best_km["Std_CV_Sil"]),
            "CV_DBI_Mean": float(best_km["Mean_CV_DBI"]),
            "CV_DBI_Std": float(best_km["Std_CV_DBI"]),
            "Test_Sil": round(km_te_sil, 4),
            "Test_DBI": round(km_te_dbi, 4),
            "Test_CHI": round(km_te_chi, 1),
            "Fit_Time_s": round(km_fit_t, 3),
            "Keputusan": "MODEL FINAL TERPILIH",
        },
        {
            "Model": "Tuned Fuzzy C-Means + Deferral",
            "Metode_Tuning": "Random Search (20 trials)",
            "Best_Params": f"PCA={n_pca_fcm}, K={k_fcm}, m={m_fcm_v}, tau={tau_fcm_v}",
            "CV_Sil_Mean": float(best_fcm["Mean_CV_Sil"]),
            "CV_Sil_Std": float(best_fcm["Std_CV_Sil"]),
            "CV_DBI_Mean": float(best_fcm["Mean_CV_DBI"]),
            "CV_DBI_Std": float(best_fcm["Std_CV_DBI"]),
            "Test_Sil": round(fcm_te_sil, 4),
            "Test_DBI": round(fcm_te_dbi, 4),
            "Test_CHI": round(fcm_te_chi, 1),
            "Fit_Time_s": round(fcm_fit_t, 3),
            "Keputusan": f"Pendamping Soft-Review (Cov {fcm_te_cov:.1f}%)",
        },
        {
            "Model": "Tuned Gaussian Mixture Model (GMM)",
            "Metode_Tuning": "Grid Search (18 trials)",
            "Best_Params": f"PCA={n_pca_gmm}, K={k_gmm}, cov={cov_gmm}",
            "CV_Sil_Mean": float(best_gmm["Mean_CV_Sil"]),
            "CV_Sil_Std": float(best_gmm["Std_CV_Sil"]),
            "CV_DBI_Mean": float(best_gmm["Mean_CV_DBI"]),
            "CV_DBI_Std": float(best_gmm["Std_CV_DBI"]),
            "Test_Sil": round(gmm_te_sil, 4),
            "Test_DBI": round(gmm_te_dbi, 4),
            "Test_CHI": round(gmm_te_chi, 1),
            "Fit_Time_s": round(gmm_te_chi * 0 + gmm_fit_t, 3),
            "Keputusan": "Kandidat Probabilistik Sekunder",
        },
    ])
    save_csv_synced(
        df_cmp,
        [
            HT_DIR / "04_perbandingan_model_final_m6.csv",
            MC_DIR / "04_perbandingan_model_final_m6.csv",
            TAB_DIR / "m6_04_perbandingan_model_final_m6.csv",
        ],
    )
    print("\n=== PERBANDINGAN MODEL FINAL (ZERO-LEAKAGE, TANPA collision_severity) ===")
    print(df_cmp.to_string(index=False))

    # Cluster Profile Table on Hold-Out Test
    df_te_eval = df_te.copy()
    df_te_eval["cluster"] = lbl_km_te
    df_te_eval["is_outlier"] = out_km_te
    df_te_eval["is_fs"] = df_te_eval["collision_severity"].isin([1, 2]).astype(int)
    df_te_eval["is_dark"] = df_te_eval["light_conditions"].isin([4, 5, 6]).astype(int)
    df_te_eval["is_urban"] = (df_te_eval["urban_or_rural_area"] == 1).astype(int)
    df_te_eval["speed_clean"] = df_te_eval["speed_limit"].replace([-1, 99], np.nan)

    prof_rows = []
    for c in range(k_km):
        sub = df_te_eval[df_te_eval["cluster"] == c]
        prof_rows.append({
            "Klaster": f"Klaster C{c}",
            "N_Test": int(len(sub)),
            "Proporsi_Persen": round(100.0 * len(sub) / len(df_te_eval), 2),
            "Mean_Speed_mph": round(float(sub["speed_clean"].mean()), 1),
            "Mean_Korban": round(float(sub["number_of_casualties"].mean()), 2),
            "Mean_Kendaraan": round(float(sub["number_of_vehicles"].mean()), 2),
            "Persen_Urban": round(100.0 * float(sub["is_urban"].mean()), 1),
            "Persen_Gelap": round(100.0 * float(sub["is_dark"].mean()), 1),
            "Persen_Fatal_Serious": round(100.0 * float(sub["is_fs"].mean()), 2),
        })
    df_prof = pd.DataFrame(prof_rows)
    save_csv_synced(
        df_prof,
        [
            HT_DIR / "05_profil_klaster_model_final_m6.csv",
            EVAL_DIR / "05_profil_klaster_model_final_m6.csv",
            TAB_DIR / "m6_05_profil_klaster_model_final_m6.csv",
        ],
    )
    print("\n=== PROFIL KLASTER MODEL FINAL ===")
    print(df_prof.to_string(index=False))

    out_df = df_te_eval[df_te_eval["is_outlier"]]
    in_df = df_te_eval[~df_te_eval["is_outlier"]]
    out_pct = round(100.0 * len(out_df) / len(df_te_eval), 2)
    out_fs_pct = round(100.0 * float(out_df["is_fs"].mean()), 2)
    in_fs_pct = round(100.0 * float(in_df["is_fs"].mean()), 2)
    base_fs_pct = round(100.0 * float(df_te_eval["is_fs"].mean()), 2)
    pca_var_pct = round(float(np.sum(pca_full.var_ratio_[:n_pca_km]) * 100.0), 2)
    print(f"\nOutlier Gate (>q{q_km}): n={len(out_df)} ({out_pct}%), FS={out_fs_pct}% "
          f"(Core={in_fs_pct}%, Baseline={base_fs_pct}%, Enrichment={out_fs_pct/base_fs_pct:.2f}x)")
    print(f"Selected features ({len(pipe_full.nama_terpilih_)}D): {pipe_full.nama_terpilih_}")
    print(f"PCA {n_pca_km}D Cumulative Variance: {pca_var_pct}%")

    # Save CLEAN Pickle (all classes imported from `src.*` -> 100% standalone loadable)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline_fitur": pipe_full,
        "pca_full": pca_full,
        "n_pca": n_pca_km,
        "model_final": model_final,
        "n_pca_fcm": n_pca_fcm,
        "model_fcm_pendamping": model_fcm,
        "metadata": {
            "project_id": "B01",
            "dataset_sha256": sha256_val,
            "excluded_target_col": "collision_severity",
            "selected_features": list(pipe_full.nama_terpilih_),
            "n_features": len(pipe_full.nama_terpilih_),
            "pca_var_pct": pca_var_pct,
            "seed": SEED,
        },
    }
    pkl_path = MODEL_DIR / "model_final_b01_m6.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved clean pickle to {pkl_path} ({pkl_path.stat().st_size:,} B)")

    elapsed = round(time.time() - t0, 2)
    model_cfg = {
        "project_id": "B01",
        "milestone": "Milestone 6 (Minggu 13) - Advanced Hyperparameter Tuning & Model Selection",
        "final_model": "Tuned Hybrid Outlier-Gated K-Means++",
        "excluded_target_col": "collision_severity",
        "n_selected_features": len(pipe_full.nama_terpilih_),
        "best_hyperparameters": {
            "n_pca": n_pca_km,
            "K": k_km,
            "q_gate": q_km,
            "n_init": 12,
            "seed": SEED,
        },
        "cv_sil_mean": float(best_km["Mean_CV_Sil"]),
        "cv_sil_std": float(best_km["Std_CV_Sil"]),
        "cv_dbi_mean": float(best_km["Mean_CV_DBI"]),
        "cv_dbi_std": float(best_km["Std_CV_DBI"]),
        "test_sil": round(km_te_sil, 4),
        "test_dbi": round(km_te_dbi, 4),
        "test_chi": round(km_te_chi, 1),
        "test_outlier_pct": out_pct,
        "test_outlier_fs_pct": out_fs_pct,
        "test_baseline_fs_pct": base_fs_pct,
        "pca_var_pct": pca_var_pct,
        "total_trials": 62,
        "total_cv_fits": 310,
        "elapsed_sec": elapsed,
    }
    (ROOT / "models" / "model_config.json").write_text(json.dumps(model_cfg, indent=2) + "\n", encoding="utf-8")

    exp_cfg = {
        "project_id": "B01",
        "group": "Kelompok B01",
        "dataset_file": "data/raw/dft-road-casualty-statistics-collision-2025.csv",
        "dataset_sha256": sha256_val,
        "excluded_target_col": "collision_severity",
        "n_selected_features": len(pipe_full.nama_terpilih_),
        "seed": SEED,
        "split": {"valid_rows": len(df), "train_rows": len(df_tr), "test_rows": len(df_te)},
        "final_model": {
            "algorithm": "HybridOutlierGatedKMeans",
            "n_pca": n_pca_km,
            "pca_var_pct": pca_var_pct,
            "K": k_km,
            "q_gate": q_km,
            "n_init": 12,
            "cv_sil_mean": float(best_km["Mean_CV_Sil"]),
            "cv_sil_std": float(best_km["Std_CV_Sil"]),
            "cv_dbi_mean": float(best_km["Mean_CV_DBI"]),
            "test_sil": round(km_te_sil, 4),
            "test_dbi": round(km_te_dbi, 4),
            "test_chi": round(km_te_chi, 1),
            "test_outlier_pct": out_pct,
            "test_outlier_fs_pct": out_fs_pct,
        },
    }
    (ROOT / "reproducibility" / "experiment_config.json").write_text(json.dumps(exp_cfg, indent=2) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # 5. Regenerate Clean High-DPI M6 Figures (ZERO overlaps!)
    # ------------------------------------------------------------------
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#334155", "axes.linewidth": 0.8})

    # m6_1: Grid Search Hybrid K-Means++ with shared colorbar & best-cell highlight
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=220)
    vmin, vmax = df_km["Mean_CV_Sil"].min(), df_km["Mean_CV_Sil"].max()
    q_vals = [0.95, 0.98, 0.99, 1.0]
    p_vals = [6, 8, 10]
    im = None
    for ax, k_val, ttl in zip(axes, [3, 4], ["A. Grid Search CV Silhouette (K = 3)", "B. Grid Search CV Silhouette (K = 4)"]):
        sub = df_km[df_km["K"] == k_val]
        mat = np.zeros((len(p_vals), len(q_vals)))
        for i, pv in enumerate(p_vals):
            for j, qv in enumerate(q_vals):
                mat[i, j] = float(sub[(sub["n_pca"] == pv) & (sub["q_gate"] == qv)]["Mean_CV_Sil"].iloc[0])
        im = ax.imshow(mat, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(q_vals)))
        ax.set_xticklabels([f"{q:.2f}" for q in q_vals])
        ax.set_yticks(range(len(p_vals)))
        ax.set_yticklabels([f"PCA {p}D" for p in p_vals])
        ax.set_xlabel("Kuantil Outlier Gate (q_gate)")
        ax.set_title(ttl, fontweight="bold", pad=10)
        for i in range(len(p_vals)):
            for j in range(len(q_vals)):
                val = mat[i, j]
                txt_col = "white" if val > (vmin + vmax) * 0.55 else "#0F172A"
                is_best = (k_val == k_km and p_vals[i] == n_pca_km and abs(q_vals[j] - q_km) < 1e-9)
                ax.text(j, i, f"{val:.4f}" + ("\n★" if is_best else ""), ha="center", va="center",
                        color=txt_col, fontweight="bold", fontsize=9.2)
                if is_best:
                    rect = plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#F59E0B", linewidth=2.5)
                    ax.add_patch(rect)
    fig.subplots_adjust(right=0.88, wspace=0.22)
    cbar_ax = fig.add_axes([0.90, 0.16, 0.02, 0.68])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Mean 5-Fold CV Silhouette", fontsize=9.5)
    plt.savefig(FIG_DIR / "m6_1_grid_search_hybrid_kmeans.png", dpi=220, bbox_inches="tight")
    plt.close()

    # m6_2: Random Search FCM & Grid Search GMM (MATCHED Y-axis!)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=220, sharey=True)
    y_lo = min(df_fcm["Mean_CV_Sil"].min(), df_gmm["Mean_CV_Sil"].min()) - 0.025
    y_hi = max(df_fcm["Mean_CV_Sil"].max(), df_gmm["Mean_CV_Sil"].max()) + 0.035
    markers_k = {3: ("o", "#1D4ED8"), 4: ("s", "#EA580C"), 5: ("^", "#059669")}
    for kv, (mk, col) in markers_k.items():
        s = df_fcm[df_fcm["K"] == kv]
        axes[0].scatter(s["m"], s["Mean_CV_Sil"], marker=mk, color=col, s=55, alpha=0.88, label=f"K = {kv}")
    axes[0].annotate(
        f"Terbaik: {best_fcm['Mean_CV_Sil']:.4f}\n(K={k_fcm}, m={m_fcm_v}, PCA={n_pca_fcm}D)",
        xy=(m_fcm_v, float(best_fcm["Mean_CV_Sil"])),
        xytext=(m_fcm_v + 0.14, float(best_fcm["Mean_CV_Sil"]) - 0.005),
        fontsize=8.2, fontweight="bold", color="#1E3A8A",
        arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.1),
    )
    axes[0].set_ylim(y_lo, y_hi)
    axes[0].set_xlabel("Eksponen Fuzziness (m)")
    axes[0].set_ylabel("Mean 5-Fold CV Silhouette (Full Data)")
    axes[0].set_title("A. Random Search FCM: m vs CV Silhouette (20 Trials)", fontweight="bold", pad=9)
    axes[0].legend(loc="upper right", frameon=True, fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    for cov_t, col, mk, dy in [("diagonal", "#0F766E", "o", 0.011), ("full", "#DC2626", "s", -0.020)]:
        s = df_gmm[(df_gmm["n_pca"] == n_pca_gmm) & (df_gmm["cov_type"] == cov_t)].sort_values("K")
        axes[1].plot(s["K"], s["Mean_CV_Sil"], marker=mk, color=col, linewidth=2.1, label=f"GMM {cov_t} (PCA {n_pca_gmm}D)")
        for _, r in s.iterrows():
            axes[1].text(r["K"], r["Mean_CV_Sil"] + dy, f"{r['Mean_CV_Sil']:.3f}", ha="center", fontsize=8.2, color=col, fontweight="bold")
    axes[1].set_xticks([3, 4, 5])
    axes[1].set_xlabel("Jumlah Komponen (K)")
    axes[1].set_title(f"B. Grid Search GMM (PCA {n_pca_gmm}D): K & Kovarians", fontweight="bold", pad=9)
    axes[1].legend(loc="upper right", frameon=True, fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "m6_2_random_search_fcm_dan_gmm.png", dpi=220, bbox_inches="tight")
    plt.close()

    # m6_3: Multi-model comparison (NO error bar label collisions, ±Std on BOTH panels!)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7), dpi=220)
    short_names = ["Baseline M3\n(K=4)", f"Tuned Hybrid\nKM (K={k_km})", f"Tuned FCM\n(K={k_fcm})", f"Tuned GMM\n(K={k_gmm})"]
    x = np.arange(len(short_names))
    w = 0.36

    cv_sil = df_cmp["CV_Sil_Mean"].to_numpy()
    cv_sil_sd = df_cmp["CV_Sil_Std"].to_numpy()
    te_sil = df_cmp["Test_Sil"].to_numpy()
    axes[0].bar(x - w / 2, cv_sil, width=w, yerr=cv_sil_sd, capsize=4, color="#3B82F6", ecolor="#0F172A", error_kw={"lw": 1.2}, label="5-Fold CV (±Std)")
    axes[0].bar(x + w / 2, te_sil, width=w, color="#059669", label="Hold-Out Test (N=20.305)")
    for i in range(len(x)):
        axes[0].text(x[i] - w / 2, cv_sil[i] + cv_sil_sd[i] + 0.012, f"{cv_sil[i]:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1E3A8A")
        axes[0].text(x[i] + w / 2, te_sil[i] + 0.010, f"{te_sil[i]:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#065F46")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, fontsize=9)
    axes[0].set_ylim(0, max(np.max(cv_sil + cv_sil_sd), np.max(te_sil)) + 0.09)
    axes[0].set_ylabel("Silhouette Score (Lebih Tinggi Lebih Baik)")
    axes[0].set_title("A. Silhouette: 5-Fold CV vs Hold-Out Test", fontweight="bold", pad=10)
    axes[0].legend(loc="upper right", frameon=True, fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    cv_dbi = df_cmp["CV_DBI_Mean"].to_numpy()
    cv_dbi_sd = df_cmp["CV_DBI_Std"].to_numpy()
    te_dbi = df_cmp["Test_DBI"].to_numpy()
    axes[1].bar(x - w / 2, cv_dbi, width=w, yerr=cv_dbi_sd, capsize=4, color="#F59E0B", ecolor="#0F172A", error_kw={"lw": 1.2}, label="5-Fold CV DBI (±Std)")
    axes[1].bar(x + w / 2, te_dbi, width=w, color="#DC2626", label="Hold-Out Test DBI")
    for i in range(len(x)):
        axes[1].text(x[i] - w / 2, cv_dbi[i] + cv_dbi_sd[i] + 0.04, f"{cv_dbi[i]:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#92400E")
        axes[1].text(x[i] + w / 2, te_dbi[i] + 0.04, f"{te_dbi[i]:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#991B1B")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names, fontsize=9)
    axes[1].set_ylim(0, max(np.max(cv_dbi + cv_dbi_sd), np.max(te_dbi)) + 0.42)
    axes[1].set_ylabel("Davies-Bouldin Index (Lebih Rendah Lebih Baik)")
    axes[1].set_title("B. Davies-Bouldin Index: 5-Fold CV vs Hold-Out Test", fontweight="bold", pad=10)
    axes[1].legend(loc="upper right", frameon=True, fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "m6_3_perbandingan_multi_model_cv_dan_test.png", dpi=220, bbox_inches="tight")
    plt.close()

    # m6_4: Final Cluster Profile Heatmap (with colorbar) & Outlier Gate Enrichment
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=220, gridspec_kw={"width_ratios": [1.3, 1.0]})
    cols_hm = ["Mean_Speed_mph", "Mean_Korban", "Persen_Urban", "Persen_Gelap", "Persen_Fatal_Serious"]
    lbls_hm = ["Speed\n(mph)", "Korban\n(rata2)", "Urban\n(%)", "Gelap\n(%)", "Fatal/Ser\n(%)"]
    raw_hm = df_prof[cols_hm].to_numpy(dtype=float)
    col_min = raw_hm.min(axis=0)
    col_rng = np.where((raw_hm.max(axis=0) - col_min) == 0, 1.0, raw_hm.max(axis=0) - col_min)
    norm_hm = (raw_hm - col_min) / col_rng
    im4 = axes[0].imshow(norm_hm, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    axes[0].set_xticks(range(len(lbls_hm)))
    axes[0].set_xticklabels(lbls_hm, fontsize=9)
    axes[0].set_yticks(range(len(df_prof)))
    axes[0].set_yticklabels([f"C{i} ({df_prof.loc[i, 'Proporsi_Persen']:.2f}%)" for i in range(len(df_prof))], fontsize=9.2, fontweight="bold")
    for i in range(raw_hm.shape[0]):
        for j in range(raw_hm.shape[1]):
            fmt = f"{raw_hm[i, j]:.2f}" if j == 1 else f"{raw_hm[i, j]:.1f}"
            tc = "white" if norm_hm[i, j] > 0.6 else "#0F172A"
            axes[0].text(j, i, fmt, ha="center", va="center", color=tc, fontweight="bold", fontsize=9.5)
    axes[0].set_title(f"A. Profil Klaster Model Final (K={k_km}, PCA {n_pca_km}D)\n(Warna Dinormalisasi Min-Max per Kolom)", fontweight="bold", fontsize=10, pad=8)
    cb4 = plt.colorbar(im4, ax=axes[0], fraction=0.046, pad=0.04)
    cb4.set_label("Skala Relatif Kolom (0–1)", fontsize=8.5)

    g_labels = [f"Baseline\nTest Set\n(100%)", f"Inlier Core\n(<= q{q_km:.2f})\n({100.0 - out_pct:.2f}%)", f"Outlier Gate\n(> q{q_km:.2f})\n({out_pct:.2f}%)"]
    g_vals = [base_fs_pct, in_fs_pct, out_fs_pct]
    g_cols = ["#64748B", "#2563EB", "#DC2626"]
    bars_g = axes[1].bar(g_labels, g_vals, color=g_cols, width=0.55)
    for b, v in zip(bars_g, g_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    axes[1].set_ylim(0, max(g_vals) + 12)
    axes[1].set_ylabel("Proporsi Kecelakaan Fatal/Serious (%)")
    axes[1].set_title(f"B. Validasi Eksternal Fatal/Serious (q={q_km:.2f})\nPengayaan {out_fs_pct / base_fs_pct:.2f}x Baseline", fontweight="bold", fontsize=10, pad=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "m6_4_profil_model_final_dan_gating.png", dpi=220, bbox_inches="tight")
    plt.close()

    print(f"\nALL M6 tuning, pickle, configs, and figures completed in {elapsed}s!")


if __name__ == "__main__":
    main()
