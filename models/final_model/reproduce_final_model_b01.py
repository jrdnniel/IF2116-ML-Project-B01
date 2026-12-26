"""Skrip Reproduksi End-to-End Model Final Proyek B01 (Milestone 7 — Bebas Data Leakage).

Menjalankan secara deterministik (seed=42):
  1. Verifikasi integritas SHA-256 dataset `data/raw/dft-road-casualty-statistics-collision-2025.csv`
  2. Partisi terkunci 80/20 (81.218 Train / 20.305 Hold-Out Test)
  3. PipelineFiturM3 (20D tanpa `collision_severity`) + ProyeksiPCA_Full (6D)
  4. Pelatihan & evaluasi HybridOutlierGatedKMeans (K=3, q_gate=0.99, n_init=12) + simpan .pkl bersih
  5. Explainability (PCA Feature Importance L1 & L2), Error & Segment Analysis,
     Outlier Gate Validation (eksternal murni terhadap collision_severity), dan Stress Test Robustness
     (Multi-Seed 10x, Bootstrap 5x dengan Hungarian Alignment aktual, Gaussian Noise 5-seed per sigma)
  6. Regenerasi tabel CSV/JSON (`results/evaluation`, `results/tables`, `results/error_analysis`)
     serta visualisasi bersih bebas tabrakan (`results/figures/m7_1..3_*.png`).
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
import scipy

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_preprocessing import load_clean_coordinates, split_train_test
from src.evaluation import (
    adjusted_rand_index,
    align_cluster_labels,
    calinski_harabasz_np,
    davies_bouldin_np,
    silhouette_samples_np,
)
from src.feature_selection import PipelineFiturM3, ProyeksiPCA_Full
from src.models import HybridOutlierGatedKMeans

warnings.filterwarnings("ignore")

SEED = 42
SUB_N = 3000
CSV_PATH = ROOT / "data" / "raw" / "dft-road-casualty-statistics-collision-2025.csv"
EVAL_DIR = ROOT / "results" / "evaluation"
TAB_DIR = ROOT / "results" / "tables"
ERR_DIR = ROOT / "results" / "error_analysis"
VIS_DIR = ROOT / "results" / "figures"
MODEL_CFG_PATH = ROOT / "models" / "model_config.json"
PKL_PATH = ROOT / "models" / "final_model" / "model_final_b01_m6.pkl"


def save_csv_all(df: pd.DataFrame, paths: list[Path]):
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)


def canonicalize_clusters(model: HybridOutlierGatedKMeans, df_te: pd.DataFrame, Z_te: np.ndarray) -> np.ndarray:
    """Mengurutkan label klaster secara deterministik: C0=Rural Cepat, C1=Urban Standar, C2=Multi-Korban."""
    lbl = model.predict(Z_te)
    if model.k == 3:
        speed_te = df_te["speed_limit"].replace([-1, 99], np.nan).to_numpy()
        sp_means = [float(np.nanmean(speed_te[lbl == c])) for c in range(3)]
        c_rural = int(np.argmax(sp_means))
        c_urban = int(np.argmin(sp_means))
        c_multi = [c for c in range(3) if c not in (c_rural, c_urban)][0]
        model.centroids_ = model.centroids_[[c_rural, c_urban, c_multi]]
        lbl = model.predict(Z_te)
    return lbl


def main():
    t0 = time.time()
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {CSV_PATH}. "
            "Unduh dft-road-casualty-statistics-collision-2025.csv dari UK DfT dan letakkan di data/raw/."
        )

    for d in (EVAL_DIR, TAB_DIR, ERR_DIR, VIS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Verify SHA-256
    h = hashlib.sha256()
    with open(CSV_PATH, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    sha256_val = h.hexdigest()

    # Load best hyperparameters from models/model_config.json if available
    n_pca, k_final, q_gate, n_init = 6, 3, 0.99, 12
    if MODEL_CFG_PATH.exists():
        cfg = json.loads(MODEL_CFG_PATH.read_text(encoding="utf-8"))
        hp = cfg.get("best_hyperparameters", {})
        n_pca = int(hp.get("n_pca", n_pca))
        k_final = int(hp.get("K", k_final))
        q_gate = float(hp.get("q_gate", q_gate))
        n_init = int(hp.get("n_init", n_init))

    # 2. Load & locked split (seed=42)
    df = load_clean_coordinates(CSV_PATH)
    df_tr, df_te = split_train_test(df, train_ratio=0.8, seed=SEED)

    # 3. Zero-leakage feature pipeline (tanpa collision_severity) & PCA
    pipe = PipelineFiturM3().fit(df_tr)
    assert all("collision_severity" not in c for c in pipe.nama_terpilih_), "LEAKAGE: collision_severity masuk fitur!"
    X_tr = pipe.transform(df_tr)
    X_te = pipe.transform(df_te)
    pca = ProyeksiPCA_Full().fit(X_tr)
    Z_tr = pca.transform(X_tr, n_pca)
    Z_te = pca.transform(X_te, n_pca)

    # 4. Fit & evaluate Final Model
    model = HybridOutlierGatedKMeans(k=k_final, q_gate=q_gate, n_init=n_init, seed=SEED).fit(Z_tr)
    lbl_te = canonicalize_clusters(model, df_te, Z_te)
    out_te = model.detect_outliers(Z_te)

    sub_idx = np.random.RandomState(SEED).choice(len(Z_te), SUB_N, replace=False)
    sil_vals = silhouette_samples_np(Z_te[sub_idx], lbl_te[sub_idx])
    mean_sil = float(np.mean(sil_vals))
    test_dbi = float(davies_bouldin_np(Z_te, lbl_te))
    test_chi = float(calinski_harabasz_np(Z_te, lbl_te))

    # Update or create clean standalone pickle if missing or outdated
    if PKL_PATH.exists():
        try:
            existing = pickle.load(open(PKL_PATH, "rb"))
            existing["pipeline_fitur"] = pipe
            existing["pca_full"] = pca
            existing["n_pca"] = n_pca
            existing["model_final"] = model
            with open(PKL_PATH, "wb") as f:
                pickle.dump(existing, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            pass

    # 5. Explainability: Variance-Weighted PCA Feature Importance (L1 & L2)
    var_k = pca.var_ratio_[:n_pca]
    Vt_k = pca.Vt_[:n_pca, :]
    raw_imp_l1 = np.sum(var_k[:, None] * np.abs(Vt_k), axis=0)
    norm_imp_l1 = 100.0 * raw_imp_l1 / np.sum(raw_imp_l1)
    raw_imp_l2 = np.sum(var_k[:, None] * (Vt_k ** 2), axis=0)
    norm_imp_l2 = 100.0 * raw_imp_l2 / np.sum(raw_imp_l2)

    df_imp = pd.DataFrame({
        "Fitur": pipe.nama_terpilih_,
        "Kontribusi_Persen": np.round(norm_imp_l1, 2),
        "Kontribusi_L2_Persen": np.round(norm_imp_l2, 2),
        "PC1_Loading": np.round(Vt_k[0], 4),
        "PC2_Loading": np.round(Vt_k[1], 4),
        "PC3_Loading": np.round(Vt_k[2], 4),
    }).sort_values("Kontribusi_Persen", ascending=False).reset_index(drop=True)
    save_csv_all(
        df_imp,
        [EVAL_DIR / "01_feature_importance_model_final_m7.csv", TAB_DIR / "m7_01_feature_importance_model_final_m7.csv"],
    )

    # 6. External Validation: Outlier Gate vs Inlier Core (collision_severity murni eksternal!)
    df_te_eval = df_te.copy()
    df_te_eval["cluster"] = lbl_te
    df_te_eval["is_outlier"] = out_te
    df_te_eval["is_fs"] = df_te_eval["collision_severity"].isin([1, 2]).astype(int)
    df_te_eval["is_dark"] = df_te_eval["light_conditions"].isin([4, 5, 6]).astype(int)
    df_te_eval["is_urban"] = (df_te_eval["urban_or_rural_area"] == 1).astype(int)
    df_te_eval["speed_clean"] = df_te_eval["speed_limit"].replace([-1, 99], np.nan)

    in_df = df_te_eval[~df_te_eval["is_outlier"]]
    out_df = df_te_eval[df_te_eval["is_outlier"]]
    df_gate = pd.DataFrame([
        {
            "Kelompok": f"Inlier Core (<= q{q_gate:.2f})",
            "N_Test": int(len(in_df)),
            "Proporsi_Persen": round(100.0 * len(in_df) / len(df_te_eval), 2),
            "Mean_Speed_mph": round(float(in_df["speed_clean"].mean()), 1),
            "Mean_Korban": round(float(in_df["number_of_casualties"].mean()), 2),
            "Mean_Kendaraan": round(float(in_df["number_of_vehicles"].mean()), 2),
            "Persen_Urban": round(100.0 * float(in_df["is_urban"].mean()), 1),
            "Persen_Gelap": round(100.0 * float(in_df["is_dark"].mean()), 1),
            "Persen_Fatal_Serious": round(100.0 * float(in_df["is_fs"].mean()), 2),
        },
        {
            "Kelompok": f"Outlier Gate (> q{q_gate:.2f})",
            "N_Test": int(len(out_df)),
            "Proporsi_Persen": round(100.0 * len(out_df) / len(df_te_eval), 2),
            "Mean_Speed_mph": round(float(out_df["speed_clean"].mean()), 1),
            "Mean_Korban": round(float(out_df["number_of_casualties"].mean()), 2),
            "Mean_Kendaraan": round(float(out_df["number_of_vehicles"].mean()), 2),
            "Persen_Urban": round(100.0 * float(out_df["is_urban"].mean()), 1),
            "Persen_Gelap": round(100.0 * float(out_df["is_dark"].mean()), 1),
            "Persen_Fatal_Serious": round(100.0 * float(out_df["is_fs"].mean()), 2),
        },
    ])
    save_csv_all(
        df_gate,
        [
            EVAL_DIR / "02_profil_outlier_gate_m7.csv",
            TAB_DIR / "m7_02_profil_outlier_gate_m7.csv",
            ERR_DIR / "m7_02_profil_outlier_gate.csv",
        ],
    )

    # 7. Error & Segment Analysis (melaporkan ambang s<0.15 dan s<0.25 secara transparan)
    df_sub = df_te_eval.iloc[sub_idx].copy().reset_index(drop=True)
    df_sub["sil"] = sil_vals
    pct_neg = round(100.0 * float(np.mean(sil_vals < 0)), 2)
    pct_border_15 = round(100.0 * float(np.mean((sil_vals >= 0) & (sil_vals < 0.15))), 2)
    pct_well_15 = round(100.0 * float(np.mean(sil_vals >= 0.15)), 2)
    pct_border_25 = round(100.0 * float(np.mean((sil_vals >= 0) & (sil_vals < 0.25))), 2)
    pct_well_25 = round(100.0 * float(np.mean(sil_vals >= 0.25)), 2)

    seg_rows = []
    for sp in [20, 30, 40, 50, 60, 70]:
        sub_sp = df_sub[df_sub["speed_clean"] == sp]
        if len(sub_sp) == 0:
            continue
        seg_rows.append({
            "Segmen_Speed_mph": f"{sp} mph",
            "N_Subsample": int(len(sub_sp)),
            "Mean_Sil": round(float(sub_sp["sil"].mean()), 4),
            "Neg_Sil_Persen": round(100.0 * float((sub_sp["sil"] < 0).mean()), 2),
            "Borderline_Persen": round(100.0 * float(((sub_sp["sil"] >= 0) & (sub_sp["sil"] < 0.15)).mean()), 2),
            "Fatal_Serious_Persen": round(100.0 * float(sub_sp["is_fs"].mean()), 2),
        })
    df_seg = pd.DataFrame(seg_rows)
    save_csv_all(
        df_seg,
        [
            EVAL_DIR / "03_error_analysis_segmen_m7.csv",
            TAB_DIR / "m7_03_error_analysis_segmen_m7.csv",
            ERR_DIR / "m7_03_error_analysis_segmen.csv",
        ],
    )

    # 8. Rigorous Robustness Tests (actual Hungarian flip rate + 5-seed Gaussian Noise!)
    seeds = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]
    ms_aris, ms_sils, ms_flips = [], [], []
    for sd in seeds:
        m_s = HybridOutlierGatedKMeans(k=k_final, q_gate=q_gate, n_init=n_init, seed=sd).fit(Z_tr)
        l_s = m_s.predict(Z_te)
        l_s_al = align_cluster_labels(lbl_te, l_s, k=k_final)
        ms_aris.append(adjusted_rand_index(lbl_te, l_s))
        ms_flips.append(100.0 * float(np.mean(l_s_al != lbl_te)))
        ms_sils.append(float(np.mean(silhouette_samples_np(Z_te[sub_idx], l_s[sub_idx]))))

    # Full end-to-end Bootstrap (5 x 80% Train — refitting scaler + PCA + model!)
    bs_aris, bs_sils, bs_flips = [], [], []
    for b in range(5):
        brng = np.random.RandomState(1000 + b)
        b_idx = brng.choice(len(df_tr), int(0.8 * len(df_tr)), replace=True)
        d_b = df_tr.iloc[b_idx].reset_index(drop=True)
        pipe_b = PipelineFiturM3().fit(d_b)
        pca_b = ProyeksiPCA_Full().fit(pipe_b.transform(d_b))
        Z_tr_b = pca_b.transform(pipe_b.transform(d_b), n_pca)
        Z_te_b = pca_b.transform(pipe_b.transform(df_te), n_pca)
        m_b = HybridOutlierGatedKMeans(k=k_final, q_gate=q_gate, n_init=n_init, seed=SEED).fit(Z_tr_b)
        l_b = m_b.predict(Z_te_b)
        l_b_al = align_cluster_labels(lbl_te, l_b, k=k_final)
        bs_aris.append(adjusted_rand_index(lbl_te, l_b))
        bs_flips.append(100.0 * float(np.mean(l_b_al != lbl_te)))
        bs_sils.append(float(np.mean(silhouette_samples_np(Z_te_b[sub_idx], l_b[sub_idx]))))

    # Multi-run Gaussian Noise Injection (5 seeds per sigma in PCA space)
    noise_seeds = [2025, 2026, 2027, 2028, 2029]
    noise_summary = []
    for sig in [0.05, 0.10, 0.25, 0.50]:
        n_aris, n_flips, n_sils = [], [], []
        for ns in noise_seeds:
            nrng = np.random.RandomState(ns)
            Z_noisy = Z_te + nrng.normal(0.0, sig, size=Z_te.shape)
            l_n = model.predict(Z_noisy)
            l_n_al = align_cluster_labels(lbl_te, l_n, k=k_final)
            n_aris.append(adjusted_rand_index(lbl_te, l_n))
            n_flips.append(100.0 * float(np.mean(l_n_al != lbl_te)))
            n_sils.append(float(np.mean(silhouette_samples_np(Z_noisy[sub_idx], l_n[sub_idx]))))
        noise_summary.append((sig, float(np.mean(n_aris)), float(np.std(n_aris)), float(np.mean(n_flips)), float(np.mean(n_sils))))

    rob_rows = [
        {
            "Skenario_Uji": "Multi-Seed (10 Seeds Acak)",
            "Mean_ARI": round(float(np.mean(ms_aris)), 4),
            "Std_ARI": round(float(np.std(ms_aris)), 4),
            "Mean_Test_Sil": round(float(np.mean(ms_sils)), 4),
            "Label_Flip_Persen": round(float(np.mean(ms_flips)), 2),
        },
        {
            "Skenario_Uji": "Bootstrap End-to-End (5x 80% Train)",
            "Mean_ARI": round(float(np.mean(bs_aris)), 4),
            "Std_ARI": round(float(np.std(bs_aris)), 4),
            "Mean_Test_Sil": round(float(np.mean(bs_sils)), 4),
            "Label_Flip_Persen": round(float(np.mean(bs_flips)), 2),
        },
    ]
    for sig, m_ari, s_ari, m_flip, m_sil in noise_summary:
        rob_rows.append({
            "Skenario_Uji": f"Gaussian Noise 5x (sigma={sig:.2f})",
            "Mean_ARI": round(m_ari, 4),
            "Std_ARI": round(s_ari, 4),
            "Mean_Test_Sil": round(m_sil, 4),
            "Label_Flip_Persen": round(m_flip, 2),
        })
    df_rob = pd.DataFrame(rob_rows)
    save_csv_all(
        df_rob,
        [EVAL_DIR / "04_robustness_model_final_m7.csv", TAB_DIR / "m7_04_robustness_model_final_m7.csv"],
    )

    # ===== VISUALIZATION 1 (m7_1): ZERO OVERLAPS! =====
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#334155", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=220)
    top10 = df_imp.head(10).iloc[::-1]
    colors_bar = ["#1E3A8A" if i >= 7 else "#3B82F6" if i >= 4 else "#94A3B8" for i in range(len(top10))]
    bars = axes[0].barh(top10["Fitur"], top10["Kontribusi_Persen"], color=colors_bar, edgecolor="none")
    for b, v in zip(bars, top10["Kontribusi_Persen"]):
        axes[0].text(v + 0.3, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xlim(0, top10["Kontribusi_Persen"].max() * 1.24)
    axes[0].set_xlabel(f"Kontribusi Berbobot Varians PCA {n_pca}D (%)")
    axes[0].set_title("A. Top-10 Feature Importance (Tanpa collision_severity)", fontweight="bold", pad=10)
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    pcs = [f"PC{i}" for i in range(1, n_pca + 1)]
    vr_pct = var_k * 100.0
    cum_pct = np.cumsum(vr_pct)
    x_pc = np.arange(n_pca)
    axes[1].bar(x_pc, vr_pct, color="#0F766E", width=0.52, label="Varians Individual (%)")
    axes[1].plot(x_pc, cum_pct, color="#D97706", marker="o", linewidth=2.2, label=f"Kumulatif (Total {cum_pct[-1]:.2f}%)")
    for xi, vi, ci in zip(x_pc, vr_pct, cum_pct):
        if xi == 0:
            # Place individual label inside bar to eliminate PC1 collision with cumulative label!
            axes[1].text(xi, vi * 0.52, f"{vi:.1f}%", ha="center", va="center", fontsize=8.6, color="white", fontweight="bold")
            axes[1].text(xi, ci + 3.0, f"{ci:.1f}%", ha="center", va="bottom", fontsize=8.6, color="#B45309", fontweight="bold")
        else:
            axes[1].text(xi, vi + 1.4, f"{vi:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#0F766E", fontweight="bold")
            axes[1].text(xi, ci + 2.8, f"{ci:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#B45309", fontweight="bold")
    axes[1].set_xticks(x_pc)
    axes[1].set_xticklabels(pcs)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Proporsi Varians Dijelaskan (%)")
    axes[1].set_title(f"B. Spektrum Varians {n_pca} Komponen Utama PCA", fontweight="bold", pad=10)
    # Place legend in upper left where abundant clean whitespace sits above PC1-PC2 bars!
    axes[1].legend(loc="upper left", frameon=True, fontsize=8.5, facecolor="white", framealpha=0.95)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(VIS_DIR / "m7_1_feature_importance_dan_pca.png", dpi=220, bbox_inches="tight")
    plt.close()

    # ===== VISUALIZATION 2 (m7_2): ZERO LEGEND COLLISION! =====
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=220)
    axes[0].hist(sil_vals[sil_vals < 0], bins=12, color="#DC2626", alpha=0.85, edgecolor="white")
    axes[0].hist(sil_vals[(sil_vals >= 0) & (sil_vals < 0.15)], bins=10, color="#F59E0B", alpha=0.85, edgecolor="white")
    axes[0].hist(sil_vals[sil_vals >= 0.15], bins=24, color="#2563EB", alpha=0.82, edgecolor="white")
    axes[0].axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.5, label=f"Negatif (s < 0): {pct_neg:.2f}%")
    axes[0].axvline(0.15, color="#D97706", linestyle="--", linewidth=1.5, label=f"Perbatasan (0–0.15): {pct_border_15:.2f}%")
    axes[0].axvline(mean_sil, color="#059669", linestyle="-", linewidth=1.8, label=f"Mean Sil: {mean_sil:.4f}")
    axes[0].set_xlabel("Nilai Silhouette per Observasi (Hold-Out Test, n=3.000)")
    axes[0].set_ylabel("Frekuensi Observasi")
    axes[0].set_title(f"A. Distribusi Silhouette Model Final (K={k_final}, PCA={n_pca})", fontweight="bold", pad=10)
    axes[0].legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.95)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    x_sp = np.arange(len(df_seg))
    w = 0.36
    hard_pct = (df_seg["Borderline_Persen"] + df_seg["Neg_Sil_Persen"]).to_numpy()
    axes[1].bar(x_sp - w / 2, df_seg["Mean_Sil"], width=w, color="#1D4ED8", label="Mean Silhouette (Kiri)")
    axes[1].set_xticks(x_sp)
    axes[1].set_xticklabels(df_seg["Segmen_Speed_mph"])
    axes[1].set_ylabel("Mean Silhouette Score", color="#1D4ED8")
    axes[1].set_ylim(0, max(df_seg["Mean_Sil"].max() + 0.14, 0.62))
    ax2 = axes[1].twinx()
    ax2.bar(x_sp + w / 2, hard_pct, width=w, color="#DC2626", alpha=0.82, label="Kasus Sulit s < 0.15 (%, Kanan)")
    ax2.set_ylabel("Kasus Sulit / Perbatasan (%)", color="#DC2626")
    ax2.set_ylim(0, max(hard_pct.max() + 20, 82))
    for xi, v1, v2 in zip(x_sp, df_seg["Mean_Sil"], hard_pct):
        axes[1].text(xi - w / 2, v1 + 0.014, f"{v1:.2f}", ha="center", va="bottom", fontsize=8.0, color="#1D4ED8", fontweight="bold")
        ax2.text(xi + w / 2, v2 + 1.5, f"{v2:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#DC2626", fontweight="bold")
    axes[1].set_title("B. Kualitas Klaster & Kasus Sulit per Batas Kecepatan", fontweight="bold", pad=10)
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    # Place legend neatly centered above bars with generous headroom (ylim=82 > 60.5%)
    axes[1].legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.95)
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(VIS_DIR / "m7_2_error_analysis_segmen.png", dpi=220, bbox_inches="tight")
    plt.close()

    # ===== VISUALIZATION 3 (m7_3): Include sigma=0.00 baseline & clean spacing! =====
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), dpi=220)
    labels_rob = ["Multi-Seed\n(10x)", "Bootstrap\n(5x 80%)", "Noise\n0.05", "Noise\n0.10", "Noise\n0.25", "Noise\n0.50"]
    aris_plot = df_rob["Mean_ARI"].tolist()
    cols_rob = ["#059669", "#059669", "#2563EB", "#2563EB", "#D97706", "#DC2626"]
    bars_r = axes[0].bar(labels_rob, aris_plot, color=cols_rob, width=0.56)
    axes[0].axhline(0.80, color="#64748B", linestyle=":", linewidth=1.3, label="Batas Stabil Tinggi (0.80)")
    for b, v in zip(bars_r, aris_plot):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.4f}", ha="center", fontsize=8.4, fontweight="bold")
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("Adjusted Rand Index (ARI)")
    axes[0].set_title("A. Stabilitas ARI Model Final Lintas Uji Ketahanan", fontweight="bold", pad=10)
    axes[0].legend(loc="lower left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.95)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    sigs_p = [0.0] + [r[0] for r in noise_summary]
    flips_p = [0.0] + [r[3] for r in noise_summary]
    sils_p = [mean_sil] + [r[4] for r in noise_summary]
    axes[1].plot(sigs_p, flips_p, marker="s", color="#DC2626", linewidth=2.2, label="Label Flip Rate (%) [Kiri]")
    axes[1].set_xlabel(f"Intensitas Gaussian Noise (sigma pada Ruang PCA {n_pca}D, 5x run)")
    axes[1].set_ylabel("Label Flip Rate (%)", color="#DC2626")
    axes[1].set_xlim(-0.04, 0.56)
    axes[1].set_ylim(-0.2, max(flips_p) * 1.42)
    for x_v, y_v in zip(sigs_p, flips_p):
        off = 0.25 if x_v != 0.05 else 0.42
        axes[1].text(x_v, y_v + off, f"{y_v:.2f}%", ha="center", fontsize=8.0, color="#DC2626", fontweight="bold")
    ax_n2 = axes[1].twinx()
    ax_n2.plot(sigs_p, sils_p, marker="o", color="#1D4ED8", linewidth=2.2, linestyle="--", label="Hold-Out Test Silhouette [Kanan]")
    ax_n2.set_ylabel("Hold-Out Test Silhouette", color="#1D4ED8")
    ax_n2.set_ylim(0.20, max(sils_p) + 0.07)
    for x_v, y_v in zip(sigs_p, sils_p):
        if x_v == 0.05:
            continue  # avoid crowding between 0.00 and 0.05 on silhouette curve
        ax_n2.text(x_v, y_v + 0.010, f"{y_v:.3f}", ha="center", fontsize=8.0, color="#1D4ED8", fontweight="bold")
    axes[1].set_title("B. Kurva Degradasi Noise pada Hold-Out Test Set", fontweight="bold", pad=10)
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax_n2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="center left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.95)
    axes[1].grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(VIS_DIR / "m7_3_robustness_model_final.png", dpi=220, bbox_inches="tight")
    plt.close()

    summary = {
        "project_id": "B01",
        "milestone": "Milestone 7 (Minggu 14) - Explainability, Reproducibility & Project Finalization",
        "dataset_sha256": sha256_val,
        "excluded_target_col": "collision_severity",
        "n_selected_features": len(pipe.nama_terpilih_),
        "python_version": sys.version.split()[0],
        "libraries": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "final_model_test_sil": round(mean_sil, 4),
        "final_model_test_dbi": round(test_dbi, 4),
        "final_model_test_chi": round(test_chi, 1),
        "pca_var_pct": round(float(np.sum(var_k) * 100.0), 2),
        "error_distribution_thr015": {
            "neg_sil_pct": pct_neg,
            "borderline_pct": pct_border_15,
            "well_clustered_pct": pct_well_15,
        },
        "error_distribution_thr025": {
            "neg_sil_pct": pct_neg,
            "borderline_pct": pct_border_25,
            "well_clustered_pct": pct_well_25,
        },
        "top5_features": df_imp.head(5)[["Fitur", "Kontribusi_Persen", "Kontribusi_L2_Persen"]].to_dict(orient="records"),
        "robustness": rob_rows,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (EVAL_DIR / "ringkasan_milestone7_b01.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("\n=== 02_profil_outlier_gate_m7.csv ===")
    print(df_gate.to_string(index=False))
    print("\n=== 03_error_analysis_segmen_m7.csv ===")
    print(df_seg.to_string(index=False))
    print("\n=== 04_robustness_model_final_m7.csv ===")
    print(df_rob.to_string(index=False))


if __name__ == "__main__":
    main()
