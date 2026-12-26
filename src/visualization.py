"""Utilitas visualisasi high-DPI (220 DPI) untuk evaluasi dan interpretasi model B01."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_feature_importance(fitur_list, kontribusi_persen, save_path: str | Path):
    """Menyimpan grafik batang horizontal Top-N kontribusi fitur PCA."""
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=220)
    y = np.arange(len(fitur_list))
    ax.barh(y, kontribusi_persen[::-1], color="#1D4ED8")
    ax.set_yticks(y)
    ax.set_yticklabels(list(fitur_list)[::-1])
    ax.set_xlabel("Kontribusi Berbobot Varians PCA (%)")
    ax.set_title("Feature Importance Model Final B01", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close()
