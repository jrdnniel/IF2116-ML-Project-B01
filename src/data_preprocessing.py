"""Pemuatan data, sanitasi kode sentinel STATS19, dan partisi Train/Test terkunci."""

from pathlib import Path
import numpy as np
import pandas as pd

PETA_SENTINEL = {
    "road_type": [-1, 9],
    "light_conditions": [-1, 7],
    "weather_conditions": [-1, 8, 9],
    "road_surface_conditions": [-1, 9],
    "urban_or_rural_area": [-1, 3],
    "speed_limit": [-1, 99],
}


def load_clean_coordinates(csv_path: str | Path) -> pd.DataFrame:
    """Memuat CSV STATS19 dan membuang baris tanpa koordinat valid."""
    df_raw = pd.read_csv(csv_path, low_memory=False)
    return df_raw.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)


def sanitasi_dasar(df_in: pd.DataFrame) -> pd.DataFrame:
    """Mengonversi seluruh kode sentinel administratif STATS19 menjadi NaN."""
    df = df_in.copy()
    for kol, kode in PETA_SENTINEL.items():
        if kol in df.columns:
            df[kol] = df[kol].replace(kode, np.nan)
    return df


def split_train_test(df: pd.DataFrame, train_ratio: float = 0.8, seed: int = 42):
    """Membagi dataset secara deterministik menjadi Training Set dan Hold-Out Test Set."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(df))
    n_train = int(train_ratio * len(df))
    df_tr = df.iloc[idx[:n_train]].reset_index(drop=True)
    df_te = df.iloc[idx[n_train:]].reset_index(drop=True)
    return df_tr, df_te
