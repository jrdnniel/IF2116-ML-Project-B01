"""Rekayasa 5 fitur domain kecelakaan lalu lintas bebas kebocoran data (tanpa collision_severity)."""

import numpy as np
import pandas as pd
from .data_preprocessing import sanitasi_dasar

FITUR_NUM_ASLI = ["latitude", "longitude", "speed_limit", "number_of_vehicles", "number_of_casualties"]
FITUR_KAT_ASLI = [
    "urban_or_rural_area", "road_type", "light_conditions",
    "weather_conditions", "road_surface_conditions",
]


def buat_fitur_domain(df_in: pd.DataFrame):
    """Menambahkan 5 fitur rekayasa domain B01 pada DataFrame yang telah disanitasi.

    Catatan anti-leakage: kolom `collision_severity` sengaja dikecualikan dari fitur input
    agar seluruh klaster dan Mahalanobis Outlier Gate murni berbasis karakteristik kejadian & lokasi,
    sehingga proporsi Fatal/Serious dapat digunakan sebagai metrik validasi eksternal pasca-klasterisasi.
    """
    df = sanitasi_dasar(df_in)
    jam = pd.to_datetime(df["time"], format="%H:%M", errors="coerce").dt.hour.fillna(12).astype(int)
    df["siklus_jam_sin"] = np.sin(2.0 * np.pi * jam / 24.0)
    df["siklus_jam_cos"] = np.cos(2.0 * np.pi * jam / 24.0)
    df["rasio_korban_per_kendaraan"] = df["number_of_casualties"] / np.maximum(df["number_of_vehicles"], 1)
    kondisi_gelap = df["light_conditions"].isin([4, 5, 6]).astype(int)
    cuaca_buruk = df["weather_conditions"].isin([2, 3, 4, 5, 6, 7]).astype(int)
    jalan_licin = df["road_surface_conditions"].isin([2, 3, 4, 5]).astype(int)
    junc = df["junction_detail"]
    area_simpang = (junc.notna() & (~junc.isin([0, -1, 99]))).astype(int)
    df["indeks_bahaya_lingkungan"] = kondisi_gelap + cuaca_buruk + jalan_licin + area_simpang
    df["log_kompleksitas_insiden"] = (
        np.log1p(df["number_of_casualties"]) + 0.5 * np.log1p(df["number_of_vehicles"])
    )
    num_cols = list(FITUR_NUM_ASLI) + [
        "rasio_korban_per_kendaraan", "indeks_bahaya_lingkungan",
        "siklus_jam_sin", "siklus_jam_cos", "log_kompleksitas_insiden",
    ]
    return df, num_cols
