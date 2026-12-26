# IF2116-ML-Project-B01 — Klasterisasi Karakteristik Lokasi dan Kejadian Kecelakaan Lalu Lintas

Repositori resmi Final Project **IF2116 Pembelajaran Mesin** oleh **Kelompok B01** (Project ID: `B01`), mengintegrasikan seluruh eksperimen *end-to-end classical machine learning* dari **Milestone 1 (UTS)** hingga **Milestone 7 & Final Project Presentation (UAS)**.

## Identitas Kelompok B01

| No | Nama Lengkap | NIM |
| :--- | :--- | :--- |
| 1 | **Kevin Rorista Kaban** | `231112119` |
| 2 | **Fadillah Rasyd** | `231112885` |
| 3 | **Jordanniel Sihombing** | `231112048` |

* **Topik:** Karakteristik Lokasi dan Kejadian Kecelakaan Lalu Lintas (*Unsupervised Clustering + PCA + Mahalanobis Outlier Gating*)
* **Dataset:** UK Department for Transport (DfT) Road Safety Data — Collisions 2025 (STATS19), `101.525` baris × `44` kolom (`101.523` valid), SHA-256 `e699c19bdb82e47e449b6f3381ac87631865f6a31cef118c9955ba80ca870e2b`.
* **Disiplin Anti-Leakage:** Kolom `collision_severity` **dikecualikan 100%** dari fitur input (`20D` hasil seleksi *unsupervised* → `PCA 6D = 85,02%` varians), sehingga validasi *Fatal/Serious* pasca-klasterisasi murni bersifat eksternal.
* **Model Final Terpilih:** **Tuned Hybrid Outlier-Gated K-Means++** (`n_pca=6 [85,02% varians]`, `K=3`, `q_gate=0,99`, `n_init=12`, `seed=42`).
* **Performa 5-Fold CV (`81.218` baris):** `CV Silhouette = 0,3679 ± 0,0083` (`+73,0%` vs Baseline M3 `0,2127 ± 0,0473`, `5,7×` lebih stabil) | `CV DBI = 1,2014 ± 0,0350`.
* **Performa Hold-Out Test (`20.305` baris):** `Silhouette = 0,3751` | `DBI = 1,1920` | `CHI = 7.554,4` | `Multi-Seed ARI = 1,0000` | `Bootstrap End-to-End ARI = 0,9937 ± 0,0048` | `Outlier Gate (>q0,99) Fatal/Serious = 50,00%` (`1,90×` baseline `26,30%`).
* **Repositori GitHub:** <https://github.com/jrdnniel/IF2116-ML-Project-B01>

## Cara Menjalankan Ulang Eksperimen

```bash
pip install -r requirements.txt
# Letakkan dft-road-casualty-statistics-collision-2025.csv di data/raw/
sha256sum -c data/raw/dataset_checksum.sha256

# (Opsional) Jalankan ulang penuh 62 trials x 5-Fold CV (310 fits) & simpan ulang .pkl
python experiments/hyperparameter_tuning/run_m6_tuning.py

# Jalankan ulang evaluasi final M7 (Explainability, Error Analysis, Robustness, & Grafik)
python models/final_model/reproduce_final_model_b01.py
```

Lihat panduan lengkap di `reproducibility/run_instructions.md` dan konfigurasi terkunci di `reproducibility/experiment_config.json`.
