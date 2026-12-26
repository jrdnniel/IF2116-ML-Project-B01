# Panduan Menjalankan Ulang Eksperimen (Reproducibility)

## 1. Persiapan Lingkungan
```bash
git clone https://github.com/jrdnniel/IF2116-ML-Project-B01.git IF2116-ML-Project-B01
cd IF2116-ML-Project-B01
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Penempatan & Verifikasi Dataset
Unduh `dft-road-casualty-statistics-collision-2025.csv` dari portal resmi UK DfT dan letakkan di `data/raw/`. Verifikasi hash SHA-256 dari direktori root proyek:
```bash
# Linux/macOS:
sha256sum -c data/raw/dataset_checksum.sha256
# Windows PowerShell:
(Get-FileHash data/raw/dft-road-casualty-statistics-collision-2025.csv -Algorithm SHA256).Hash
# Harus cocok: E699C19BDB82E47E449B6F3381AC87631865F6A31CEF118C9955BA80CA870E2B
```

## 3. Eksekusi Reproduksi End-to-End (Bebas `collision_severity`)
1. **Hyperparameter Tuning M6 penuh (62 trials × 5-Fold CV = 310 fits) + serialisasi `model_final_b01_m6.pkl` bersih (`src.*`):**
   ```bash
   python experiments/hyperparameter_tuning/run_m6_tuning.py
   ```
2. **Evaluasi Akhir M7 (Interpretabilitas PCA 6D, Validasi Eksternal Outlier Gate, Error Analysis, Robustness, & Visualisasi):**
   ```bash
   python models/final_model/reproduce_final_model_b01.py
   ```
3. **Notebook Interaktif:** Jalankan berurutan `notebooks/01_data_understanding.ipynb` hingga `notebooks/09_final_model_evaluation.ipynb` (*Kernel > Restart & Run All*).

## 4. Keluaran Terverifikasi (`seed = 42`, `20D` → `PCA 6D [85,02%]`)
* `CV Silhouette = 0,3679 ± 0,0083` | `CV DBI = 1,2014 ± 0,0350`
* `Test Silhouette = 0,3751` | `Test DBI = 1,1920` | `Test CHI = 7.554,4`
* `Outlier Gate (> q0,99) = 0,93% (188 insiden)` → `50,00% Fatal/Serious` (`1,90×` baseline `26,30%`)
* `Multi-Seed ARI = 1,0000 ± 0,0000` | `Bootstrap End-to-End ARI = 0,9937 ± 0,0048 (Flip 0,37%)`
