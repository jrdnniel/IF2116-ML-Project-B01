# Arsip Notebook Historis Milestone (M1 – M7)

Folder ini menyimpan **arsip historis** notebook pengerjaan mingguan Kelompok B01 (`Milestone1` hingga `Milestone7`, serta notebook gabungan `IF2116_B01.ipynb`) sebelum dilakukan **audit data leakage final** dan konsolidasi kode modular `src/`.

## Catatan Penting untuk Penilai / Pembaca

1. **Perbedaan Versi (`22D` Pra-Audit vs `20D` Final Bersih):**
   - Pada beberapa notebook historis di folder ini, kolom `collision_severity` sempat ikut masuk ke *one-hot encoding* fitur (menghasilkan ruang fitur `22D`), sehingga angka Silhouette/DBI di dalam arsip ini **tidak digunakan** sebagai hasil akhir proyek.
   - Pada tahap audit *explainability* dan finalisasi (M6–M7), `collision_severity` **dikecualikan 100%** dari seluruh fitur input (menjadi `20D` bersih → `PCA 6D = 85,02%` varians) agar validasi eksternal *Fatal/Serious* bebas dari *target leakage*.

2. **Notebook Final Resmi (100% Sinkron dengan Laporan, Model `.pkl`, dan CSV):**
   Untuk meninjau maupun menjalankan ulang eksperimen final yang bersih dan konsisten dengan seluruh laporan di [`reports/`](../../reports/), gunakan **9 notebook utama** di folder [`notebooks/`](../):
   - `01_data_understanding.ipynb`
   - `02_eda.ipynb`
   - `03_preprocessing.ipynb`
   - `04_baseline_model.ipynb`
   - `05_candidate_models.ipynb`
   - `06_advanced_experiments.ipynb`
   - `07_hyperparameter_tuning.ipynb`
   - `08_model_comparison.ipynb`
   - `09_final_model_evaluation.ipynb`

   Atau jalankan langsung skrip reproduksi deterministik di [`models/final_model/reproduce_final_model_b01.py`](../../models/final_model/reproduce_final_model_b01.py).
