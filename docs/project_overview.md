# Project Overview — IF2116-ML-Project-B01

* **Project ID:** `B01`
* **Kelompok:** Kelompok B01 (Kevin Rorista Kaban — `231112119`, Fadillah Rasyd — `231112885`, Jordanniel Sihombing — `231112048`)
* **Mata Kuliah:** IF2116 Pembelajaran Mesin (Semester Ganjil 2026/2027)
* **Pendekatan:** *Classical Machine Learning — Unsupervised Clustering*, Reduksi Dimensi *PCA (SVD)*, dan *Mahalanobis Outlier Gating*.

Proyek ini membangun alur kerja pemelajaran mesin tanpa supervisi yang bebas kebocoran data (*zero data leakage*) untuk mengelompokkan **101.523 kecelakaan lalu lintas valid** di Inggris Raya tahun 2025 (UK DfT STATS19) menjadi tiga segmen operasional yang tajam sekaligus menyaring insiden ekstrem berisiko tinggi (*Fatal/Serious*).

## Ringkasan Progres M1–M7
1. **M1 (UTS):** Audit 44 kolom, sanitasi sentinel, 4 fitur domain awal, Baseline K-Means, PCA 8D, Bisecting K-Means, Ward, Consensus Ensemble.
2. **M2:** Pengembangan model tambahan (GMM Diagonal/Full, Fuzzy C-Means, DBSCAN cKDTree).
3. **M3:** Rekayasa 5 fitur domain & seleksi fitur *unsupervised* (`Var >= 0,02`, `|r| <= 0,85`) bebas `collision_severity` menjadi 20D (`Baseline M3`).
4. **M4:** Representasi domain DSR-B01, K-Medoids CLARA, dan arsitektur **Hybrid Outlier-Gated K-Means**.
5. **M5:** Audit diagnostik 6 area (*error distribution*, *segment analysis*, *K/threshold sensitivity*, *learning curve*, *robustness*).
6. **M6:** *Hyperparameter tuning* 62 percobaan × 5-Fold CV (310 fits) bebas `collision_severity`, menetapkan **Tuned Hybrid Outlier-Gated K-Means++** (`PCA=6 [85,02%]`, `K=3`, `q_gate=0,99`, `n_init=12`) sebagai Model Final (`CV Sil = 0,3679 ± 0,0083`, `Test Sil = 0,3751`, `Test DBI = 1,1920`, `Test CHI = 7.554,4`).
7. **M7:** Interpretabilitas PCA 6D (L1 & L2), validasi eksternal *Outlier Gate* (`50,00%` *Fatal/Serious* = `1,90×` baseline `26,30%`), *error analysis* (`thr 0,15` & `0,25`), uji ketahanan (*Multi-Seed ARI 1,0000*, *Bootstrap End-to-End ARI 0,9937*, *5x Noise*), dokumentasi *reproducibility*, *Final Presentation Report*, dan slide presentasi UAS.
