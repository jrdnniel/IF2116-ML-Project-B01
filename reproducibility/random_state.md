# Kebijakan Penguncian Random State — Proyek B01

Seluruh eksperimen Milestone 1 hingga Milestone 7 menggunakan **`seed = 42`** sebagai seed utama:
1. **Partisi Train/Test (`80/20`):** `np.random.RandomState(42).permutation(101523)`.
2. **Partisi 5-Fold CV (M6):** `np.random.RandomState(42).permutation(81218)` dan subsampel Silhouette per fold `np.random.RandomState(42 + fold_idx).choice(n_val, 3000, replace=False)`.
3. **Evaluasi Subsampel Silhouette Hold-Out Test (`n = 3.000`):** `np.random.RandomState(42).choice(20305, 3000, replace=False)`.
4. **Inisialisasi Multi-Start K-Means++ (`n_init = 12`):** `np.random.seed(42 + r * 17)` untuk `r = 0..11`.
5. **Uji Robustness Multi-Seed (10 seeds):** `[42, 101, 202, 303, 404, 505, 606, 707, 808, 909]` menghasilkan `Mean ARI = 1,0000 ± 0,0000` (`Flip = 0,00%`).
6. **Uji Robustness Bootstrap End-to-End (5× 80% Train, refit pipeline + PCA + model):** `np.random.RandomState(1000 + b)` untuk `b = 0..4` menghasilkan `Mean ARI = 0,9937 ± 0,0048` (`Flip = 0,37%`).
7. **Uji Robustness Gaussian Noise (5 runs per sigma pada ruang PCA 6D):** `np.random.RandomState(s)` untuk `s ∈ [2025, 2026, 2027, 2028, 2029]`.
