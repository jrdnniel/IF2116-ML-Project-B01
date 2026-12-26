# Problem Formulation — Proyek B01

## Latar Belakang Masalah
Insiden kecelakaan jalan raya dipengaruhi secara serentak oleh batas kecepatan, lingkungan urban/rural, pencahayaan, cuaca, kondisi permukaan jalan, serta jumlah kendaraan dan korban. Data pelaporan mentah tidak menyediakan label klaster *ground truth*, sehingga otoritas keselamatan jalan memerlukan segmentasi otomatis berbasis *unsupervised learning* yang stabil dan mudah ditafsirkan.

## Tujuan Proyek
1. Menyusun *pipeline* persiapan data dan rekayasa fitur bebas *data leakage* untuk data kecelakaan STATS19 2025.
2. Mengoptimalkan dan membandingkan kandidat model lintas keluarga algoritma (partisional, *fuzzy/soft*, dan generatif) menggunakan 5-Fold CV dan metrik *unsupervised* (Silhouette, DBI, CHI).
3. Menetapkan model final yang memetakan 100% kecelakaan ke klaster operasional bermakna sekaligus mengisolasi insiden anomali berisiko *Fatal/Serious* tinggi.

## Pertanyaan Proyek
1. Bagaimana rancangan prapemrosesan dan seleksi fitur *unsupervised* terbaik tanpa kebocoran data?
2. Kombinasi algoritma dan *hyperparameter* manakah yang mencapai performa dan stabilitas CV tertinggi?
3. Seberapa kuat lapisan *outlier gating* meningkatkan konsentrasi deteksi insiden *Fatal/Serious*?
4. Fitur apa yang paling dominan, di segmen mana kesalahan terkonsentrasi, dan seberapa tangguh model final?
