# Panduan Data — Proyek B01

1. Unduh berkas resmi `dft-road-casualty-statistics-collision-2025.csv` dari portal [UK DfT Road Safety Open Data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data).
2. Letakkan berkas CSV tersebut ke dalam folder `data/raw/`.
3. Verifikasi integritas berkas menggunakan checksum SHA-256 pada `data/raw/dataset_checksum.sha256`:
   `e699c19bdb82e47e449b6f3381ac87631865f6a31cef118c9955ba80ca870e2b`
4. Folder `data/processed/` menyimpan metadata partisi tetap (`81.218` Train / `20.305` Hold-Out Test, `seed = 42`).
