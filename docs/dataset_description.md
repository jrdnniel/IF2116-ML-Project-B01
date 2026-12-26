# Dataset Description — UK DfT Road Safety Data (Collisions 2025 / STATS19)

* **Berkas:** `dft-road-casualty-statistics-collision-2025.csv`
* **Dimensi:** `101.525` baris × `44` kolom (`19,35 MB`); `101.523` baris valid setelah membuang 2 baris tanpa koordinat `latitude/longitude`.
* **SHA-256:** `e699c19bdb82e47e449b6f3381ac87631865f6a31cef118c9955ba80ca870e2b`
* **Portal Resmi:** <https://www.gov.uk/government/statistical-data-sets/road-safety-open-data>
* **Lisensi:** Open Government Licence v3.0 (<https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/>)

## Kode Sentinel yang Disanitasi
* `road_type`: `[-1, 9]`
* `light_conditions`: `[-1, 7]`
* `weather_conditions`: `[-1, 8, 9]`
* `road_surface_conditions`: `[-1, 9]`
* `urban_or_rural_area`: `[-1, 3]`
* `speed_limit`: `[-1, 99]`

## Partisi Tetap (Seed = 42)
* **Training Set (80%):** `81.218` baris (digunakan untuk seluruh EDA, seleksi fitur, dan 5-Fold CV tuning).
* **Hold-Out Test Set (20%):** `20.305` baris (terkunci untuk evaluasi final satu kali; baseline *Fatal/Serious* = `26,30%`).
