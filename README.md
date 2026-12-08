# Segmentasi Genangan Banjir Parepare

Eksperimen segmentasi genangan banjir dari video amatir di Parepare. Lima model dibandingkan: satu baseline
tradisional dan empat model deep learning dengan inisialisasi yang berbeda.

| ID | Model | Inisialisasi |
|---|---|---|
| ML1 | Random Forest + superpixel SLIC (23 fitur warna, tekstur, posisi) | – |
| M1 | U-Net ResNet-18 | acak (dari nol) |
| M2 | U-Net ResNet-18 | ImageNet |
| M3 | U-Net ResNet-18 | BYOL, dilatih sendiri di frame train tiap fold |
| M4 | DINOv2 ViT-S/14 beku + decoder kecil | DINOv2 (backbone tidak dilatih) |

## Data dan protokol

- **Parepare:** 21 video, 3.684 frame berlabel. Setelah dedup pHash, tiap frame diubah ukurannya
  (sisi panjang 320) lalu di-letterbox ke 320×320. Piksel padding tidak ikut dihitung di loss maupun metrik.
- **Kaggle 290** (Flood Area Segmentation): hanya dipakai sebagai tes eksternal, tidak pernah untuk training atau tuning.
- **Validasi silang 3-fold per video**, distratifikasi siang/malam (7 video siang, 14 malam).
  Tiap video menjadi test tepat satu kali. Tiap fold: 12 video train, 2 video val (1 siang + 1 malam), sisanya test.
- **Dua jumlah label:** 10% (ceil 10% frame per video, minimal 1) dan 100%. Semua run memakai seed 42.
- **Tuning:** Optuna TPE, 15 trial per model di fold 0 (4.000 langkah per trial), lalu hyperparameter dikunci
  di `configs/hparams_final.json` sebelum run final.
- **Run final:** maksimum 8.000 langkah, batch 8, AdamW, warmup 200 langkah lalu cosine, AMP.
  Validasi tiap 200 langkah, early stopping setelah 8 validasi tanpa perbaikan.
- **Metrik:** TP/FP/FN dijumlahkan per video, metrik dirata-rata antar video, lalu dilaporkan mean ± std dari 3 fold.
  ECE memakai 15 bin dan 1 juta piksel sampel.

## Hasil utama

### E1. Pengaruh pretraining (IoU test Parepare)

| Model | Label 10% | Label 100% | ECE 10% / 100% |
|---|---|---|---|
| M1 scratch | 0,628 ± 0,080 | 0,620 ± 0,050 | 0,109 / 0,118 |
| M2 ImageNet | 0,752 ± 0,056 | 0,751 ± 0,031 | 0,086 / 0,091 |
| M3 BYOL | 0,641 ± 0,073 | 0,669 ± 0,051 | 0,139 / 0,105 |
| M4 DINOv2 beku | **0,820 ± 0,044** | **0,806 ± 0,036** | **0,050 / 0,052** |

Menang per video (dari 21 video test, label 10%): M2 mengalahkan M1 di 17 video, M4 mengalahkan M2 di 18 video,
dan M2 mengalahkan M3 di 19 video.

### E0. Baseline Random Forest

| | Label 10% | Label 100% |
|---|---|---|
| IoU | 0,553 ± 0,134 | 0,561 ± 0,126 |
| IoU siang / malam | 0,690 / 0,494 | 0,690 / 0,509 |
| ECE | 0,060 | 0,064 |

### E3. Siang vs malam (IoU, label 10%)

| Model | Siang | Malam | Turun |
|---|---|---|---|
| ML1 RF | 0,690 | 0,494 | 0,196 |
| M1 scratch | 0,713 | 0,588 | 0,125 |
| M2 ImageNet | 0,791 | 0,733 | 0,058 |
| M3 BYOL | 0,722 | 0,606 | 0,116 |
| M4 DINOv2 | 0,856 | 0,797 | 0,060 |

Std IoU siang besar (0,11–0,21) karena tiap fold hanya berisi 2–3 video siang. Bandingkan siang dan malam dengan hati-hati.

### E4. Tes eksternal Kaggle 290 (checkpoint 100% label)

| Model | IoU Kaggle | IoU Parepare | Turun (poin) |
|---|---|---|---|
| ML1 RF | 0,426 ± 0,046 | 0,561 | 13,6 |
| M1 scratch | 0,313 ± 0,142 | 0,620 | 30,7 |
| M2 ImageNet | 0,462 ± 0,036 | 0,751 | 29,0 |
| M3 BYOL | 0,344 ± 0,074 | 0,669 | 32,6 |
| M4 DINOv2 | **0,580 ± 0,013** | 0,806 | 22,6 |

### Ukuran dan kecepatan

| Model | Parameter total | Parameter dilatih | Inferensi per gambar |
|---|---|---|---|
| U-Net R18 (M1–M3) | 14,3 jt | 14,3 jt | 6,6–8,3 ms (GPU) |
| M4 DINOv2 | 22,9 jt | 0,89 jt | 14,9 ms (GPU) |
| ML1 RF | – | – | 1.476 ms (CPU, termasuk SLIC) |

Semua angka GPU diukur di RTX 5050 Laptop dengan batch 1 dan AMP.

## Hipotesis

| | Hipotesis | Status |
|---|---|---|
| H1 | Di label 10% model pretrained unggul jelas dari M1, dan selisihnya mengecil di 100% | Sebagian. M2 dan M4 unggul jelas, M3 tidak. Selisihnya tidak mengecil di 100%. |
| H2 | M3 lebih baik dari M1, tapi belum tentu menyamai M2 | Sebagian. M3 > M1 hanya tipis (dalam rentang std), dan jelas kalah dari M2. |
| H3 | RF mendekati deep learning di siang hari, tertinggal jauh di malam | Sebagian. Siang mendekati M1/M3, tapi tidak mendekati M2/M4. Malam tertinggal jauh. |
| H4 | Semua model turun di video malam dan di Kaggle 290 | Didukung. |
| H5 | Model pretrained mencapai val IoU terbaik lebih cepat dari M1 | Tidak dapat diuji dengan andal. Rata-rata best_step M1 justru paling awal (670–930), tapi best_step dipilih oleh early stopping yang tidak stabil. |

Temuan terkuat di luar hipotesis: **M4 (DINOv2 beku)** paling akurat, paling terkalibrasi, dan paling tahan di
data eksternal, padahal yang dilatih hanya decoder-nya (0,89 jt parameter).

## Analisis tambahan S1: tanpa early stopping

**Status:** analisis tambahan, diputuskan setelah melihat kurva validasi E1 (bukan angka test).
Spesifikasi dan aturan interpretasinya dikunci sebelum run pertama, di sel pertama notebook 12.

**Alasan:** semua run E1 berhenti di langkah 1.800–4.000 saat LR masih 52–90% dari puncak, dan kurva val IoU
setelah best_step naik-turun, tidak turun terus. S1 mengulang 24 run E1 dengan semua pengaturan yang sama,
tapi tanpa early stopping (tepat 8.000 langkah), lalu mengevaluasi checkpoint terakhir.

**Aturan interpretasi:** d_f = selisih IoU per fold. Hasil disebut "lebih baik" kalau ketiga d_f > 0
dan rata-rata d > std(d) (ddof=1). Aturan "lebih buruk" berlaku simetris. Selain itu "tidak konklusif".

| Model | IoU S1 10% | IoU S1 100% | 100% vs 10% (S1) | S1 vs E1 (10% / 100%) |
|---|---|---|---|---|
| M1 scratch | 0,626 ± 0,053 | 0,650 ± 0,025 | tidak konklusif | tidak konklusif / lebih baik |
| M2 ImageNet | 0,764 ± 0,062 | 0,771 ± 0,058 | lebih baik | lebih baik / tidak konklusif |
| M3 BYOL | 0,628 ± 0,037 | 0,651 ± 0,033 | lebih baik | tidak konklusif / tidak konklusif |
| M4 DINOv2 | 0,823 ± 0,044 | 0,829 ± 0,038 | tidak konklusif | tidak konklusif / lebih baik |

- Urutan model **bertahan** di kedua jumlah label: M4 > M2 > M3 > M1.
- Dengan latihan penuh, label 100% sedikit lebih baik dari 10% di M2 dan M3, tapi efeknya kecil (sekitar +0,01 sampai +0,02).
  Di E1 tidak terlihat karena early stopping. Untuk M2, selisih di fold 0 sangat tipis.
- Kaggle 290: semua perbandingan S1 vs E1 tidak konklusif.
- ECE naik di sebagian besar model (misalnya M1 10% dari 0,109 jadi 0,182). Model yang dilatih lebih lama cenderung terlalu yakin.
- **Hasil utama tetap E1.** S1 hanya tabel pendamping.

## Penyimpangan dari PRD

- **DATA-01:** jumlah pasangan berlabel 3.685, sekitar 5,5% di atas angka acuan PRD (status "tidak lolos", tercatat).
- **DATA-02:** 284 mask dengan resolusi berbeda dari gambarnya (video 2022111806 dan 2023020107) di-resize
  nearest-neighbor setelah dicek visual bahwa batasnya sejajar. Satu gambar rusak (2023020107_020) dibuang.
- Waktu pretraining BYOL sekitar 26 menit per fold (total 81 menit). View kedua memakai solarize bawaan lightly.
- n_segments RF dicari dengan langkah 100. Run id RF memakai format `rf-slic_none_...`.
- Bin ECE dibagi rata di rentang [0, 1]. Di `results.csv` ada kolom tambahan `ece_day`, `ece_night`, dan `excluded_videos`.
- `tuning_log.csv` berisi 2 trial FAIL yang tidak dihitung dalam 15 trial: satu trial M4 yang terpotong saat
  proses dihentikan, dan satu trial ML1 yang gagal karena kehabisan resource Windows.
- Durasi trial ML1 nomor 9 (dan kemungkinan nomor 12) membengkak karena laptop sempat sleep.
  Val IoU-nya tidak terpengaruh, hanya kolom durasinya.
- Hyperparameter final M3 identik dengan M2. Ini bukan bug: kedua study memakai sampler TPE seed 42 dengan
  ruang pencarian yang sama, jadi trial awalnya mencoba kombinasi yang sama.

## Yang belum diisi

1. `KAGGLE_LICENSE` di notebook 01.
2. Persetujuan penyimpangan DATA-02 (resize mask).
3. `CONTOH` di notebook 11: pilih frame contoh gagal dari `results/contoh_gagal/kandidat.csv`, lalu jalankan ulang sel itu.

## Struktur dan cara menjalankan

```
notebooks/   00–12, satu notebook per tahap/eksperimen (output tersimpan)
src/         kode bersama: data, model, training, metrik, RF, BYOL, tuning, S1
configs/     config tiap run + hparams_final.json
results/     results.csv, results_s1.csv, tabel_*.csv, gambar, app/app_spec.json
logs/        kurva training, log tuning (optuna.db, tuning_log.csv), log runner
checkpoints/ encoder BYOL, checkpoint E1 (best), RF (.joblib), checkpoints/s1/ (last)
```

| Notebook | Isi |
|---|---|
| 00–02 | cek environment, verifikasi data (DATA-01..06), preprocessing, split 3-fold |
| 03 | pretraining BYOL per fold |
| 04 | tuning Optuna kelima model, lalu kunci hyperparameter |
| 05 | E1: 24 run final M1–M4 |
| 06 | E0: Random Forest |
| 07–10 | E2 (DINOv2 vs ImageNet), E3 (siang/malam), E4 (Kaggle 290), A1 (konvergensi) |
| 11 | serah terima: spesifikasi aplikasi, kandidat contoh gagal, cek Definition of Done |
| 12 | S1: analisis tambahan tanpa early stopping |

Environment: conda `mopad_gpu` (lihat `requirements.txt` dan folder `env/`). Notebook dijalankan berurutan
lewat runner yang menyimpan output tiap sel:

```
python run_notebooks.py               # semua notebook
python run_notebooks.py 05 06         # notebook tertentu
python run_notebooks.py 04:6:1,3 05   # notebook 04 mulai sel kode ke-6; sel 1 dan 3 dijalankan dulu tanpa disimpan
```

Run yang hasilnya sudah ada di `results.csv` otomatis dilewati, dan training yang terputus dilanjutkan dari checkpoint terakhir.
