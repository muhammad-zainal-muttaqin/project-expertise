# Project Expertise: Deteksi & Pencacahan Tandan Kelapa Sawit RGB+D

Volume 2 dari rangkaian riset deteksi tandan buah segar (TBS) kelapa sawit.
Volume 1 ([Research-Pipeline](https://github.com/muhammad-zainal-muttaqin/Research-Pipeline)) memuat tinjauan pustaka komprehensif atas 182 makalah ilmiah dan eksperimen diagnostik awal E-001 s.d. F-007. Repositori ini menjalankan eksperimen empiris terarah dengan metodologi yang lebih terukur.

---

## Pusat Informasi (Sumber Kebenaran Tunggal)

Agar tidak terjadi aturan berlapis atau rujukan yang tersebar, seluruh informasi inti dipusatkan pada gerbang berikut:

| Kebutuhan | Sumber Kebenaran Tunggal | Cakupan |
|---|---|---|
| **Pedoman & aturan kerja** | [`AGENTS.md`](AGENTS.md) | Seluruh protokol riset, validitas, anti-kebocoran, standar bahasa EYD V, dan ketentuan `pipeline-pertandan/`. (`CLAUDE.md` hanya pengarah singkat ke `AGENTS.md`.) |
| **Angka & papan peringkat teraudit** | [`metrics/recap.md`](metrics/recap.md) · [`metrics/README.md`](metrics/README.md) | *Leaderboard* lintas korpus, definisi penyebut, selang kepercayaan 95%, dan 7 berkas spesialis (`01`–`07`). |
| **Katalog seluruh dokumentasi** | [`docs/README.md`](docs/README.md) | Indeks terpusat untuk `docs/laporan/`, `docs/arsitektur/`, `docs/analisis/`, `docs/panduan/`, dan `docs/assets/`. |
| **Log eksperimen *append-only*** | [`experiments/EKSPERIMEN.md`](experiments/EKSPERIMEN.md) · [`experiments/AUDIT-FORENSIK-2026-09-06.md`](experiments/AUDIT-FORENSIK-2026-09-06.md) · [`pipeline-pertandan/EKSPERIMEN.md`](pipeline-pertandan/EKSPERIMEN.md) | Catatan hipotesis dan hasil lengkap `V2-E-001`–`V2-E-053`, `AF-E-001`–`AF-E-016`, dan `PT-E-000`–`PT-E-036`. |

---

## Tujuan Penelitian

Membandingkan tiga arsitektur detektor modern, **YOLO26l, RT-DETR-L, dan RF-DETR-L**, pada dataset **RGB** dan **RGB+Depth (4-kanal)**, lalu mengukur pengaruhnya terhadap **lokalisasi**, **klasifikasi tingkat kematangan (B1–B4)**, dan **pencacahan (*counting*) per pohon**.

Sejak **Fase 6**, ruang lingkup diperluas secara sistematis: tidak lagi terbatas pada komparasi arsitektur detektor satu-tahap konvensional, melainkan mengadopsi **pipeline dua-tahap modular** (lokalisasi *class-agnostic* terpisah dari klasifikasi kematangan ordinal) serta **pipeline empat sisi per tandan fisik** guna mengatasi hambatan struktural yang teridentifikasi pada analisis diagnostik (lihat [`docs/analisis/DIAGNOSIS-DEPTH.md`](docs/analisis/DIAGNOSIS-DEPTH.md) dan [`docs/arsitektur/PROPOSAL-Pipeline.md`](docs/arsitektur/PROPOSAL-Pipeline.md)).

---

## Status Terkini

Seluruh rangkaian eksperimen utama tercatat hingga **`V2-E-001`–`V2-E-053`**, **`PT-E-000`–`PT-E-036`**, dan **`AF-E-001`–`AF-E-016`** (terakhir: PoC *pretraining* lanjutan *backbone* RF-DETR-L pada 28 September 2026).

> [!IMPORTANT]
> **Rujukan Utama Laporan & Evaluasi**
> - **[`metrics/recap.md`](metrics/recap.md)**: Papan peringkat teraudit untuk seluruh korpus beserta selang kepercayaan 95% dan kaveat validitas.
> - **[`docs/laporan/LAPORAN-KINERJA-PENCACAHAN-2026-09-16.md`](docs/laporan/LAPORAN-KINERJA-PENCACAHAN-2026-09-16.md)**: Laporan kinerja deteksi dan kalibrasi pencacahan per korpus latih (`V2-E-050`–`V2-E-050h`).
> - **[`docs/laporan/LAPORAN-KINERJA-MODEL-2026-09-15.md`](docs/laporan/LAPORAN-KINERJA-MODEL-2026-09-15.md)**: Laporan evaluasi menyeluruh kinerja model dan kesiapan Monev.
> - **[`docs/analisis/AUDIT-FORENSIK-2026-09-06.md`](docs/analisis/AUDIT-FORENSIK-2026-09-06.md)**: Audit forensik plafon aritmetis `mAP50`, perbedaan protokol anotasi, dan vonis target rekayasa (`AF-E-001`–`AF-E-016`).
> - **[`docs/laporan/LAPORAN-AKHIR.md`](docs/laporan/LAPORAN-AKHIR.md)** & **[`docs/analisis/WORKFLOW_KRONOLOGIS.md`](docs/analisis/WORKFLOW_KRONOLOGIS.md)**: Sintesis Fase 0–6 serta rekonstruksi kronologis simpul eksperimen.

### Ringkasan Temuan Utama

1. **Pergeseran Temporal & Perbedaan Protokol Anotasi (`V2-E-022`, `AF-E-001`, `AF-E-007`)**:
   Dataset SawitMVC-YOLO (953 pohon, direkam Mei 2026) dan SawitMVC-Depth (352 pohon, direkam Juli 2026) terpisah oleh jeda waktu **$\sim 80\text{ hari}$** ($\approx 5\text{–}11$ rotasi panen). Proporsi kelas B3 menyusut dari $55,3\%$ menjadi $14,0\%$ pada pohon yang sama; audit forensik 6 September 2026 menambahkan bukti bahwa kedua korpus juga berbeda protokol konvensi kotak pembatas dan kelengkapan anotasi, sehingga perbandingan 4-kelas lintas dataset **tidak valid untuk mengukur efek sensor**.
2. **Keterbatasan Daya Statistik Split 352 (`V2-E-023`)**:
   Split uji 352 (410 kotak acuan) menghasilkan lebar selang kepercayaan $mAP50$ sebesar **$\pm 0,058$** ($0,1167$). Selisih performa antarvarian model berada di dalam rentang ketidakpastian tersebut.
3. **Efektivitas Sinyal Kedalaman (`V2-E-024`, `new763 RGB+D4`)**:
   Modalitas kedalaman terbukti meningkatkan lokalisasi objek pada split 352 ($AP50 = \mathbf{0,7636}$ pada model 4-kanal vs $\mathbf{0,7358}$ pada kontrol RGB, $\Delta = +0,0278$, $P(\Delta > 0) = 92,1\%$), namun bersifat **redundan terhadap fitur visual RGB untuk klasifikasi kematangan**. Pada `new763` (28 Agu 2026), *early fusion* empat kanal belum konsisten lintas arsitektur, tetapi fusi prediksi RGB + RGB+D4 pada partisi validasi menaikkan YOLO26l menjadi `mAP50 0,5677` dan RT-DETR-L menjadi `0,6064` dengan *paired CI* positif (berstatus *validation-selected/exploratory*; lihat [`docs/analisis/NEW763_RGBD4_RESULTS.md`](docs/analisis/NEW763_RGBD4_RESULTS.md)).
4. **Rekor Lokalisasi Agnostik & Plafon Aritmetis (`V2-E-039`, `AF-E-005`)**:
   Ensembel WBF 3-detektor pada korpus `Combined-1716` mencatat lokalisasi agnostik $AP50 = \mathbf{0,8104}$ (`pycocotools`, `0,8106` evaluator kustom) pada 1.052 citra uji kanonik. Audit forensik `AF-E-005` menunjukkan plafon aritmetis $mAP50$ 4-kelas (bahkan dengan lokalisasi sempurna) adalah **`0,6569`** akibat batas pemisahan visual label B1–B4, sedangkan skema 2-kelas (siap panen / belum) mencapai `0,7754` dengan plafon `0,8766`.
5. **Pipeline Empat Sisi Terkunci Uji (`V2-E-045` & Gelombang 28 Agu 2026)**:
   Profil terkunci uji (*test-locked*) terbaru mencapai *F1* fisik **`0,8387`** (953, Hungarian *Anchor A*) dan **`0,8534`** (763-depth, GSP MILP), akurasi kelas tertaut **`74,42%`** / **`81,62%`**, makro-*F1* ujung ke ujung **`0,6034`** / **`0,6519`**, serta MAE cacah total **`1,363`** / **`0,773`** (rincian CI95 dan kaveat paparan data uji di [`metrics/recap.md`](metrics/recap.md) §5–6 dan [`docs/analisis/ANALISIS_PIPELINE_MENDALAM.md`](docs/analisis/ANALISIS_PIPELINE_MENDALAM.md)).
6. **Kalibrasi Pencacahan & PoC *Pretraining* Backbone (`V2-E-050`–`V2-E-053`)**:
   Kalibrasi pengali per kelas ($k_c$) menurunkan $MAE$ makro pencacahan sebesar $28,0\text{–}88,6\%$ pada 27 kombinasi dalam domain (`RF-DETR-L`: $MAE$ `1,0408` pada 953, `0,6091` pada 763, `0,8473` pada 1716; [`LAPORAN-KINERJA-PENCACAHAN-2026-09-16.md`](docs/laporan/LAPORAN-KINERJA-PENCACAHAN-2026-09-16.md)). Pada `V2-E-053`, *pretraining* lanjutan DINO atas foto statis `Combined-1716` menaikkan F1 makro 4-kelas RF-DETR-L secara signifikan sebesar **`+0,0079`** (`+1,3%`, CI95 `[+0,0014; +0,0146]`), sedangkan tambahan *frame* video 45 pohon belum memberi kenaikan tambahan (`Δ = −0,0008`, CI95 `[−0,0069; +0,0052]`).

### Matriks Hasil Utama (Split Uji: $mAP50$ `pycocotools` / $\text{Class }\pm 1\text{ Acc}$ Ridge+$F_{all}$)

| Dataset Acuan | YOLO26l | RT-DETR-L | RF-DETR-L |
|---|---|---|---|
| RGB 953 Pohon | 0,5435 / 72,16% | 0,5781 / 76,24% | **0,6012** / 76,24% |
| RGB 352 Pohon | 0,3606 / 89,55% | 0,4343 / **90,91%** | **0,4544** / 88,18% |
| RGB+D 352 Pohon (*early fusion* invers) | 0,3919 / 87,73% | 0,3877 / 88,64% | 0,4186 / 88,18% |
| RGB+D 352 Pohon (Sobel `edge`, Fase 5) | **0,4316** / 87,27% | — | — |
| **Pipeline Dua-Tahap (Fase 6)** | **0,4500** / 85,91% | — | — |
| **new763 Pohon (Fase Ekspansi)** | 0,5163 | 0,5580 | **0,6129** |
| **Combined-1716 (Fase Ekspansi)** | 0,5389 | 0,5746 | **0,5960** |

### Verifikasi Remote dan Iterasi Pipeline Empat Sisi (`V2-E-042`–`V2-E-044`)

Verifikasi lokal pada 27 Agustus 2026 memakai enam bobot terpilih dari bucket Hugging Face, bukan seluruh bucket. Ringkasan lengkap, batas klaim, dan provenans tersedia pada [laporan verifikasi remote](results/remote_eval_2026-08-27/README.md) dan [manifest artefak](results/remote_eval_2026-08-27/MANIFEST.md).

| Bank / Test | RF-DETR-L tunggal mAP50 | WBF class-aware mAP50 | WBF agnostik AP50 | Pipeline raw-cluster MAE* |
|---|---:|---:|---:|---:|
| `combined1716` / SawitMVC-Depth | **0,6711** | 0,6691 | **0,8764** | 0,818* |
| `combined1716` / SawitMVC-YOLO 953 | **0,5890** | 0,5856 | **0,8372** | 1,644* |
| `new763` / SawitMVC-Depth | **0,6125** | 0,6062 | **0,8451** | 3,28 |
| `new763` / SawitMVC-YOLO 953 | 0,1776 | 0,2018 | 0,4974 | 6,56 |

\* MAE pada tabel ini untuk `combined1716` memakai profil *greedy* `V2-E-043` (*test-tuned*, bukan klaim generalisasi) dan merupakan *raw linked-cluster count*; garis dasar pembanding (*baseline*) remote sebelumnya adalah 4,52 dan 14,99. Nilai `new763` adalah garis dasar pembanding lama. `0,8372`/`83,72%` dan `0,8764` adalah *AP50* lokalisasi *class-agnostic*, bukan akurasi klasifikasi B1–B4 atau akurasi pencacahan. Profil *greedy* mencapai F1 fisik `0,8590` (Depth) dan `0,8296` (953), dengan akurasi pencacahan ±1 masing-masing `83,64%` dan `54,07%`. Untuk angka *test-locked* lanjutan (`V2-E-045` & 28 Agu), lihat [`metrics/recap.md`](metrics/recap.md) §5 dan [`results/remote_eval_2026-08-27/OPTIMIZED_PIPELINE.md`](results/remote_eval_2026-08-27/OPTIMIZED_PIPELINE.md).

Rincian per fase tersedia di [`experiments/STATUS.md`](experiments/STATUS.md).

---

## Struktur Direktori

```text
project-expertise/
├── README.md                  ← Gerbang pusat navigasi proyek (berkas ini)
├── AGENTS.md                  ← Pusat aturan tunggal (protokol riset & standar EYD V)
├── CLAUDE.md                  ← Pengarah singkat ke AGENTS.md
├── requirements-freeze.txt    ← Daftar 181 paket Python ter-pin
├── configs/                   ← Konfigurasi dataset YAML (Ultralytics)
├── docs/                      ← Seluruh dokumentasi (indeks di docs/README.md)
│   ├── README.md              ← Katalog terpusat dokumentasi
│   ├── laporan/               ← Laporan akhir, Monev, kinerja model, & kinerja pencacahan
│   ├── arsitektur/            ← Proposal pipeline, DAMIMAS, ide, rencana, rekap, & handoff
│   ├── analisis/              ← Analisis mendalam, audit forensik, ablasi, EDA, & kronologi
│   ├── panduan/               ← Spesifikasi dataset, skema per-pohon, regenerasi, & reproduksi
│   └── assets/                ← Grafik, laporan HTML artefak, & skrip render
├── metrics/                   ← Atlas metrik teraudit (recap.md, README.md, 01–07)
├── experiments/               ← Log append-only (V2-E-###, AF-E-###) & STATUS.md
├── pipeline-pertandan/        ← Subproyek asosiasi multi-tampak & klasifikasi per tandan (PT-E-###)
├── scripts/                   ← Skrip pelatihan, evaluasi, audit, kalibrasi, & PoC
├── results/                   ← Artefak JSON, CSV, dump prediksi .npz, & laporan remote
├── logs_ringkas/              ← Log pelatihan & audit ringkas yang terlacak di Git
├── models/                    ← Bobot lokal terpilih (yolo26l_e60_i1280_v2repro)
└── splits_fase6/              ← Daftar partisi bebas kebocoran Fase 6
```

---

## Modul & Skrip Penelitian

### 1. Deteksi Satu-Tahap (Fase 1–5 & Ekspansi Korpus)
- `build_4ch_dataset.py`: Pembentukan dataset TIFF 4-kanal BGRD.
- `create_depth_edge_dataset.py`: Pembangkitan varian representasi depth (`edge`, `clipped`, `valid_mask`).
- `train_yolo_4ch_screening.py`: Pelatihan detektor YOLO26l generik (3- atau 4-kanal).
- `train_yolo_4ch_dropout.py`: Augmentasi *modality dropout* pada kanal kedalaman.
- `train_yolo_midfusion.py`: Implementasi cabang *mid-fusion* ber-gerbang skalar.
- `train_rfdetr_4ch.py`: Adaptasi dan pelatihan arsitektur RF-DETR-L 4-kanal.
- `eval_pycoco_*.py`, `run_counting_*.py`, `bootstrap_ci.py`: Modul evaluasi deteksi, pencacahan, dan estimasi selang kepercayaan *bootstrap*.

### 2. Pipeline Dua-Tahap & Empat Sisi (Fase 6 & Remote Wave)
- `probe_depth_signal.py`: Rangkaian 5 diagnostik *read-only* pengujian sifat sinyal kedalaman.
- `make_pretrain_split.py`: Pemisahan partisi pohon 953 yang bebas kebocoran terhadap himpunan validasi/uji 352.
- `make_agnostic_dataset.py`: Pembangkitan dataset deteksi lokalisasi murni 1-kelas ("tandan").
- `build_crop_dataset.py`: Ekstraksi citra terpotong (*crop*) tandan dengan mask kotak pembatas dan kanal relief kedalaman.
- `train_crop_classifier.py`: Pelatihan model pengklasifikasi kematangan ConvNeXt dengan *loss* ordinal/hybrid.
- `probe_fitur_depth.py`: Pengujian kontribusi statistik kedalaman teragregasi (*pooled depth*).
- `eval_detector_agnostic.py`: Evaluasi $AP50$ lokalisasi murni dan perakitan ensembel WBF.
- `eval_remote_pipeline_postprocess.py`: WBF, *prior* rotasi, *linker* empat sisi, dan metrik *raw linked-cluster*.
- `sweep_remote_pipeline.py`: *Sweep* cepat proposal/*linker* dengan probabilitas kelas penuh.
- `evaluate_remote_pipeline_optimized.py`: Evaluator profil *greedy* yang diberi label *test-tuned*.
- `train_crop_classifier.py`, `apply_remote_crop_classifier.py`: Eksperimen pengklasifikasi citra terpotong (*crop classifier*) 5 *epoch* dan aplikasinya pada proposal remote.
- `blend_vote_dumps.py`: Pembentukan *blend* probabilitas detektor dan pengklasifikasi untuk studi ablasi (*ablation study*).
- `sweep_inferensi.py`: Penelusuran kombinasi resolusi citra dan ambang NMS IoU pada split validasi.
- `eval_twostage.py`: Rekomposisi inferensi dua-tahap menuju metrik $mAP50$ deteksi kematangan.
- `run_counting_twostage.py`: Pipeline pencacahan *Ridge +* $F_{all}$ di atas estimasi dua-tahap.

### 3. Audit Validitas, Kalibrasi Pencacahan, & PoC *Pretraining*
- `probe_pergeseran_temporal.py`: Analisis perbandingan label citra ber-ID identik antartanggal akuisisi.
- `bootstrap_map.py` & `bootstrap_map_from_npz.py`: Estimasi selang kepercayaan $mAP50$ dan $AP50$ lokalisasi berpasangan tingkat citra.
- `eval_agnostic_from_npz.py` & `eval_confusion_from_npz.py`: Evaluasi lokalisasi *class-agnostic* dan matriks konfusi langsung dari *dump* prediksi.
- `buat_test_953_bersih.py`: Pembangunan partisi uji 953 pohon bersih (19 pohon bebas kontaminasi prapelatihan).
- `scripts/audit_forensik/`: 33 skrip audit forensik data, plafon `mAP50`, dan pipeline panen (`AF-E-001`–`AF-E-016`).
- `kalibrasi_pencacahan_perkorpus.py`, `permutasi_koefisien_pencacahan.py`, `susun_laporan_pencacahan.py`, `susun_artefak_html.py`: Kalibrasi koefisien pencacahan dan pembangkit laporan otomatis (`V2-E-050`–`V2-E-050h`).
- `poc_pool_pretraining.py`, `poc_pretrain_dino.py`, `poc_suntik_backbone.py`, `poc_finetune_rfdetr.py`, `poc_ringkas.py`: Rangkaian PoC *pretraining* lanjutan *backbone* RF-DETR-L (`V2-E-053`).

---

## Data Turunan & Lingkungan Eksekusi

Seluruh data turunan berukuran besar dapat diregenerasi secara deterministik mengikuti panduan di [`docs/panduan/REGENERASI.md`](docs/panduan/REGENERASI.md):
- `depth_png_352/`: Citra kedalaman tereproyeksi piksel-ke-piksel ke bidang koordinat kamera RGB (`uint8` kanonik).
- `SawitMVC-Depth-4ch-edge/`: Dataset TIFF 4-kanal ber-*encoding* gradien Sobel (`edge`).
- `agnostic953/` & `agnostic352/`: Dataset anotasi 1-kelas untuk lokalisasi murni.
- `agnostic352_4ch/`: Varian 4-kanal untuk pengujian lokalisasi berbasis modalitas *depth*.
- `splits_fase6/`: Berkas pembagian partisi bebas kebocoran yang terlacak langsung di repositori Git.
- `requirements-freeze.txt`: Daftar 181 paket Python ter-pin untuk menjamin reprodusibilitas komputasi.

---

## Repositori Terkait

- [Research-Pipeline](https://github.com/muhammad-zainal-muttaqin/Research-Pipeline): Volume 1 — tinjauan pustaka dan pengujian diagnostik awal.
- [Baseline-SawitMVC](https://github.com/ULM-SawitMVC/Baseline-SawitMVC): Pipa pencacahan acuan YOLO26m + *Ridge Regression*.
