# Pedoman Repositori (`project-expertise`)

Dokumen ini merupakan **satu-satunya sumber kebenaran tunggal (*single source of truth*)** untuk seluruh aturan kerja, protokol metodologi riset, standar penulisan ilmiah, dan konvensi operasional di seluruh repositori `project-expertise` — mencakup proyek utama maupun subproyek `pipeline-pertandan/`. Jangan membuat atau menduplikasi berkas aturan berlapis di subdirektori lain.

## 1. Struktur Repositori & Pusat Navigasi

| Lokasi | Peran & Sumber Kebenaran |
|---|---|
| `README.md` | **Gerbang pusat proyek**: ringkasan riset, status terkini (`V2-E-001`–`V2-E-053`, `PT-E-000`–`PT-E-036`, `AF-E-001`–`AF-E-016`), dan peta navigasi. |
| `AGENTS.md` | **Pusat aturan tunggal** (berkas ini). `CLAUDE.md` di root hanya berisi pengarah singkat ke berkas ini. |
| `docs/` | Seluruh dokumentasi terstruktur dalam `docs/README.md` (indeks katalog), `docs/laporan/`, `docs/arsitektur/`, `docs/analisis/`, `docs/panduan/`, dan `docs/assets/`. Mulai dari `docs/README.md` atau `docs/laporan/LAPORAN-AKHIR.md` sebelum mengubah arah eksperimen. |
| `metrics/` | **Atlas metrik terpadu** & papan peringkat teraudit (`metrics/recap.md`, `metrics/README.md`, dan 7 berkas spesialis `01`–`07`). |
| `experiments/` | Log eksperimen *append-only* (`EKSPERIMEN.md` seri `V2-E-###`, `AUDIT-FORENSIK-2026-09-06.md` seri `AF-E-###`) serta `STATUS.md`. |
| `pipeline-pertandan/` | Subproyek asosiasi multi-tampak & klasifikasi tingkat tandan fisik dengan log *append-only* (`EKSPERIMEN.md` seri `PT-E-###`), `STATUS.md`, `docs/`, `scripts/`, `results/`, dan `logs_ringkas/`. |
| `scripts/` & `configs/` | Skrip Python/shell pelatihan, evaluasi, audit, pencacahan, dan konfigurasi dataset YAML. |
| `results/`, `logs_ringkas/`, `splits_fase6/` | Artefak JSON, riwayat *epoch*, *dump* prediksi `.npz`, log ringkas, dan daftar partisi kecil yang terlacak di Git. Dataset besar, *cache*, dan sebagian bobot berada di luar repositori (bucket cadangan). |

---

## 2. Perintah Build, Test, dan Development

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-freeze.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m compileall scripts pipeline-pertandan/scripts
.venv/bin/python scripts/probe_depth_signal.py --probe semua
```

Dua perintah terakhir adalah pemeriksaan sintaks dan *probe* diagnostik *read-only*. Regenerasi dataset mengikuti urutan di `docs/panduan/REGENERASI.md`; pelatihan dan evaluasi mengikuti `docs/panduan/REPRODUKSI-FASE6.md`. Jalankan evaluasi atau pekerjaan singkat langsung di *foreground*; *runner* latar belakang hanya untuk pelatihan panjang. Periksa kapasitas GPU dengan `nvidia-smi` sebelum memulai pelatihan.

---

## 3. Protokol Eksperimen, Validitas, dan Audit

Aturan berikut berlaku seragam untuk seluruh repositori:

1. **Penomoran & Log *Append-Only*:**
   - Seri `V2-E-###` dicatat di `experiments/EKSPERIMEN.md`.
   - Seri `AF-E-###` (audit forensik) dicatat di `experiments/AUDIT-FORENSIK-2026-09-06.md`.
   - Seri `PT-E-###` (subproyek per tandan) dicatat di `pipeline-pertandan/EKSPERIMEN.md`.
   - Satu entri = satu hipotesis yang dapat difalsifikasi (*falsifiable*). **Jangan pernah mengubah atau menghapus entri eksperimen lama**; bila angka atau kesimpulan dikoreksi, tambahkan entri baru yang merujuk entri lama beserta alasannya. Hasil negatif dicatat dengan bobot yang sama dengan hasil positif.

2. **Isolasi Partisi & Anti-Kebocoran Data (*Data Leakage*):**
   - Pembagian partisi wajib dilakukan pada tingkat pohon (*tree-level split*), bukan tingkat citra atau citra terpotong (*crop*), agar seluruh sisi pohon yang sama tidak bocor antarpartisi.
   - Seluruh *fitting* dilakukan pada partisi *train*; pemilihan ambang batas atau profil dilakukan pada partisi *validation*; partisi *test* hanya dijalankan setelah konfigurasi dikunci.
   - Jalur inferensi tidak boleh menerima kotak, jumlah, kelas, atau identitas tandan dari nilai acuan kebenaran (*ground truth*). Dilarang menggunakan model batas atas teoretis (*oracle*) atau memilih anggota ensembel berdasarkan *ground truth* sebagai klaim produksi, dan dilarang membuang kasus sulit tanpa dokumentasi.

3. **Keterlacakan Metrik & Pemeriksaan Penyebut (*Check Denominator*):**
   - Setiap klaim numerik wajib menyebutkan korpus, partisi (*train/val/test*), jumlah sampel/penyebut, serta berkas sumber (`scripts/`, `results/*.json`, `logs_ringkas/`).
   - Jangan menyamakan metrik dengan satuan/penyebut berbeda: *AP50* lokalisasi *class-agnostic* bukan *mAP50* 4-kelas; metrik *crop/head* bukan metrik pipeline ujung ke ujung; *matched class accuracy* harus dilaporkan bersama jumlah pasangan cocok (*denominator*) dan F1 fisik/makro-F1; *recall* per citra bukan *recall* per tandan.
   - Setiap kali membandingkan dua angka — termasuk lintas korpus — periksa selalu keduanya dibagi dengan besaran apa (termasuk jumlah objek acuan yang seharusnya ada).

4. **Retensi Bobot, *Dump* Prediksi, dan Keamanan:**
   - **Jangan menghapus** berkas bobot maupun keluaran pelatihan (`*.pt`, `*.pth`, `runs*/`, `models/`), baik lokal maupun di bucket cadangan.
   - **Simpan *dump* prediksi uji (`.npz`) pada saat evaluasi berlangsung**, bukan belakangan, beserta konfigurasi resep, riwayat *epoch* (`results/riwayat_epoch/<nama_run>__<berkas>`), dan log ringkas (`logs_ringkas/`). Ini menjamin metrik dapat diaudit ulang tanpa GPU atau bobot besar.
   - Rahasia, kredensial, dan token dilarang keras masuk ke kode sumber, JSON, log, maupun Git.

### Ketentuan Khusus Subproyek `pipeline-pertandan/`

Seluruh ketentuan di atas tetap berlaku penuh di `pipeline-pertandan/`, ditambah empat ketentuan teknis berikut:

1. **Gerbang Kelayakan G0–G3 Mengikat:** Ambang gerbang ditetapkan di `pipeline-pertandan/docs/PROPOSAL.md` §7 sebelum hasil tersedia. Jangan menggeser ambang setelah melihat angka; bila ambang perlu dievaluasi ulang, tulis sebagai entri `PT-E-###` baru.
2. **Tiga Jebakan Partisi Kanonik SawitMVC-YOLO (953 Pohon):**
   - Medan `split` di dalam `json/*.json` berbeda dari partisi kanonik pada 465 dari 953 pohon (`610/177/166` vs `716/96/141`). **Selalu** ambil partisi dari `SawitMVC-YOLO/split_manifest.csv` kolom `new_split` — jangan pernah memakai medan `split` di dalam JSON.
   - `split_manifest.csv` memuat karakter BOM; buka selalu dengan `encoding="utf-8-sig"`.
   - `agn953_full` dan bobot `runs_fase6/*` terkontaminasi 122 dari 141 pohon uji (lihat `docs/laporan/LAPORAN-AKHIR.md` §9.2). **Jangan dipakai untuk mengevaluasi partisi uji 141 pohon.** Bobot acuan bersih adalah `models/yolo26l_e60_i1280_v2repro/best.pt` (sel 5, dilatih pada 716 pohon latih kanonik).
3. **Makna `_confirmedLinks` & Batas Bawah Penaut:** Graf `_confirmedLinks` merupakan hasil deduplikasi yang sudah ada. Skor F1 penaut geometri-saja `0,4282` adalah batas bawah, bukan *state of the art*; setiap klaim peningkatan penaut diukur terhadap garis dasar pembanding yang sah pada protokol yang sama.
4. **Lokasi Keluaran Subproyek:** Bobot pelatihan disimpan di `pipeline-pertandan/runs/` (diabaikan Git, dicadangkan terpisah ke bucket), sedangkan riwayat per *epoch* disalin ke `pipeline-pertandan/results/riwayat_epoch/<nama_run>__<berkas>` dan *dump* prediksi ke `pipeline-pertandan/results/`.

---

## 4. Gaya Kode, Penamaan, dan Standar Bahasa

Gunakan Python 4 spasi per indentasi, fungsi kecil dengan nama deskriptif, dan `snake_case` untuk modul, fungsi, serta variabel. Pertahankan istilah teknis dan komentar berbahasa Indonesia yang konsisten.

Seluruh dokumentasi narasi, judul, kesimpulan, temuan teknis simpul, dan label antarmuka (UI) wajib mematuhi **EYD Edisi V / PUEBI**, prinsip **anti-*calque***, notasi matematika desimal koma (`0,6012`), simbol minus tipografis asli `−`, dan format selang kepercayaan `[min; max]`.

### Standar Bahasa & Penulisan Ilmiah Baku

1. **Prinsip Anti-*Calque* (Pencegahan Terjemahan Harfiah / Mesin):**
   - Gunakan **"penurunan performa yang signifikan"** atau **"degradasi performa"** (bukan *"kerugian signifikan"* atau *"loss"*).
   - Gunakan **"selang kepercayaan 95% mencakup nilai nol (tidak signifikan secara statistik)"** (bukan *"CI95 memuat nol"*).
   - Gunakan **"tidak menunjukkan keunggulan performa"** atau **"mengalami penurunan"** (bukan *"tidak pernah menang"* atau *"kalah"*).
   - Gunakan **"disimpulkan sebagai peningkatan"** atau **"terbukti meningkatkan"** (bukan *"menyebut kenaikan"*).
   - Gunakan **"kemunculan objek (*appearance*)"** (bukan *"appearance"* mentah).

2. **Notasi Matematika, Statistika, dan Angka:**
   - **Tanda Desimal & Ribuan:** Gunakan tanda koma (`,`) untuk desimal (misal `0,6038`) dan tanda titik (`.`) untuk pemisah ribuan (misal `3.992 citra`, `2.612 objek`).
   - **Tanda Minus Matematis:** Gunakan simbol minus asli `−` (*Unicode U+2212*), bukan tanda hubung keyboard biasa `-`. Contoh: `−0,0476`.
   - **Selang Kepercayaan (*Confidence Interval*):** Tuliskan dengan format `[min; max]` menggunakan kurung siku dan titik koma, contoh: `[−0,0270; +0,0739]`.
   - **Simbol Variabel:** Cetak miring simbol matematis/variabel seperti *$p$-value*, *$n$ sampel*, *IoU*, *$\Delta$ mAP*, *$M_{shuf}$*.
   - **Rentang Satuan:** Gunakan *en dash* (`–`) untuk rentang: `B1–B4`, `10–11 Agu 2026`.

3. **Taksonomi Padanan Istilah Teknis Baku (EYD V / KBBI):**
   - `detector` → **detektor**
   - `monocular / monocular-depth` → **depth monokular / monokular**
   - `classifier` → **pengklasifikasi / model pengklasifikasi**
   - `counting` → **pencacahan (*counting*)**
   - `screening` → **penyaringan awal (*screening*)**
   - `early stopping / early stop` → **penghentian dini (*early stopping*)**
   - `data leakage` → **kebocoran data (*data leakage*) / kebocoran partisi data**
   - `ground truth (GT)` → **nilai acuan kebenaran (*ground truth*) / data acuan riil**
   - `oracle` → **model batas atas teoretis (*oracle*)**
   - `ablation study` → **studi ablasi / uji eliminasi komponen**
   - `baseline` → **garis dasar pembanding (*baseline*) / model acuan**
   - `bounding box` → **kotak pembatas (*bounding box*)**
   - `fine-tuning` → **penyesuaian terarah (*fine-tuning*) / adaptasi model**
   - `spatial pooling` → **agregasi spasial (*spatial pooling*)**
   - `temporal shift` → **pergeseran temporal (*temporal shift*)**
   - `booster detector` → **modul penguat (*booster*) detektor**
   - `crop` → **citra terpotong (*crop*) / pemotongan objek**
   - `noise` → **variasi acak (*noise*) / derau**

4. **Konvensi Terminologi Antarmuka (UI):**
   - *Akar data* → **Dataset acuan**
   - *Node / jejak* → **Simpul eksperimen**
   - *Status bukti* → **Status validitas bukti**
   - *Filter bukti* → **Penyaringan bukti**
   - *Alasan lineage* → **Rasional relasi silsilah**
   - *Kesimpulan singkat* → **Kesimpulan eksekutif**
   - *Cerita kerja* → **Narasi metodologi & pembuktian**
   - *Yang dikerjakan* → **Rancangan eksperimen**
   - *Bukti yang ditemukan* → **Temuan empiris terukur**
   - *Keputusan setelahnya* → **Keputusan metodologis**
   - *Batas pembacaan* → **Batasan validitas & audit**
   - *Angka utama* → **Metrik kuantitatif utama**
   - *Penjelasan teknis* → **Catatan sintesis teknis**
   - *Arti istilah* → **Glosarium istilah teknis**
   - *File pendukung* → **Artefak data pendukung**

5. **Struktur Narasi Empat Bagian (Lembar Bukti):**
   - **Rancangan Eksperimen:** Ringkasan desain eksperimen, konfigurasi input/model, dan komparasi yang dijalankan.
   - **Temuan Empiris Terukur:** Ringkasan kuantitatif terukur dengan signifikansi statistik (*confidence interval*, *p-value*, *bootstrap*).
   - **Keputusan Metodologis:** Implikasi terhadap kelanjutan arah riset.
   - **Batasan Validitas & Audit:** Peringatan audit, asumsi kontrol yang belum tuntas, atau batasan generalisasi.

---

## 5. Panduan Pengujian, Commit, dan Pull Request

- **Pengujian:** Repositori ini tidak memiliki *test suite* otomatis atau target cakupan kode. Minimal, jalankan `compileall` setelah perubahan Python serta *probe*/evaluasi yang relevan. Pastikan setiap angka dapat dilacak ke skrip, dataset, partisi, dan berkas hasilnya.
- **Commit:** Gunakan subjek singkat dan spesifik, lazimnya diawali ID eksperimen (misalnya `PT-E-031 ...`, `V2-E-053 ...`, atau `AF-E-016 ...`).
- **Pull Request:** Jelaskan tujuan, dataset/partisi, perintah reproduksi, hasil atau regresi, kaveat validitas, alasan hasil negatif, serta tautan ke dokumen dan artefak terkait. Jangan memasukkan dataset, *cache* besar, rahasia, atau bobot yang dicadangkan melalui jalur terpisah.
