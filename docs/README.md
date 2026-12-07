# Indeks Terpusat Dokumentasi (`docs/`)

Direktori ini menyimpan seluruh laporan formal, rancangan arsitektur, analisis mendalam, panduan teknis, dan aset visual penelitian `project-expertise` secara terstruktur. Seluruh aturan kerja repositori dipusatkan di [`AGENTS.md`](../AGENTS.md), seluruh papan peringkat angka teraudit di [`metrics/recap.md`](../metrics/recap.md) dan [`metrics/README.md`](../metrics/README.md), serta log eksperimen *append-only* di [`experiments/`](../experiments/) dan [`pipeline-pertandan/`](../pipeline-pertandan/).

---

## Peta Cepat Berdasarkan Kebutuhan

| Kebutuhan Pembaca | Dokumen Acuan Utama |
|---|---|
| Pedoman kerja, protokol riset, & standar bahasa | [`AGENTS.md`](../AGENTS.md) |
| Papan peringkat & metrik teraudit lintas korpus | [`metrics/recap.md`](../metrics/recap.md) · [`metrics/README.md`](../metrics/README.md) |
| Laporan kinerja deteksi & kalibrasi pencacahan terbaru | [`laporan/LAPORAN-KINERJA-PENCACAHAN-2026-09-16.md`](laporan/LAPORAN-KINERJA-PENCACAHAN-2026-09-16.md) |
| Laporan kinerja model komprehensif / kesiapan Monev | [`laporan/LAPORAN-KINERJA-MODEL-2026-09-15.md`](laporan/LAPORAN-KINERJA-MODEL-2026-09-15.md) · [`laporan/LAPORAN-MONEV-2026-09-15.md`](laporan/LAPORAN-MONEV-2026-09-15.md) |
| Sintesis akhir riset RGB vs RGB+D (Fase 0–6) | [`laporan/LAPORAN-AKHIR.md`](laporan/LAPORAN-AKHIR.md) |
| Arsitektur kanonik pipeline & catatan serah terima (*handoff*) | [`arsitektur/PROPOSAL-Pipeline.md`](arsitektur/PROPOSAL-Pipeline.md) · [`arsitektur/HANDOFF.md`](arsitektur/HANDOFF.md) |
| Audit forensik, alur kronologis, & analisis pipeline | [`analisis/AUDIT-FORENSIK-2026-09-06.md`](analisis/AUDIT-FORENSIK-2026-09-06.md) · [`analisis/ANALISIS_PIPELINE_MENDALAM.md`](analisis/ANALISIS_PIPELINE_MENDALAM.md) · [`analisis/WORKFLOW_KRONOLOGIS.md`](analisis/WORKFLOW_KRONOLOGIS.md) |
| Spesifikasi dataset & prosedur reproduksi | [`panduan/DATASET.md`](panduan/DATASET.md) · [`panduan/REGENERASI.md`](panduan/REGENERASI.md) · [`panduan/REPRODUKSI-FASE6.md`](panduan/REPRODUKSI-FASE6.md) |

---

## 1. Laporan Formal & Kesiapan Monev (`docs/laporan/`)

| Dokumen | Tanggal / Cakupan | Format Tersedia | Deskripsi |
|---|---|---|---|
| [`LAPORAN-KINERJA-PENCACAHAN-2026-09-16.md`](laporan/LAPORAN-KINERJA-PENCACAHAN-2026-09-16.md) | 16–17 Sep 2026 (`V2-E-050`–`V2-E-050h`) | MD · [PDF](laporan/LAPORAN-KINERJA-PENCACAHAN-2026-09-16.pdf) · [HTML](assets/artefak/laporan.html) | Kinerja deteksi dan kalibrasi koefisien pencacahan per korpus latih (`953`, `763`, `1716`), uji silang detektor, dan matriks permutasi koefisien. |
| [`LAPORAN-KINERJA-MODEL-2026-09-15.md`](laporan/LAPORAN-KINERJA-MODEL-2026-09-15.md) | 15–16 Sep 2026 (s.d. 10 Sep 2026) | MD · [PDF](laporan/LAPORAN-KINERJA-MODEL-2026-09-15.pdf) · [DOCX](laporan/LAPORAN-KINERJA-MODEL-2026-09-15.docx) | Evaluasi menyeluruh kinerja deteksi, pencocokan antarsisi, klasifikasi, pencacahan, dan kontribusi sensor kedalaman (versi revisi formal 16 Sep). |
| [`LAPORAN-MONEV-2026-09-15.md`](laporan/LAPORAN-MONEV-2026-09-15.md) | 15 Sep 2026 (Monev 23 Sep 2026) | MD · [PDF](laporan/LAPORAN-MONEV-2026-09-15.pdf) · [DOCX](laporan/LAPORAN-MONEV-2026-09-15.docx) | Laporan kesiapan Monev terverifikasi angka (`verifikasi_angka.json`) dilengkapi bahan presentasi dan grafik pendukung. |
| [`LAPORAN-KESIAPAN-MONEV-2026-09-15.md`](laporan/LAPORAN-KESIAPAN-MONEV-2026-09-15.md) | 15 Sep 2026 (versi awal / *Cowork*) | MD · [PDF](laporan/LAPORAN-KESIAPAN-MONEV-2026-09-15.pdf) · [DOCX](laporan/LAPORAN-KESIAPAN-MONEV-2026-09-15.docx) | Varian penyusunan kesiapan Monev lengkap dengan daftar periksa kesiapan perangkat dan lampiran teknis (dipindahkan dari `docs/Cowork/`). |
| [`LAPORAN-AKHIR.md`](laporan/LAPORAN-AKHIR.md) | 12 Agu 2026 (`V2-E-001`–`V2-E-026`, pembaruan 27 Agu) | MD | Sintesis komprehensif Volume 2 Fase 0–6: pergeseran temporal 80 hari, daya statistik split 352, efektivitas *depth* pada lokalisasi, dan rekomendasi penerapan. |

---

## 2. Arsitektur Pipeline, Proposal, Rencana, & Serah Terima (`docs/arsitektur/`)

| Dokumen | Deskripsi |
|---|---|
| [`PROPOSAL-Pipeline.md`](arsitektur/PROPOSAL-Pipeline.md) | Arsitektur kanonik pipeline pencacahan empat sisi (peta revisi V1, V2, dan *follow-up* modalitas RGB+D4, spesifikasi pengambilan foto, serta spesifikasi *deployment*). |
| [`PIPELINE_DAMIMAS.md`](arsitektur/PIPELINE_DAMIMAS.md) | Spesifikasi teknis arsitektur empat kepala tugas, matriks performa varietas DAMIMAS, dan dekomposisi wilayah klasifikasi. |
| [`IDEA.md`](arsitektur/IDEA.md) | Konsep awal paradigma *multi-view* per tandan fisik beserta pembaruan eksperimental DAMIMAS per 18 Agustus 2026. |
| [`HANDOFF.md`](arsitektur/HANDOFF.md) | Ringkasan serah terima (*handoff*) dan catatan reflektif kronologis per 28 Agustus 2026 (progres, eksperimen ditolak, dan *validation wave*). |
| [`RENCANA.md`](arsitektur/RENCANA.md) | Rencana kerja penelitian Fase 0–6 beserta rancangan pipeline dua tahap dan batasan evaluasi. |
| [`REKAP.md`](arsitektur/REKAP.md) | Rekapitulasi metrik acuan historis, eksperimen gagal yang tidak boleh diulang, dan prinsip metodologis dari Volume 1 (`Research-Pipeline`). |

---

## 3. Analisis Mendalam, Diagnostik, Audit Forensik, & Ablasi (`docs/analisis/`)

| Dokumen | Deskripsi |
|---|---|
| [`WORKFLOW_KRONOLOGIS.md`](analisis/WORKFLOW_KRONOLOGIS.md) | Rekam jejak kronologis simpul eksperimen `V2-E-001`–`V2-E-044` dan `PT-E-000`–`PT-E-036` dengan tautan artefak pendukung. |
| [`ANALISIS_PIPELINE_MENDALAM.md`](analisis/ANALISIS_PIPELINE_MENDALAM.md) | Analisis kritis jalur V1, V2 (*GSP linker* & *MAP boost*), *follow-up* RGB+D4, ketidaksesuaian dokumentasi, dan keterbatasan validitas. |
| [`AUDIT-FORENSIK-2026-09-06.md`](analisis/AUDIT-FORENSIK-2026-09-06.md) | Sintesis audit forensik data dan pipeline 6 September 2026 (`AF-E-001`–`AF-E-016`): plafon aritmetis *mAP50*, perbedaan protokol anotasi, dan vonis target rekayasa. |
| [`research_2026-09-06/`](analisis/research_2026-09-06/report-source.md) | Paket tinjauan implementasi & validitas 6 September 2026: [`PLAN.md`](analisis/research_2026-09-06/PLAN.md), [`COVERAGE.md`](analisis/research_2026-09-06/COVERAGE.md), [`EVIDENCE.md`](analisis/research_2026-09-06/EVIDENCE.md), [`USULAN-PERBAIKAN.md`](analisis/research_2026-09-06/USULAN-PERBAIKAN.md), [`report-source.md`](analisis/research_2026-09-06/report-source.md), dan dokumen Word hasil render. |
| [`BUKTI-BATAS-KOREKSI-MAP50.md`](analisis/BUKTI-BATAS-KOREKSI-MAP50.md) | Analisis peluang dan batas atas koreksi *mAP50* dengan kandidat deteksi tetap. |
| [`ABLASI-ANGGARAN-PIKSEL.md`](analisis/ABLASI-ANGGARAN-PIKSEL.md) | Studi ablasi anggaran piksel (`V2-E-048`): pembuktian kejenuhan klasifikasi kematangan pada 96 piksel. |
| [`DIAGNOSIS-DEPTH.md`](analisis/DIAGNOSIS-DEPTH.md) | Diagnostik sifat fisik sinyal kedalaman sensor Orbbec (relief lokal ordinal vs skala metrik, rasio *SNR*, dan redundansi terhadap RGB pada klasifikasi). |
| [`EDA-COMBINED1716.md`](analisis/EDA-COMBINED1716.md) | Analisis data eksploratif (*EDA*) korpus gabungan `SawitMVC-Combined-1716-RGB` (7.044 citra, 1.364 pohon fisik unik, 24.412 kotak pembatas). |
| [`NEW763_BASELINE.md`](analisis/NEW763_BASELINE.md) | Spesifikasi garis dasar pembanding dan evaluasi multi-kampanye korpus `SawitMVC-Depth` v2.0.0 (763 pohon). |
| [`NEW763_RGBD4_DESIGN.md`](analisis/NEW763_RGBD4_DESIGN.md) | Rancangan eksperimen terkontrol *early fusion* RGB+D empat kanal pada korpus `new763`. |
| [`NEW763_RGBD4_RESULTS.md`](analisis/NEW763_RGBD4_RESULTS.md) | Hasil ablasi RGB vs RGB+D4 dan *fixed late fusion* pada partisi validasi `new763` beserta *bootstrap* berpasangan dan audit kanal. |

---

## 4. Panduan Teknis, Spesifikasi Dataset, & Reproduksi (`docs/panduan/`)

| Dokumen | Deskripsi |
|---|---|
| [`DATASET.md`](panduan/DATASET.md) | Spesifikasi teknis korpus `SawitMVC-YOLO` (953 pohon) dan `SawitMVC-Depth` (352 pohon), taksonomi B1–B4, dan karakteristik kalibrasi Orbbec. |
| [`REGENERASI.md`](panduan/REGENERASI.md) | Prosedur deterministik pembentukan ulang dataset turunan multi-kanal, citra terpotong (*crop*), dan partisi *symlink*. |
| [`REPRODUKSI-FASE6.md`](panduan/REPRODUKSI-FASE6.md) | Panduan eksekusi langkah demi langkah Fase 6 beserta katalog 9 jebakan operasional (*silent failures*). |
| [`SCHEMA-PERTREE.md`](panduan/SCHEMA-PERTREE.md) | Kontrak skema JSON per pohon untuk adaptor keluaran detektor ke modul pencacahan. |
| [`CATATAN-TEKNIS-FASE1.md`](panduan/CATATAN-TEKNIS-FASE1.md) | Catatan diagnostik infrastruktur Fase 1 (resolusi path `data_rgb.yaml` Ultralytics dan *benchmark* *cache* disk lokal). |

---

## 5. Aset Visual & Skrip Render (`docs/assets/`)

- [`assets/artefak/laporan.html`](assets/artefak/laporan.html): Versi HTML mandiri dari laporan kinerja pencacahan 16 September 2026.
- [`assets/laporan-pencacahan-2026-09-16/`](assets/laporan-pencacahan-2026-09-16/): 9 grafik metrik deteksi, kalibrasi, uji silang, dan permutasi koefisien.
- [`assets/monev-2026-09-15/`](assets/monev-2026-09-15/): 7 grafik laporan Monev, berkas verifikasi aritmetika (`verifikasi_angka.json`), serta skrip pembangkit gambar/PDF/DOCX.
- [`assets/eda_figures_combined1716/`](assets/eda_figures_combined1716/): 5 grafik distribusi kelas dan geometri kotak pembatas korpus `Combined-1716`.
