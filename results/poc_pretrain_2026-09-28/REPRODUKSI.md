# Reproduksi V2-E-053

Rancangan, aturan keputusan, dan hasil ada di
[`experiments/EKSPERIMEN.md`](../../experiments/EKSPERIMEN.md#v2-e-053-poc-pretraining-lanjutan-backbone-rf-detr-l-foto-statis-menaikkan-f1-makro-13-video-45-pohon-tidak-menambah).
Perangkat asli: RunPod RTX A6000 48 GB, kuota CPU ±7,6 core, network volume di `/workspace`.

## Dari checkpoint bucket (tanpa pelatihan)

Bobot ada di `hf://buckets/ULM-DS-Lab/project-expertise-backup/`:

| Berkas | Lokasi bucket |
|---|---|
| A seed 42 | `project-expertise/runs_combined1716/combined1716_rfdetr_l_rgb_s42_i1280/checkpoint_best_ema.pth` |
| Delapan run lain | `poc_V2-E-053/runs/poc_{A,B,C}_s{42,101,202}/checkpoint_best_ema.pth` |
| Bobot hasil injeksi B/C | `poc_V2-E-053/weights/pretrain_{B,C}.pth` |
| Backbone guru/murid B/C | `poc_V2-E-053/pretrain/{B,C}/backbone_{guru,murid}.pth` |
| Checkpoint dasar COCO | `poc_V2-E-053/weights/rf-detr-large-2026.pth` |

```bash
bash scripts/poc_setup_pod.sh
python scripts/eval_new763_pycoco.py --kind rfdetr --weights <checkpoint_best_ema.pth> \
    --dataset /root/data/SawitMVC-Combined-1716-RGB --run-name poc_<ARM>_s<SEED> \
    --out-json /workspace/poc/hasil/poc_<ARM>_s<SEED>.json --pred-dir /workspace/poc/hasil/prediksi
python scripts/poc_ringkas.py --run A:poc_A_s42 A:poc_A_s101 A:poc_A_s202 B:poc_B_s42 B:poc_B_s101 \
    B:poc_B_s202 C:poc_C_s42 C:poc_C_s101 C:poc_C_s202 --keluaran /workspace/poc/hasil/ringkasan_3seed.json
```

## Dari awal

```bash
bash scripts/poc_setup_pod.sh
python scripts/poc_pool_pretraining.py --pekerja 16
OMP_NUM_THREADS=2 python scripts/poc_pretrain_dino.py --pool /workspace/poc/pools/pool_B.txt \
    --keluaran /workspace/poc/pretrain/B --pekerja 3
OMP_NUM_THREADS=2 python scripts/poc_pretrain_dino.py --pool /workspace/poc/pools/pool_C.txt \
    --keluaran /workspace/poc/pretrain/C --pekerja 3
python scripts/poc_suntik_backbone.py --backbone /workspace/poc/pretrain/B/backbone_guru.pth \
    --keluaran /workspace/poc/weights/pretrain_B.pth
python scripts/poc_suntik_backbone.py --backbone /workspace/poc/pretrain/C/backbone_guru.pth \
    --keluaran /workspace/poc/weights/pretrain_C.pth
# Per arm dan seed (arm A tanpa --weights):
OMP_NUM_THREADS=4 python scripts/poc_finetune_rfdetr.py --arm B --seed 101 --workers 5 \
    --weights /workspace/poc/weights/pretrain_B.pth
```

Lanjutkan evaluasi dan ringkasan seperti bagian sebelumnya. Pretraining B dan C tidak
muat bersamaan di GPU 48 GB; jalankan berurutan.

## Titik henti fine-tuning

| Seed | Titik henti | Run |
|---|---|---|
| 42 | penghentian dini bawaan (patience 15) | A epoch 24, B epoch 20, C epoch 22 |
| 101 | dihentikan setelah epoch 12 (13 epoch validasi) | A, B, C |
| 202 | dihentikan setelah epoch 11 (12 epoch validasi) | A, B, C |

`poc_antrean.sh` adalah antrean yang dipakai untuk seed 42; penghentian seed 101/202
dilakukan dengan menghentikan proses setelah jumlah baris validasi `metrics.csv`
tercapai. C seed 42 dilanjutkan dari `last.ckpt` epoch 10 dengan argumen `--resume`.
