"""V2-E-053: suntikkan backbone hasil pretraining ke checkpoint COCO RF-DETR-L.

Checkpoint keluaran identik dengan ``rf-detr-large-2026.pth`` kecuali bobot
``backbone.0.encoder.*``, sehingga arm B/C memakai jalur inisialisasi yang sama
dengan arm A (``pretrain_weights``). Blok yang dibekukan saat pretraining harus
identik bit demi bit dengan checkpoint dasar; ini sekaligus memverifikasi
bahwa pretraining benar-benar dimulai dari bobot RF-DETR-L.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

AWALAN = "backbone.0.encoder."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dasar", type=Path, default=Path("/root/.roboflow/models/rf-detr-large-2026.pth"))
    ap.add_argument("--backbone", type=Path, required=True)
    ap.add_argument("--keluaran", type=Path, required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.dasar, map_location="cpu", weights_only=False)
    model = ckpt["model"]
    baru = torch.load(args.backbone, map_location="cpu")

    berubah, identik, dipertahankan = [], [], []
    for kunci, nilai in baru.items():
        target = AWALAN + kunci
        if target not in model:
            raise KeyError(f"kunci tidak ada di checkpoint dasar: {target}")
        if kunci.endswith("position_embeddings") and model[target].shape != nilai.shape:
            # Checkpoint dasar menyimpan grid 44x44; model 1280 px menginterpolasinya
            # menjadi 80x80 saat dimuat. Embedding posisi dibekukan saat pretraining,
            # sehingga nilai dasar dipertahankan dan jalur pemuatannya sama dengan arm A.
            dipertahankan.append(kunci)
            continue
        if model[target].shape != nilai.shape:
            raise ValueError(f"bentuk berbeda {target}: {model[target].shape} vs {nilai.shape}")
        if torch.equal(model[target], nilai.to(model[target].dtype)):
            identik.append(kunci)
        else:
            berubah.append(kunci)
            model[target] = nilai.to(model[target].dtype).clone()
    n_backbone_dasar = sum(1 for k in model if k.startswith(AWALAN))
    if n_backbone_dasar != len(baru):
        raise ValueError(f"jumlah kunci backbone berbeda: {n_backbone_dasar} vs {len(baru)}")

    blok_berubah = sorted({int(k.split(".layer.")[1].split(".")[0]) for k in berubah if ".layer." in k})
    args.keluaran.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.keluaran)
    ringkas = {
        "dasar": str(args.dasar), "backbone": str(args.backbone), "keluaran": str(args.keluaran),
        "kunci_backbone": len(baru), "kunci_berubah": len(berubah), "kunci_identik": len(identik),
        "kunci_dipertahankan_dari_dasar": dipertahankan,
        "blok_berubah": blok_berubah,
        "non_blok_berubah": [k for k in berubah if ".layer." not in k],
    }
    args.keluaran.with_suffix(".json").write_text(json.dumps(ringkas, indent=2) + "\n")
    print(json.dumps(ringkas, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
