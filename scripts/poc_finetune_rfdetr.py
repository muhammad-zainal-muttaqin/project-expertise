"""V2-E-053: fine-tuning RF-DETR-L untuk satu arm dan satu seed PoC.

Resep identik dengan ``train_baseline_new763.py --arch rfdetr_l`` yang
menghasilkan baseline Combined-1716 (V2-E-035): resolusi 1280, batch 4 x
akumulasi 4, lr 1e-4, cosine, 60 epoch dengan penghentian dini patience 15.
Satu-satunya perbedaan adalah ``checkpoint_interval`` untuk arsip per epoch,
yang hanya mengatur penyimpanan berkas dan tidak memengaruhi pelatihan.
Arm A memakai checkpoint COCO bawaan; arm B dan C memakai checkpoint COCO yang
backbone-nya sudah diganti oleh ``poc_suntik_backbone.py``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("A", "B", "C"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--data", type=Path, default=Path("/root/data/SawitMVC-Combined-1716-RGB"))
    ap.add_argument("--project", type=Path, default=Path("/workspace/poc/runs"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", default="",
                    help="last.ckpt Lightning; status optimizer, EMA, dan penghentian dini ikut dipulihkan")
    args = ap.parse_args()

    from rfdetr import RFDETRLarge

    nama = f"poc_{args.arm}_s{args.seed}"
    out = args.project / nama
    out.mkdir(parents=True, exist_ok=True)
    model_kwargs = {"resolution": 1280}
    if args.weights:
        model_kwargs["pretrain_weights"] = args.weights
    model = RFDETRLarge(**model_kwargs)
    tambahan = {"resume": args.resume} if args.resume else {}
    model.train(
        **tambahan,
        dataset_dir=str(args.data), output_dir=str(out),
        epochs=60, batch_size=4, grad_accum_steps=4, lr=1e-4,
        lr_scheduler="cosine", lr_min_factor=0.01, warmup_epochs=1.0,
        seed=args.seed, early_stopping=True,
        early_stopping_patience=15, early_stopping_min_delta=0.001,
        multi_scale=False, expanded_scales=False,
        checkpoint_interval=100, run_test=False, tensorboard=False,
        num_workers=args.workers, progress_bar="tqdm", device="cuda",
        notes={"eksperimen": "V2-E-053", "arm": args.arm, "seed": args.seed,
               "dataset": "SawitMVC-Combined-1716-RGB", "recipe": "top3_rgb_baseline"},
    )
    meta = {k: str(v) for k, v in vars(args).items()}
    (out / "poc_args.json").write_text(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
