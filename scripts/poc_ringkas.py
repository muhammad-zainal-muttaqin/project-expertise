"""V2-E-053: ringkasan metrik PoC dan aturan keputusan arm A/B/C.

Metrik utama adalah F1 makro deteksi 4 kelas pada IoU 0,5 di partisi uji
Combined-1716. Ambang skor keyakinan dipilih per run pada partisi valid
(memaksimalkan F1 makro), lalu diterapkan apa adanya ke partisi uji.
mAP50 dan mAP50-95 dibaca dari JSON ``eval_new763_pycoco.py`` sebagai metrik
pendamping.

Selisih antar-arm dihitung dari rerata seed per arm. Selang kepercayaan 95%
memakai bootstrap berkelompok per pohon uji (``group_tree``), karena empat
sisi pandang satu pohon tidak saling bebas.

Aturan keputusan (ditetapkan sebelum hasil dilihat):
- terkonfirmasi: rerata delta F1 makro > 0 dan selang kepercayaan 95% tidak
  mencakup nol;
- indikatif: rerata delta F1 makro > 0, delta positif pada minimal 2 dari 3
  seed, dan rerata delta F1 positif pada minimal 3 dari 4 kelas;
- selain itu: tidak ada kenaikan.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

KELAS = ["B1", "B2", "B3", "B4"]
GRID_TAU = np.round(np.arange(0.05, 0.951, 0.01), 2)
PASANGAN = [("C", "B"), ("B", "A"), ("C", "A")]


def muat_gt(combined: Path, split: str) -> dict[str, np.ndarray]:
    gt = {}
    for label in sorted((combined / split / "labels").glob("*.txt")):
        with Image.open(combined / split / "images" / f"{label.stem}.jpg") as im:
            W, H = im.size
        baris = []
        for teks in label.read_text().splitlines():
            q = teks.split()
            if len(q) >= 5:
                c, cx, cy, w, h = int(q[0]), *(float(v) for v in q[1:5])
                baris.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H, c])
        gt[label.stem] = np.asarray(baris, dtype=float).reshape(-1, 5)
    return gt


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    irisan = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    la = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    lb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return irisan / np.maximum(la[:, None] + lb[None, :] - irisan, 1e-9)


def hitung_per_citra(gt: dict, npz: Path, citra: list[str]):
    """TP dan jumlah prediksi per citra, kelas, dan ambang; serta jumlah acuan."""
    det = np.load(npz)
    n = len(citra)
    tp = np.zeros((n, 4, len(GRID_TAU)))
    npred = np.zeros((n, 4, len(GRID_TAU)))
    ngt = np.zeros((n, 4))
    for i, kunci in enumerate(citra):
        g = gt[kunci]
        d = det[kunci] if kunci in det.files else np.zeros((0, 6))
        for c in range(4):
            gc = g[g[:, 4] == c]
            dc = d[d[:, 5].astype(int) == c]
            ngt[i, c] = len(gc)
            if len(dc) == 0:
                continue
            dc = dc[np.argsort(-dc[:, 4])]
            benar = np.zeros(len(dc), dtype=bool)
            if len(gc):
                m = iou(dc[:, :4], gc[:, :4])
                dipakai = np.zeros(len(gc), dtype=bool)
                for j in range(len(dc)):
                    kandidat = np.where(dipakai, 0.0, m[j])
                    k = int(np.argmax(kandidat))
                    if kandidat[k] >= 0.5:
                        dipakai[k] = True
                        benar[j] = True
            skor = dc[:, 4]
            for t, tau in enumerate(GRID_TAU):
                pilih = skor >= tau
                npred[i, c, t] = pilih.sum()
                tp[i, c, t] = benar[pilih].sum()
    return tp, npred, ngt


def f1_dari_hitungan(tp, npred, ngt):
    """F1 per kelas dari hitungan yang sudah dijumlahkan (…, 4)."""
    p = tp / np.maximum(npred, 1e-9)
    r = tp / np.maximum(ngt, 1e-9)
    return 2 * p * r / np.maximum(p + r, 1e-9), p, r


def evaluasi_run(nama: str, combined: Path, gt_val, gt_uji, pred_dir: Path, hasil_dir: Path, cache: dict):
    kunci_val, kunci_uji = sorted(gt_val), sorted(gt_uji)
    tp_v, np_v, ng_v = hitung_per_citra(gt_val, pred_dir / f"{nama}__val.npz", kunci_val)
    f1_v, _, _ = f1_dari_hitungan(tp_v.sum(0).T, np_v.sum(0).T, ng_v.sum(0))
    t_terbaik = int(np.argmax(f1_v.mean(1)))
    tau = float(GRID_TAU[t_terbaik])

    tp_u, np_u, ng_u = hitung_per_citra(gt_uji, pred_dir / f"{nama}__test.npz", kunci_uji)
    f1_u, p_u, r_u = f1_dari_hitungan(tp_u.sum(0).T, np_u.sum(0).T, ng_u.sum(0))
    cache[nama] = (tp_u[:, :, t_terbaik], np_u[:, :, t_terbaik], ng_u)
    coco = json.loads((hasil_dir / f"{nama}.json").read_text())["splits"]
    return {
        "tau_dari_valid": tau,
        "f1_makro_valid": float(f1_v[t_terbaik].mean()),
        "uji": {
            "f1_makro": float(f1_u[t_terbaik].mean()),
            "f1_per_kelas": {k: float(f1_u[t_terbaik, c]) for c, k in enumerate(KELAS)},
            "presisi_per_kelas": {k: float(p_u[t_terbaik, c]) for c, k in enumerate(KELAS)},
            "recall_per_kelas": {k: float(r_u[t_terbaik, c]) for c, k in enumerate(KELAS)},
            "f1_makro_tau_optimal_uji": float(f1_u.mean(1).max()),
            "mAP50": coco["test"]["mAP50"], "mAP50_95": coco["test"]["mAP50_95"],
            "AP50_per_kelas": coco["test"]["per_kelas_AP50"],
        },
        "valid_mAP50": coco["val"]["mAP50"],
    }


def f1_run_dari_indeks(cache_run, idx):
    tp, npred, ngt = cache_run
    f1, _, _ = f1_dari_hitungan(tp[idx].sum(0), npred[idx].sum(0), ngt[idx].sum(0))
    return f1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--combined", type=Path, default=Path("/root/data/SawitMVC-Combined-1716-RGB"))
    ap.add_argument("--hasil-dir", type=Path, default=Path("/workspace/poc/hasil"))
    ap.add_argument("--pred-dir", type=Path, default=Path("/workspace/poc/hasil/prediksi"))
    ap.add_argument("--run", nargs="+", required=True, help="format ARM:nama_run")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keluaran", type=Path, required=True)
    args = ap.parse_args()

    gt_val = muat_gt(args.combined, "valid")
    gt_uji = muat_gt(args.combined, "test")
    manifest = json.loads((args.combined / "combined_manifest.json").read_text())
    pohon_citra = {Path(r["output_image"]).stem: r["group_tree"] for r in manifest["records"]}
    kunci_uji = sorted(gt_uji)
    pohon = sorted({pohon_citra[k] for k in kunci_uji})
    indeks_pohon = defaultdict(list)
    for i, k in enumerate(kunci_uji):
        indeks_pohon[pohon_citra[k]].append(i)

    arm_run = defaultdict(list)
    for entri in args.run:
        arm, nama = entri.split(":", 1)
        arm_run[arm].append(nama)

    cache, per_run = {}, {}
    for arm, daftar in arm_run.items():
        for nama in daftar:
            per_run[nama] = {"arm": arm, **evaluasi_run(nama, args.combined, gt_val, gt_uji,
                                                        args.pred_dir, args.hasil_dir, cache)}
            u = per_run[nama]["uji"]
            print(f"{arm} {nama}: tau={per_run[nama]['tau_dari_valid']:.2f} F1makro={u['f1_makro']:.4f} "
                  f"mAP50={u['mAP50']:.4f} " + " ".join(f"{k}={v:.4f}" for k, v in u["f1_per_kelas"].items()),
                  flush=True)

    def statistik(nilai):
        nilai = np.asarray(nilai, dtype=float)
        return {"rerata": float(nilai.mean()), "sd": float(nilai.std(ddof=1)) if len(nilai) > 1 else 0.0,
                "per_seed": [float(v) for v in nilai]}

    per_arm = {}
    for arm, daftar in arm_run.items():
        u = [per_run[n]["uji"] for n in daftar]
        per_arm[arm] = {
            "run": daftar,
            "f1_makro": statistik([x["f1_makro"] for x in u]),
            "f1_per_kelas": {k: statistik([x["f1_per_kelas"][k] for x in u]) for k in KELAS},
            "mAP50": statistik([x["mAP50"] for x in u]),
            "mAP50_95": statistik([x["mAP50_95"] for x in u]),
        }

    rng = np.random.default_rng(args.seed)
    semua_idx = np.arange(len(kunci_uji))
    sampel = []
    for _ in range(args.bootstrap):
        pilih = rng.choice(len(pohon), size=len(pohon), replace=True)
        sampel.append(np.concatenate([indeks_pohon[pohon[j]] for j in pilih]))

    def f1_arm(arm, idx):
        return np.mean([f1_run_dari_indeks(cache[n], idx) for n in arm_run[arm]], axis=0)

    perbandingan = {}
    for a, b in PASANGAN:
        if a not in arm_run or b not in arm_run:
            continue
        titik = f1_arm(a, semua_idx) - f1_arm(b, semua_idx)
        boot = np.array([f1_arm(a, idx) - f1_arm(b, idx) for idx in sampel])
        boot_makro = boot.mean(1)
        seed_delta = [per_run[x]["uji"]["f1_makro"] - per_run[y]["uji"]["f1_makro"]
                      for x, y in zip(arm_run[a], arm_run[b])]
        kelas_positif = int((titik > 0).sum())
        ci = [float(np.percentile(boot_makro, 2.5)), float(np.percentile(boot_makro, 97.5))]
        if titik.mean() > 0 and ci[0] > 0:
            putusan = "terkonfirmasi"
        elif titik.mean() > 0 and sum(d > 0 for d in seed_delta) >= 2 and kelas_positif >= 3:
            putusan = "indikatif"
        else:
            putusan = "tidak ada kenaikan"
        perbandingan[f"{a}-{b}"] = {
            "delta_f1_makro": float(titik.mean()),
            "ci95_f1_makro": ci,
            "p_delta_positif": float((boot_makro > 0).mean()),
            "delta_f1_per_kelas": {k: float(titik[c]) for c, k in enumerate(KELAS)},
            "ci95_f1_per_kelas": {k: [float(np.percentile(boot[:, c], 2.5)), float(np.percentile(boot[:, c], 97.5))]
                                  for c, k in enumerate(KELAS)},
            "delta_f1_makro_per_seed": seed_delta,
            "delta_mAP50": per_arm[a]["mAP50"]["rerata"] - per_arm[b]["mAP50"]["rerata"],
            "putusan": putusan,
        }
        print(a, "-", b, json.dumps(perbandingan[f"{a}-{b}"]), flush=True)

    keluaran = {
        "eksperimen": "V2-E-053",
        "metrik_utama": "F1 makro 4 kelas, IoU 0,5, ambang dari valid, partisi uji Combined-1716",
        "n_citra_uji": len(kunci_uji), "n_pohon_uji": len(pohon),
        "n_kotak_uji": int(sum(len(v) for v in gt_uji.values())),
        "bootstrap": {"ulangan": args.bootstrap, "unit": "group_tree", "seed": args.seed},
        "per_run": per_run, "per_arm": per_arm, "perbandingan": perbandingan,
    }
    args.keluaran.parent.mkdir(parents=True, exist_ok=True)
    args.keluaran.write_text(json.dumps(keluaran, indent=2) + "\n")
    print("->", args.keluaran)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
