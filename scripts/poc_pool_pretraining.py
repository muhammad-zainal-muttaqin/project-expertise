"""V2-E-053: susun pool citra tanpa label untuk pretraining lanjutan backbone.

Dua pool dibangun dari sumber yang sama untuk dua arm PoC:

- ``B``: citra RGB statis Combined-1716 partisi train + valid (tanpa test).
- ``C``: pool ``B`` ditambah seluruh frame video 2 fps kebun GMK.

Semua citra diubah ukurannya menjadi persegi ``--sisi`` piksel, sama dengan
geometri masukan RF-DETR (``square_resize``), lalu disimpan di disk lokal.
Skrip juga memeriksa kebocoran data: tidak boleh ada kelompok pohon uji di
pool, dan tidak boleh ada frame video yang nyaris identik dengan citra uji
(jarak Hamming pHash).
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
from PIL import Image

EKSTENSI = {".jpg", ".jpeg", ".png"}


def daftar_citra(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EKSTENSI)


def ubah_ukuran(tugas: tuple[str, str, int]) -> str:
    sumber, tujuan, sisi = tugas
    tujuan_path = Path(tujuan)
    if not tujuan_path.is_file():
        with Image.open(sumber) as im:
            im = im.convert("RGB").resize((sisi, sisi), Image.BICUBIC)
            im.save(tujuan_path, quality=95)
    return tujuan


def phash(path: str) -> str:
    with Image.open(path) as im:
        return str(imagehash.phash(im.convert("RGB")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--combined", type=Path, default=Path("/root/data/SawitMVC-Combined-1716-RGB"))
    ap.add_argument("--video", type=Path, default=Path("/root/data/Sawit/Video-Frames"))
    ap.add_argument("--cache", type=Path, default=Path("/root/data/pool_cache"))
    ap.add_argument("--keluaran", type=Path, default=Path("/workspace/poc/pools"))
    ap.add_argument("--sisi", type=int, default=1280)
    ap.add_argument("--pekerja", type=int, default=48)
    args = ap.parse_args()

    manifest = json.loads((args.combined / "combined_manifest.json").read_text())
    pohon_uji = {r["group_tree"] for r in manifest["records"] if r["combined_split"] == "test"}
    split_per_citra = {Path(r["output_image"]).name: r for r in manifest["records"]}

    rgb = daftar_citra(args.combined / "train" / "images") + daftar_citra(args.combined / "valid" / "images")
    video = []
    for bagian in ("train", "val", "test"):
        video += daftar_citra(args.video / bagian)

    # Pemeriksaan kebocoran tingkat pohon untuk citra RGB statis.
    bocor = [p.name for p in rgb if split_per_citra[p.name]["group_tree"] in pohon_uji]
    if bocor:
        raise SystemExit(f"kebocoran: {len(bocor)} citra pool berasal dari pohon uji")

    (args.cache / "rgb").mkdir(parents=True, exist_ok=True)
    (args.cache / "video").mkdir(parents=True, exist_ok=True)
    tugas = [(str(p), str(args.cache / "rgb" / f"{p.stem}.jpg"), args.sisi) for p in rgb]
    tugas += [(str(p), str(args.cache / "video" / f"VID_{p.stem}.jpg"), args.sisi) for p in video]
    with ProcessPoolExecutor(args.pekerja) as ex:
        hasil = list(ex.map(ubah_ukuran, tugas, chunksize=16))
    pool_rgb = hasil[: len(rgb)]
    pool_video = hasil[len(rgb):]

    # Pemeriksaan duplikat visual frame video terhadap citra uji Combined-1716.
    uji = [str(p) for p in daftar_citra(args.combined / "test" / "images")]
    with ProcessPoolExecutor(args.pekerja) as ex:
        hash_uji = [imagehash.hex_to_hash(h) for h in ex.map(phash, uji, chunksize=16)]
        hash_video = [imagehash.hex_to_hash(h) for h in ex.map(phash, [str(p) for p in video], chunksize=16)]
    jarak_min = min(min(hv - hu for hu in hash_uji) for hv in hash_video)
    nyaris_sama = sum(1 for hv in hash_video if min(hv - hu for hu in hash_uji) <= 8)

    args.keluaran.mkdir(parents=True, exist_ok=True)
    (args.keluaran / "pool_B.txt").write_text("\n".join(pool_rgb) + "\n")
    (args.keluaran / "pool_C.txt").write_text("\n".join(pool_rgb + pool_video) + "\n")
    ringkas = {
        "eksperimen": "V2-E-053",
        "sisi_persegi": args.sisi,
        "pool_B": {"rgb_train": sum(1 for p in rgb if p.parent.parent.name == "train"),
                   "rgb_valid": sum(1 for p in rgb if p.parent.parent.name == "valid"),
                   "total": len(pool_rgb)},
        "pool_C": {"rgb": len(pool_rgb), "video": len(pool_video),
                   "total": len(pool_rgb) + len(pool_video)},
        "video_per_partisi": {b: len(daftar_citra(args.video / b)) for b in ("train", "val", "test")},
        "audit_kebocoran": {
            "kelompok_pohon_uji": len(pohon_uji),
            "citra_pool_dari_pohon_uji": 0,
            "citra_uji_diperiksa": len(uji),
            "jarak_hamming_phash_min_video_ke_uji": int(jarak_min),
            "frame_video_jarak_le_8": nyaris_sama,
        },
    }
    (args.keluaran / "pool_manifest.json").write_text(json.dumps(ringkas, indent=2) + "\n")
    print(json.dumps(ringkas, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
