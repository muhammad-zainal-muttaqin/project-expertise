"""V2-E-053: pretraining lanjutan swaawasan (DINO) untuk backbone RF-DETR-L.

Backbone DINOv2-S/16 berjendela diambil dari checkpoint COCO RF-DETR-L
(``rf-detr-large-2026.pth``), bukan dari DINOv2 mentah, sehingga bobot hasil
pelatihan deteksi tetap menjadi titik awal. Objektif memakai distilasi
guru-murid DINO pada fitur rerata token patch lapisan terakhir.

Keputusan desain untuk data kecil:
- hanya ``--blok-latih`` blok terakhir dan layernorm akhir yang dilatih;
- kepala DINO dilatih sendiri selama ``--langkah-kepala`` langkah pertama;
- augmentasi warna ringan tanpa grayscale, solarisasi, atau pergeseran hue,
  karena kelas kematangan B1–B4 terutama dibedakan oleh warna;
- anggaran dinyatakan dalam langkah, sehingga arm B dan C setara komputasi.

Probe k-NN kematangan pada citra terpotong kotak acuan hanya dipakai sebagai
diagnostik kerusakan fitur, bukan untuk memilih checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

KELAS = ["B1", "B2", "B3", "B4"]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
class AugmentasiMultiCrop:
    """Bagian CPU: potong acak, balik horizontal, dan konversi ke uint8.

    Jitter warna dan blur dijalankan di GPU (``warna_blur_gpu``) karena kuota
    CPU kontainer hanya sekitar 7,6 core dan dipakai bersama fine-tuning.
    """

    def __init__(self, sisi_global: int, sisi_lokal: int, n_lokal: int):
        bic = T.InterpolationMode.BICUBIC
        self.global_ = T.Compose([T.RandomResizedCrop(sisi_global, (0.25, 1.0), interpolation=bic),
                                  T.RandomHorizontalFlip(), T.PILToTensor()])
        self.lokal = T.Compose([T.RandomResizedCrop(sisi_lokal, (0.05, 0.25), interpolation=bic),
                                T.RandomHorizontalFlip(), T.PILToTensor()])
        self.n_lokal = n_lokal

    def __call__(self, im):
        return [self.global_(im), self.global_(im)] + [self.lokal(im) for _ in range(self.n_lokal)]


def _abu(x):
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)


def warna_blur_gpu(x_uint8, mean, std, p_warna=0.5, p_blur=0.5):
    """Jitter kecerahan 0,2, kontras 0,2, saturasi 0,1 (tanpa hue) dan blur Gaussian 9x9."""
    x = x_uint8.float().div(255)
    n, _, h, w = x.shape
    dev = x.device
    aktif = (torch.rand(n, device=dev) < p_warna).float().view(n, 1, 1, 1)
    kecerahan = 1 + torch.empty(n, 1, 1, 1, device=dev).uniform_(-0.2, 0.2)
    kontras = 1 + torch.empty(n, 1, 1, 1, device=dev).uniform_(-0.2, 0.2)
    saturasi = 1 + torch.empty(n, 1, 1, 1, device=dev).uniform_(-0.1, 0.1)
    y = x * kecerahan
    rerata = _abu(y).mean(dim=(2, 3), keepdim=True)
    y = (y - rerata) * kontras + rerata
    abu = _abu(y)
    y = ((y - abu) * saturasi + abu).clamp(0, 1)
    x = aktif * y + (1 - aktif) * x

    pakai = torch.rand(n, device=dev) < p_blur
    if pakai.any():
        sigma = torch.empty(int(pakai.sum()), device=dev).uniform_(0.1, 2.0)
        r = torch.arange(-4, 5, device=dev).float()
        k = torch.exp(-(r[None] ** 2) / (2 * sigma[:, None] ** 2))
        k = (k / k.sum(1, keepdim=True)).repeat_interleave(3, 0)
        m = k.shape[0]
        z = x[pakai].reshape(1, m, h, w)
        z = F.conv2d(F.pad(z, (4, 4, 0, 0), mode="reflect"), k.view(m, 1, 1, 9), groups=m)
        z = F.conv2d(F.pad(z, (0, 0, 4, 4), mode="reflect"), k.view(m, 1, 9, 1), groups=m)
        x = x.clone()
        x[pakai] = z.view(-1, 3, h, w)
    return (x - mean) / std


class PoolCitra(Dataset):
    def __init__(self, daftar: list[str], aug: AugmentasiMultiCrop):
        self.daftar, self.aug = daftar, aug

    def __len__(self):
        return len(self.daftar)

    def __getitem__(self, i):
        with Image.open(self.daftar[i]) as im:
            return self.aug(im.convert("RGB"))


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class FiturPool(nn.Module):
    """Rerata token patch keluaran lapisan terakhir backbone RF-DETR."""

    def __init__(self, dinov2: nn.Module):
        super().__init__()
        self.dinov2 = dinov2

    def forward(self, x):
        return self.dinov2(x)[-1].mean(dim=(2, 3))


class KepalaDino(nn.Module):
    def __init__(self, dim_masuk=384, dim_keluar=4096, tersembunyi=2048, bottleneck=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim_masuk, tersembunyi), nn.GELU(),
                                 nn.Linear(tersembunyi, tersembunyi), nn.GELU(),
                                 nn.Linear(tersembunyi, bottleneck))
        self.terakhir = nn.utils.parametrizations.weight_norm(nn.Linear(bottleneck, dim_keluar, bias=False))
        self.terakhir.parametrizations.weight.original0.data.fill_(1.0)
        self.terakhir.parametrizations.weight.original0.requires_grad = False

    def forward(self, x):
        return self.terakhir(F.normalize(self.mlp(x), dim=-1))


class LossDino(nn.Module):
    def __init__(self, dim_keluar: int, n_crop: int, t_murid=0.1, t_guru=0.04, m_pusat=0.9):
        super().__init__()
        self.n_crop, self.t_murid, self.t_guru, self.m_pusat = n_crop, t_murid, t_guru, m_pusat
        self.register_buffer("pusat", torch.zeros(1, dim_keluar))

    def forward(self, keluaran_murid, keluaran_guru):
        murid = (keluaran_murid / self.t_murid).chunk(self.n_crop)
        prob_guru = F.softmax((keluaran_guru - self.pusat) / self.t_guru, dim=-1).detach()
        guru = prob_guru.chunk(2)
        total, n = 0.0, 0
        for iq, q in enumerate(guru):
            for v in range(self.n_crop):
                if v == iq:
                    continue
                total = total + torch.sum(-q * F.log_softmax(murid[v], dim=-1), dim=-1).mean()
                n += 1
        with torch.no_grad():
            self.pusat.mul_(self.m_pusat).add_(keluaran_guru.mean(0, keepdim=True), alpha=1 - self.m_pusat)
            entropi = -(prob_guru * torch.log(prob_guru + 1e-12)).sum(-1).mean()
        return total / n, float(entropi)


def ambil_dinov2(resolusi: int) -> tuple[nn.Module, list[float], list[float], str]:
    from rfdetr import RFDETRLarge

    rf = RFDETRLarge(resolution=resolusi)
    dinov2 = rf.model.model.backbone[0].encoder
    sumber = str(rf.model_config.pretrain_weights)
    return copy.deepcopy(dinov2).cpu(), list(rf.means), list(rf.stds), sumber


def blok_dilatih(dinov2: nn.Module, n_blok: int) -> list[nn.Module]:
    vit = dinov2.encoder
    lapisan = vit.encoder.layer
    return list(lapisan[len(lapisan) - n_blok:]) + [vit.layernorm]


# --------------------------------------------------------------------------
# Probe k-NN kematangan (diagnostik)
# --------------------------------------------------------------------------
def kumpulkan_kotak(combined: Path, split: str) -> list[tuple[str, int, list[float]]]:
    kotak = []
    for label in sorted((combined / split / "labels").glob("*.txt")):
        citra = combined / split / "images" / f"{label.stem}.jpg"
        for baris in label.read_text().splitlines():
            q = baris.split()
            if len(q) >= 5:
                kotak.append((str(citra), int(q[0]), [float(v) for v in q[1:5]]))
    return kotak


def potong(entri, sisi=224):
    path, _, (cx, cy, w, h) = entri
    with Image.open(path) as im:
        W, H = im.size
        w2, h2 = w * 1.2 / 2, h * 1.2 / 2
        kotak = (max(0, (cx - w2) * W), max(0, (cy - h2) * H), min(W, (cx + w2) * W), min(H, (cy + h2) * H))
        return np.asarray(im.convert("RGB").crop(kotak).resize((sisi, sisi), Image.BICUBIC))


def siapkan_probe(combined: Path, n_latih: int, seed: int):
    rng = random.Random(seed)
    latih = kumpulkan_kotak(combined, "train")
    rng.shuffle(latih)
    latih = latih[:n_latih]
    uji = kumpulkan_kotak(combined, "valid")
    with ThreadPoolExecutor(32) as ex:
        x_latih = np.stack(list(ex.map(potong, latih)))
        x_uji = np.stack(list(ex.map(potong, uji)))
    y_latih = torch.tensor([e[1] for e in latih])
    y_uji = torch.tensor([e[1] for e in uji])
    return torch.from_numpy(x_latih), y_latih, torch.from_numpy(x_uji), y_uji


@torch.no_grad()
def fitur_probe(model: nn.Module, x_uint8: torch.Tensor, mean, std, batch=256) -> torch.Tensor:
    m = torch.tensor(mean, device="cuda").view(1, 3, 1, 1)
    s = torch.tensor(std, device="cuda").view(1, 3, 1, 1)
    keluaran = []
    for i in range(0, len(x_uint8), batch):
        x = x_uint8[i:i + batch].cuda().permute(0, 3, 1, 2).float().div(255)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            keluaran.append(model((x - m) / s).float())
    return F.normalize(torch.cat(keluaran), dim=-1)


def f1_makro(y, pred) -> float:
    skor = []
    for c in range(len(KELAS)):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        skor.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(skor))


def evaluasi_knn(model, probe, mean, std, k=20, suhu=0.07) -> dict:
    x_latih, y_latih, x_uji, y_uji = probe
    f_latih = fitur_probe(model, x_latih, mean, std)
    f_uji = fitur_probe(model, x_uji, mean, std)
    sim = f_uji @ f_latih.T
    nilai, idx = sim.topk(k, dim=1)
    bobot = (nilai / suhu).exp()
    suara = torch.zeros(len(f_uji), len(KELAS), device="cuda")
    suara.scatter_add_(1, y_latih.cuda()[idx], bobot)
    pred = suara.argmax(1).cpu()
    return {"akurasi": float((pred == y_uji).float().mean()), "f1_makro": f1_makro(y_uji, pred)}


# --------------------------------------------------------------------------
# Pelatihan
# --------------------------------------------------------------------------
def kosinus(langkah, total, awal, akhir):
    return akhir + 0.5 * (awal - akhir) * (1 + math.cos(math.pi * min(langkah, total) / max(total, 1)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--keluaran", type=Path, required=True)
    ap.add_argument("--combined", type=Path, default=Path("/root/data/SawitMVC-Combined-1716-RGB"))
    ap.add_argument("--langkah", type=int, default=3000)
    ap.add_argument("--langkah-kepala", type=int, default=300)
    ap.add_argument("--pemanasan-backbone", type=int, default=200)
    ap.add_argument("--beku-prototipe", type=int, default=150)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--blok-latih", type=int, default=4)
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--lr-kepala", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.04)
    ap.add_argument("--momentum-guru", type=float, default=0.994)
    ap.add_argument("--dim-keluar", type=int, default=4096)
    ap.add_argument("--sisi-global", type=int, default=512)
    ap.add_argument("--sisi-lokal", type=int, default=224)
    ap.add_argument("--n-lokal", type=int, default=6)
    ap.add_argument("--probe-setiap", type=int, default=500)
    ap.add_argument("--probe-latih", type=int, default=4000)
    ap.add_argument("--pekerja", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.keluaran.mkdir(parents=True, exist_ok=True)

    dinov2, mean, std, sumber_bobot = ambil_dinov2(1280)
    murid_bb = FiturPool(dinov2).cuda()
    guru_bb = copy.deepcopy(murid_bb)
    murid_kepala = KepalaDino(dim_keluar=args.dim_keluar).cuda()
    guru_kepala = copy.deepcopy(murid_kepala)
    for p in list(guru_bb.parameters()) + list(guru_kepala.parameters()):
        p.requires_grad = False

    for p in murid_bb.parameters():
        p.requires_grad = False
    param_bb = [p for m in blok_dilatih(murid_bb.dinov2, args.blok_latih) for p in m.parameters()]
    n_param_bb = sum(p.numel() for p in param_bb)

    def grup(params, lr):
        berbobot = [p for p in params if p.ndim > 1]
        tanpa = [p for p in params if p.ndim <= 1]
        return [{"params": berbobot, "lr": lr, "weight_decay": args.wd, "lr_dasar": lr},
                {"params": tanpa, "lr": lr, "weight_decay": 0.0, "lr_dasar": lr}]

    param_kepala = [p for p in murid_kepala.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(grup(param_bb, 0.0) + grup(param_kepala, args.lr_kepala))
    for g in opt.param_groups[:2]:
        g["jenis"] = "backbone"
    for g in opt.param_groups[2:]:
        g["jenis"] = "kepala"

    n_crop = 2 + args.n_lokal
    loss_fn = LossDino(args.dim_keluar, n_crop).cuda()
    daftar = [b for b in args.pool.read_text().splitlines() if b.strip()]
    aug = AugmentasiMultiCrop(args.sisi_global, args.sisi_lokal, args.n_lokal)
    mean_gpu = torch.tensor(mean, device="cuda").view(1, 3, 1, 1)
    std_gpu = torch.tensor(std, device="cuda").view(1, 3, 1, 1)
    loader = DataLoader(PoolCitra(daftar, aug), batch_size=args.batch, shuffle=True, drop_last=True,
                        num_workers=args.pekerja, pin_memory=True, persistent_workers=True,
                        generator=torch.Generator().manual_seed(args.seed))

    probe = siapkan_probe(args.combined, args.probe_latih, args.seed)
    riwayat_probe = [{"langkah": 0, **evaluasi_knn(guru_bb, probe, mean, std)}]
    print("probe awal", riwayat_probe[-1], flush=True)

    log = open(args.keluaran / "log_langkah.jsonl", "w")
    langkah, t0 = 0, time.time()
    backbone_aktif = False
    while langkah < args.langkah:
        for crops in loader:
            if langkah >= args.langkah:
                break
            if not backbone_aktif and langkah >= args.langkah_kepala:
                for p in param_bb:
                    p.requires_grad = True
                backbone_aktif = True

            # Jadwal laju belajar.
            lr_k = args.lr_kepala * min(1.0, (langkah + 1) / 100) * kosinus(langkah, args.langkah, 1.0, 0.0)
            if backbone_aktif:
                j = langkah - args.langkah_kepala
                sisa = args.langkah - args.langkah_kepala
                lr_b = args.lr_backbone * min(1.0, (j + 1) / args.pemanasan_backbone) * kosinus(j, sisa, 1.0, 0.0)
            else:
                lr_b = 0.0
            for g in opt.param_groups:
                g["lr"] = lr_b if g["jenis"] == "backbone" else lr_k
            m_guru = 1.0 - (1.0 - args.momentum_guru) * (math.cos(math.pi * langkah / args.langkah) + 1) / 2

            crops = [c.cuda(non_blocking=True) for c in crops]
            glob = torch.cat([warna_blur_gpu(crops[0], mean_gpu, std_gpu, p_blur=0.5),
                              warna_blur_gpu(crops[1], mean_gpu, std_gpu, p_blur=0.1)])
            lok = warna_blur_gpu(torch.cat(crops[2:]), mean_gpu, std_gpu, p_blur=0.5)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    keluaran_guru = guru_kepala(guru_bb(glob)).float()
                with torch.set_grad_enabled(backbone_aktif):
                    fitur = torch.cat([murid_bb(glob), murid_bb(lok)])
                keluaran_murid = murid_kepala(fitur).float()
            loss, entropi = loss_fn(keluaran_murid, keluaran_guru)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if langkah < args.beku_prototipe:
                for p in murid_kepala.terakhir.parameters():
                    p.grad = None
            norma = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 3.0)
            opt.step()

            with torch.no_grad():
                for pm, pg in zip(murid_bb.parameters(), guru_bb.parameters()):
                    if pm.requires_grad:
                        pg.mul_(m_guru).add_(pm.detach(), alpha=1 - m_guru)
                for pm, pg in zip(murid_kepala.parameters(), guru_kepala.parameters()):
                    pg.mul_(m_guru).add_(pm.detach(), alpha=1 - m_guru)

            langkah += 1
            catatan = {"langkah": langkah, "loss": float(loss), "entropi_guru": entropi,
                       "lr_backbone": lr_b, "lr_kepala": lr_k, "momentum_guru": m_guru,
                       "norma_grad": float(norma), "detik": round(time.time() - t0, 1)}
            log.write(json.dumps(catatan) + "\n")
            if langkah % 50 == 0:
                log.flush()
                print(catatan, flush=True)
            if langkah % args.probe_setiap == 0 or langkah == args.langkah:
                riwayat_probe.append({"langkah": langkah, **evaluasi_knn(guru_bb, probe, mean, std)})
                print("probe", riwayat_probe[-1], flush=True)
    log.close()

    torch.save(guru_bb.dinov2.state_dict(), args.keluaran / "backbone_guru.pth")
    torch.save(murid_bb.dinov2.state_dict(), args.keluaran / "backbone_murid.pth")
    ringkas = {
        "eksperimen": "V2-E-053",
        "pool": str(args.pool), "n_citra_pool": len(daftar),
        "sumber_bobot_awal": sumber_bobot,
        "param_backbone_dilatih": n_param_bb,
        "epoch_setara": round(args.langkah * args.batch / len(daftar), 2),
        "durasi_detik": round(time.time() - t0, 1),
        "argumen": {k: str(v) for k, v in vars(args).items()},
        "probe_knn": riwayat_probe,
        "n_probe": {"latih": len(probe[1]), "uji_valid": len(probe[3])},
    }
    (args.keluaran / "ringkasan_pretrain.json").write_text(json.dumps(ringkas, indent=2) + "\n")
    print(json.dumps(ringkas, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
