#!/usr/bin/env bash
# V2-E-053: siapkan pod RunPod (template PyTorch 2.8 / CUDA 12.8) untuk reproduksi PoC.
# Jalankan `hf auth login` (akses ULM-DS-Lab) lebih dulu. Repo diharapkan di $REPO.
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1
REPO=${REPO:-/root/repo}
DATA=${DATA:-/root/data}

pip install -q -U "huggingface_hub[hf_xet]"
pip install -q --ignore-installed blinker cryptography
pip install -q "rfdetr[train,loggers]==1.8.3" pycocotools imagehash opencv-python-headless
pip install -q -U "fsspec[http]>=2025.5.0"

# Volume jaringan RunPod menolak utime, sehingga shutil.copy2 di akhir fit gagal.
BEST=$(python -c "import rfdetr, os; print(os.path.join(os.path.dirname(rfdetr.__file__), 'training/callbacks/best_model.py'))")
sed -i "s/shutil.copy2(/shutil.copyfile(/g" "$BEST"

# Dataset di disk lokal kontainer; volume jaringan lambat untuk ribuan berkas kecil.
python - <<PY
from huggingface_hub import snapshot_download
snapshot_download("ULM-DS-Lab/SawitMVC-YOLO", repo_type="dataset", local_dir="$DATA/SawitMVC-YOLO",
                  allow_patterns=["images/**", "labels/**", "data.yaml"], max_workers=32)
snapshot_download("ULM-DS-Lab/SawitMVC-Depth-YOLO", repo_type="dataset", local_dir="$DATA/SawitMVC-Depth-YOLO",
                  allow_patterns=[f"{s}/{d}/**" for s in ("train", "valid", "test") for d in ("images", "labels")]
                  + ["data.yaml"], max_workers=32)
snapshot_download("ULM-DS-Lab/Sawit", repo_type="dataset", local_dir="$DATA/Sawit",
                  allow_patterns=["Video-Frames/**"], max_workers=32)
PY
python "$REPO/scripts/build_combined_rgb_dataset.py" --sawit "$DATA/SawitMVC-YOLO" \
    --depth-rgb "$DATA/SawitMVC-Depth-YOLO" --output "$DATA/SawitMVC-Combined-1716-RGB"

# Lightning dengan fsspec baru meninggalkan salinan last.ckpt (566 MB) di /tmp setiap epoch.
nohup bash -c 'while true; do find /tmp -maxdepth 1 -type f -name "tmp*" -size +100M -mmin +3 -delete; sleep 120; done' \
    > /dev/null 2>&1 &
python -c "import torch, rfdetr, pytorch_lightning; print('siap', torch.cuda.get_device_name(0))"
