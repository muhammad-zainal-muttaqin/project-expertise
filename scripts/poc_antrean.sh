#!/usr/bin/env bash
# V2-E-053: antrean PoC di satu GPU. Menjalankan injeksi backbone, pretraining
# arm C setelah arm B selesai, fine-tuning per arm/seed saat slot dan memori
# GPU tersedia, lalu evaluasi pycocotools setiap run yang selesai.
# Status diturunkan dari berkas dan proses, sehingga antrean aman dijalankan ulang.
set -u
cd /root/repo
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
POC=/workspace/poc
L=$POC/logs
DATA=/root/data/SawitMVC-Combined-1716-RGB
MAKS_FT=${MAKS_FT:-3}
ANTRE=("B 42" "A 101" "C 42" "B 101" "C 101" "A 202" "B 202" "C 202")

catat() { echo "[$(date '+%F %T')] $*"; }

bobot_arm() {
    case $1 in
        A) echo "" ;;
        *) echo "$POC/weights/pretrain_$1.pth" ;;
    esac
}

evaluasi() {  # nama
    python scripts/eval_new763_pycoco.py --kind rfdetr \
        --weights $POC/runs/$1/checkpoint_best_ema.pth --dataset $DATA --run-name $1 \
        --out-json $POC/hasil/$1.json --pred-dir $POC/hasil/prediksi > $L/eval_$1.log 2>&1
}

jalankan_ft() {  # arm seed
    local nama=poc_$1_s$2 w
    w=$(bobot_arm $1)
    rm -rf $POC/runs/$nama && mkdir -p $POC/runs/$nama && touch $POC/runs/$nama/BERJALAN
    (
        if python scripts/poc_finetune_rfdetr.py --arm $1 --seed $2 --workers 5 ${w:+--weights $w} \
            > $L/ft_$1_s$2.log 2>&1; then
            evaluasi $nama
            touch $POC/runs/$nama/SELESAI
        else
            touch $POC/runs/$nama/GAGAL
        fi
        rm -f $POC/runs/$nama/BERJALAN
    ) &
    catat "mulai $nama"
}

suntik() {  # arm
    if python scripts/poc_suntik_backbone.py --backbone $POC/pretrain/$1/backbone_guru.pth \
        --keluaran $POC/weights/pretrain_$1.pth > $L/suntik_$1.log 2>&1; then
        catat "suntik $1 selesai"
    else
        catat "suntik $1 GAGAL"
        exit 1
    fi
}

memori_bebas() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }

while true; do
    if [ -f $POC/pretrain/B/ringkasan_pretrain.json ] && [ ! -f $POC/weights/pretrain_B.pth ]; then suntik B; fi
    if [ -f $POC/pretrain/B/ringkasan_pretrain.json ] && [ ! -f $POC/pretrain/C/ringkasan_pretrain.json ] \
        && ! pgrep -f "^python scripts/poc_pretrain_dino.py" > /dev/null; then
        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python scripts/poc_pretrain_dino.py --pool $POC/pools/pool_C.txt \
            --keluaran $POC/pretrain/C --pekerja 3 > $L/pretrain_C.log 2>&1 &
        catat "mulai pretraining C"
        sleep 240
    fi
    if [ -f $POC/pretrain/C/ringkasan_pretrain.json ] && [ ! -f $POC/weights/pretrain_C.pth ]; then suntik C; fi

    # Urutan ketat: kepala antrean menunggu bobotnya siap agar run B/C
    # tidak tertahan oleh run A yang mengisi slot lebih dulu.
    berjalan=$(ls $POC/runs/*/BERJALAN 2>/dev/null | wc -l)
    if [ ${#ANTRE[@]} -gt 0 ] && [ $berjalan -lt $MAKS_FT ] && [ $(memori_bebas) -gt 14000 ]; then
        read -r arm seed <<< "${ANTRE[0]}"
        w=$(bobot_arm $arm)
        if [ -z "$w" ] || [ -f "$w" ]; then
            jalankan_ft $arm $seed
            ANTRE=("${ANTRE[@]:1}")
            sleep 240
        fi
    fi

    if [ ${#ANTRE[@]} -eq 0 ] && [ $(ls $POC/runs/*/BERJALAN 2>/dev/null | wc -l) -eq 0 ]; then
        catat "antrean selesai"
        break
    fi
    sleep 60
done
wait
