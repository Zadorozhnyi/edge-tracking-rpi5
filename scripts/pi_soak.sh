#!/bin/sh
# Потужність і довгий прогін на Raspberry Pi: простій 60 с, baseline 3 хв, NCNN 30 хв до плато, звірка детекцій.
#   nohup scripts/pi_soak.sh <тег> > runs/pi_soak.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
T=${1:-pi_cooler}
W=weights/yolo26n_visdrone
.venv/bin/python scripts/soak.py --idle 60 --tag ${T}_idle
.venv/bin/python scripts/soak.py --backend pytorch --model $W.pt --threads 4 --prefetch 0 --minutes 3 --tag ${T}_fp32_pt_t4_pf0
sleep 120
.venv/bin/python scripts/soak.py --backend ncnn --model ${W}_ncnn_model --threads 3 --prefetch 1 --minutes 30 --tag ${T}_ncnn_t3_pf1
sleep 60
.venv/bin/python scripts/parity.py --device pi --threads 4 --tags pi_ncnn pi_ov pi_int8_ort_full
echo DONE
