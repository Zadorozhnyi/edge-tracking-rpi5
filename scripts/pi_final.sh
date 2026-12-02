#!/bin/sh
# Підсумкові заміри на Raspberry Pi: швидкість мережі (6 варіантів), увесь кадр на всьому VID val для NCNN і baseline.
#   nohup scripts/pi_final.sh <тег> > runs/pi_final.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
T=${1:-pi_fan}
W=weights/yolo26n_visdrone
V="fp32_pt=pytorch:$W.pt fp32_ort=onnxruntime:$W.onnx int8_ort_full=onnxruntime:$W.int8_ort_full.onnx ov=openvino:$W.onnx int8_ov=openvino:$W.int8_ov.xml ncnn=ncnn:${W}_ncnn_model"
.venv/bin/python scripts/bench.py --threads 4 --warmup 20 --iters 100 --rounds 5 --tag ${T}_t4 $V
sleep 60
.venv/bin/python scripts/track_eval.py --weights $W.pt --backend ncnn --model ${W}_ncnn_model --threads 3 --prefetch 4 --tag ${T}_e2e_ncnn_t3_pf4
sleep 60
.venv/bin/python scripts/track_eval.py --weights $W.pt --backend pytorch --threads 4 --tag ${T}_e2e_fp32_pt_t4_pf0
echo DONE
