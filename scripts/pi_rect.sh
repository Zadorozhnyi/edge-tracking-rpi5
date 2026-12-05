#!/bin/sh
# Прямокутний вхід 640 x 384 на Raspberry Pi: швидкість мережі, увесь кадр, точність, живе демо поруч із 640 x 640.
#   nohup scripts/pi_rect.sh <тег> > runs/pi_rect.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
T=${1:-pi_cooler}
W=weights/yolo26n_visdrone
S=data/visdrone/VisDrone2019-VID-val/sequences/uav0000086_00000_v
.venv/bin/python scripts/bench.py --threads 4 --warmup 20 --iters 100 --rounds 5 --tag ${T}_rect_t4 \
    ncnn=ncnn:${W}_ncnn_model ncnn_rect=ncnn:${W}_640x384_ncnn_model ov=openvino:$W.onnx ov_rect=openvino:${W}_640x384.onnx
sleep 60
.venv/bin/python scripts/track_eval.py --weights $W.pt --backend ncnn --model ${W}_640x384_ncnn_model --threads 4 \
    --tag ${T}_e2e_rect_ncnn_t4_pf0
sleep 60
.venv/bin/python scripts/track_eval.py --weights $W.pt --backend ncnn --model ${W}_640x384_ncnn_model --threads 3 \
    --prefetch 1 --tag ${T}_e2e_rect_ncnn_t3_pf1
sleep 60
.venv/bin/python scripts/det_pipeline.py --backend ncnn --model ${W}_640x384_ncnn_model --tag pi_rect384 --threads 4
third_party/mediamtx_arm64/mediamtx configs/mediamtx.yml > runs/mediamtx.log 2>&1 &
M=$!
sleep 3
for m in ncnn_model 640x384_ncnn_model; do      # те саме демо, дві моделі по черзі
  sleep 60
  .venv/bin/python scripts/live.py --backend ncnn --model ${W}_$m --threads 3 --mode async --source $S --out rtsp \
      --seconds 120 --tag ${T}_demo_async_$m
done
kill $M
echo DONE
