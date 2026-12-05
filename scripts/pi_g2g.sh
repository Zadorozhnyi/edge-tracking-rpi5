#!/bin/sh
# Затримка від скла до скла з камерою CSI, два режими по черзі, MediaMTX працює весь час:
#   a - сенсор 1296 x 972, кадр 960 x 540, 30 к/с (як у демо);  b - сенсор 640 x 480, кадр 640 x 360, 50 к/с.
#   nohup scripts/pi_g2g.sh > runs/pi_g2g.log 2>&1 &     (на ноутбуці - tools/glass_to_glass.html і знімки екрана)
cd "$(dirname "$0")/.." || exit 1
W=weights/yolo26n_visdrone_640x384_ncnn_model
third_party/mediamtx_arm64/mediamtx configs/mediamtx.yml > runs/mediamtx.log 2>&1 &
M=$!
sleep 3
echo "== a $(date +%T)"
.venv/bin/python scripts/live.py --backend ncnn --model $W --threads 3 --mode async --ladder --out rtsp --seconds 100 \
    --source picam:960x540:180 --fps 30 --width 960 --tag pi_g2g_a_960x540_30
sleep 5
echo "== b $(date +%T)"
.venv/bin/python scripts/live.py --backend ncnn --model $W --threads 3 --mode async --ladder --out rtsp --seconds 100 \
    --source picam:640x360:180:640x480 --fps 50 --width 640 --tag pi_g2g_b_640x360_50
kill $M
echo DONE
