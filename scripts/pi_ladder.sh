#!/bin/sh
# Перевірка драбини деградації на Raspberry Pi з живим демо (RTSP -> MediaMTX):
#   L4 - детектор штучно зависає на 3 с; L3 - MediaMTX зупинено на 10 с і запущено знову;
#   L1 - пороги 50 / 46 °C замість 80 / 70, бо з кулером плата не доходить до 80 °C (перевірка механізму).
#   nohup scripts/pi_ladder.sh > runs/pi_ladder.log 2>&1 &      (лише L1: scripts/pi_ladder.sh l1)
cd "$(dirname "$0")/.." || exit 1
W=weights/yolo26n_visdrone_640x384_ncnn_model
S=data/visdrone/VisDrone2019-VID-val/sequences/uav0000086_00000_v
start_mtx() { third_party/mediamtx_arm64/mediamtx configs/mediamtx.yml > runs/mediamtx.log 2>&1 & echo $! > runs/mediamtx.pid; sleep 3; }
stop_mtx() { kill "$(cat runs/mediamtx.pid)"; }
start_mtx
if [ "$1" = "l1_nocooler" ]; then
  echo "== L1 без кулера: старт $(vcgencmd measure_temp), пороги 80 / 70 °C, 30 с"
  .venv/bin/python scripts/live.py --backend ncnn --model $W --threads 3 --mode async --source $S --out rtsp \
      --seconds 600 --ladder --tag pi_ladder_l1_nocooler
  stop_mtx
  echo DONE
  exit 0
fi
if [ "$1" != "l1" ]; then
.venv/bin/python scripts/live.py --backend ncnn --model $W --threads 3 --mode async --source $S --out rtsp \
    --seconds 70 --ladder --stall-at 20 --stall-s 3 --tag pi_ladder_l3_l4 &
P=$!
sleep 40; echo "== MediaMTX стоп $(date +%T)"; stop_mtx; sleep 10; echo "== MediaMTX старт $(date +%T)"; start_mtx
wait $P
sleep 30
fi
# L1: з кулером плата не доходить до 80 °C, тож пороги нижчі: детектор на повній частоті гріє плату до 50 °C,
# L1 обмежує його до 4 Гц, плата остигає нижче 46 °C за 10 с - і назад; спершу чекаю, поки плата охолоне до 40 °C
while [ "$(vcgencmd measure_temp | grep -o '[0-9]*' | head -1)" -ge 40 ]; do sleep 10; done
echo "== L1: старт $(vcgencmd measure_temp), поріг 50 °C, назад нижче 46 °C протягом 10 с"
.venv/bin/python scripts/live.py --backend ncnn --model $W --threads 3 --mode async --source $S --out rtsp \
    --seconds 300 --ladder --l1-hot 50 --l1-cool 46 --l1-cool-s 10 --tag pi_ladder_l1
stop_mtx
echo DONE
exit 0
# L1 без кулера, справжні пороги 80 / 70 °C: scripts/pi_ladder.sh l1_nocooler (кулер вимкнено перед запуском)
