#!/bin/sh
# Здоров'я Raspberry Pi раз на 5 с у runs/health.log: температура, частота, прапорці троттлінгу, напруга 5 В.
# Пишеться на карту одразу, тож якщо плата впаде, видно, що було перед падінням.
#   nohup scripts/health_log.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/.." && mkdir -p runs
while true; do
    echo "$(date +%FT%T) $(vcgencmd measure_temp) $(vcgencmd measure_clock arm) $(vcgencmd get_throttled) $(vcgencmd pmic_read_adc EXT5V_V | tr -s ' ')" >> runs/health.log
    sleep 5
done
