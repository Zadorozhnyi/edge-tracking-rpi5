# Edge Tracking: трекінг об'єктів з дрона на Raspberry Pi 5

Фінальний проєкт курсу Computer Vision Advanced (robot_dreams), варіант 4 "Edge tracking". Роблю сам.

## Задача

Детектор і трекер для відео з дрона, які працюють у реальному часі на Raspberry Pi 5 і передають кадри з треками в
браузер. Цілі з висоти дрібні (люди, авто, часто менше 32 px), тому кожен крок прискорення перевіряю не лише за mAP, а й
за recall малих об'єктів і за якістю треків.

Baseline - той самий донавчений детектор у PyTorch FP32 з ByteTrack. Мета - у 2-3 рази більше кадрів за секунду на Pi без
помітної втрати mAP і HOTA.

## Метрики

- **Детекція** на VisDrone2019-DET val (548 кадрів): mAP50-95, mAP50, recall об'єктів < 32 px.
- **Трекінг** на VisDrone2019-VID val (7 послідовностей, 2846 кадрів): HOTA з розкладом на DetA і AssA, MOTA, IDF1
  (TrackEval).
- **Швидкість**: p50 і p99 кожної стадії кадру (читання, препроцесинг, інференс, постпроцесинг, трекер) і FPS кінця в
  кінець, раунди по черзі, як у заняттях 15-17. На Pi ще температура, частота і прапорці троттлінгу.

## План

| # | Етап | Заняття | Стан |
|---|------|---------|------|
| 1 | Донавчання YOLO26n (основна) і YOLO11n на VisDrone-DET, Colab T4 | 15 | в роботі |
| 2 | Baseline на ноутбуці: PyTorch FP32, ByteTrack, TrackEval, профіль стадій кадру | 9, 17 | в роботі |
| 3 | Експорт ONNX і рантайми: ONNX Runtime і OpenVINO на ноутбуці, NCNN і ONNX Runtime на Pi | 17 | |
| 4 | FP16 і INT8 PTQ з перевіркою малих цілей | 16 | |
| 5 | Pi 5: профіль кадру, температура, троттлінг, тривале навантаження | 17 | |
| 6 | Трансляція в браузер (WebRTC) | 10 | |
| 7 | Архітектура, бюджет затримки і деградація під навантаженням | 18 | |
| 8 | Підсумкова таблиця проти baseline, демо | 19 | |

## Залізо

- Raspberry Pi 5 - цільовий пристрій.
- Ноутбук з Intel Core i7-1260P без NVIDIA GPU - розробка і другий вимірюваний пристрій (OpenVINO).
- Google Colab, T4 - лише навчання детектора.

## Структура

```
colab/                  ноутбук донавчання детектора в Colab
edgetrack/visdrone.py   кадри й розмітка VisDrone, DET val у форматі YOLO
edgetrack/pipeline.py   стадії кадру: letterbox, рантайм, декодування і NMS, ByteTrack, замір кожної стадії
edgetrack/mot_eval.py   HOTA / MOTA / IDF1 через TrackEval за протоколом VisDrone-MOT
scripts/track_eval.py   детектор + трекер на VID val: метрики трекінгу і час стадій -> results/track_*.json
scripts/det_eval.py     mAP і recall за розміром цілі на DET val -> results/det_*.json
scripts/check_eval.py   перевірка протоколу: розмітка, подана як вихід трекера, дає 1.0
```

Детектор віддає сирий вихід (NMS поза графом), а декодування і NMS однакові для всіх рантаймів. Мій NMS на numpy і
OpenCV дає ті самі бокси, що й NMS Ultralytics, а PyTorch, ONNX Runtime і OpenVINO на тих самих кадрах дають однакові
треки, тож різниця між рантаймами - лише у швидкості та точності самої мережі.

Протокол трекінгу: цілі - 5 класів VisDrone-MOT (pedestrian, car, van, truck, bus) як один клас. Інші класи й цілі в
зонах ігнорування - відволікачі: бокс трекера, що збігся з ними або має центр у зоні ігнорування, не рахується ні як
TP, ні як FP.

## Встановлення (ноутбук)

Потрібен Python 3.11 (не rc: torch 2.14 вимагає `sys.get_int_max_str_digits`).

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv/bin/python scripts/check_eval.py
```

## Запуск

```bash
.venv/bin/python scripts/det_eval.py --model weights/yolo26n_visdrone.pt
.venv/bin/python scripts/track_eval.py --weights weights/yolo26n_visdrone.pt --backend pytorch --threads 4
.venv/bin/python scripts/track_eval.py --weights weights/yolo26n_visdrone.pt --backend openvino --threads 4
```

## Дані

VisDrone2019 DET val і VID val - скриптом курсу `tools/fetch_visdrone.py`, корінь даних - змінна `VISDRONE_ROOT`
(за замовчуванням `data/visdrone`). Ваги, дані й проміжні моделі в git не йдуть.
