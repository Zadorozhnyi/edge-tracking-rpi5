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
| 1 | Донавчання YOLO26n (основна) і YOLO11n на VisDrone-DET, Colab T4 | 15 | YOLO26n готова, YOLO11n далі |
| 2 | Baseline на ноутбуці: PyTorch FP32, ByteTrack, TrackEval, профіль стадій кадру | 9, 17 | готово |
| 3 | Експорт ONNX і рантайми: ONNX Runtime і OpenVINO на ноутбуці, NCNN і ONNX Runtime на Pi | 17 | ноутбук готово, Pi далі |
| 4 | FP16 і INT8 PTQ з перевіркою малих цілей | 16 | |
| 5 | Pi 5: профіль кадру, температура, троттлінг, тривале навантаження | 17 | |
| 6 | Трансляція в браузер (WebRTC) | 10 | |
| 7 | Архітектура, бюджет затримки і деградація під навантаженням | 18 | |
| 8 | Підсумкова таблиця проти baseline, демо | 19 | |

## Результати

### Baseline: YOLO26n, донавчена на VisDrone-DET (40 епох, Colab T4)

Детекція, VisDrone2019-DET val (548 кадрів, 38759 цілей), `max_det` 1000 (`results/det_yolo26n_visdrone.json`):

| mAP50-95 | mAP50 | recall < 16 px | recall 16-32 px | recall < 32 px |
|---|---|---|---|---|
| 0.164 | 0.302 | 0.286 | 0.666 | 0.378 |

92 % цілей у val менші за 32 px, 70 % - менші за 16 px, тож саме найдрібніші цілі - головне слабке місце, і кожне
прискорення перевіряю насамперед на них. `max_det` 1000, бо на щільних кадрах VisDrone дефолтні 300 боксів (Ultralytics
піднімає їх до 317) відрізають правильні детекції: з ними mAP50-95 0.160 і mAP50 0.291, а з 1000 - ті самі 0.164 і 0.302,
що показав валідатор під час навчання. Навчання вийшло на плато: епохи 30-40 додали лише 0.002 mAP50-95.

Трекінг, VisDrone2019-VID val (7 послідовностей, 2846 кадрів), ByteTrack, ноутбук i7-1260P, 4 потоки
(`results/track_*.json`):

| Рантайм | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | кадр p50 / p99, мс | к/с | інференс p50, мс |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 (baseline) | 0.397 | 0.356 | 0.463 | 0.304 | 0.450 | 1127 | 91.9 / 135.0 | 10.9 | 60.9 |
| ONNX Runtime FP32 | 0.397 | 0.356 | 0.463 | 0.304 | 0.450 | 1127 | 68.4 / 89.8 | 14.6 | 36.6 |
| OpenVINO FP32 | 0.397 | 0.356 | 0.463 | 0.304 | 0.450 | 1130 | 65.3 / 98.8 | 15.3 | 34.5 |

Якість трекінгу на всіх трьох рантаймах однакова, змінюється лише швидкість. Решта кадру поза мережею - близько 30 мс:
читання JPEG з диска 19 мс, letterbox 5 мс, NMS 1 мс, ByteTrack 3.5 мс. На OpenVINO це вже майже половина кадру, тож
далі, крім самої мережі, читання кадру треба винести в окремий потік. Це один прохід по всіх кадрах, а не раунди по
черзі, тож для підсумкової таблиці швидкість переміряю за протоколом занять 15-17.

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
