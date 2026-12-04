# Edge Tracking: трекінг об'єктів з дрона на Raspberry Pi 5

Фінальний проєкт курсу Computer Vision Advanced (robot_dreams), варіант 4 "Edge tracking". Роблю сам.

## Задача

Детектор і трекер для відео з дрона, які працюють у реальному часі на Raspberry Pi 5 і передають кадри з треками в
браузер. Цілі з висоти дрібні (люди, авто, часто менше 32 px), тому кожен крок прискорення перевіряю не лише за mAP, а й
за recall малих об'єктів і за якістю треків.

Baseline - той самий донавчений детектор у PyTorch FP32 з ByteTrack. Мета - у 2-3 рази більше кадрів за секунду на Pi без
помітної втрати mAP і HOTA.

## Існуючі підходи

- **Детекція.** Сімейство YOLO - однопрохідні детектори реального часу; YOLOv10 (Wang et al., NeurIPS 2024) і YOLO26
  мають голову без NMS. Для дрібних цілей кадр ріжуть на тайли (SAHI, Akyon et al., ICIP 2022): recall вищий, але час
  кадру зростає кратно.
- **Трекінг.** SORT і DeepSORT (Wojke et al., ICIP 2017) - фільтр Калмана і зіставлення, DeepSORT додає ReID-мережу,
  тобто ще один інференс на кожну ціль. ByteTrack (Zhang et al., ECCV 2022) бере й слабкі детекції і обходиться без ReID.
- **Дані й метрики.** VisDrone (Zhu et al., TPAMI 2021) - знімки й відео з дронів; HOTA (Luiten et al., IJCV 2021)
  оцінює окремо детекцію і зв'язування в часі.
- **Edge.** Типовий шлях - Jetson і TensorRT FP16 / INT8; INT8 PTQ - за Jacob et al., CVPR 2018. Для орієнтиру з
  заняття 17 (слайди й `lessons/17-edge-inference` курсу): YOLO26n у TensorRT FP16 на Jetson Orin Nano Super - 4.57 мс
  (таблиця Ultralytics), на CPU Raspberry Pi 5 у NCNN - 67 мс (Ultralytics) і 64.4 мс (замір заняття, ONNX Runtime на
  тій самій платі - 127 мс), YOLO26n на Pi 5 з Hailo-8 - 8.5 мс на чипі, близько 96 к/с (замір заняття).

**Чому без TensorRT.** Умова треку пропонує ONNX -> TensorRT, але TensorRT працює лише на GPU NVIDIA. У Raspberry Pi 5
GPU VideoCore VII без CUDA і немає NPU, тож мережа рахується на 4 ядрах Cortex-A76. Замість TensorRT я порівнюю
рантайми для CPU з того самого ONNX: ONNX Runtime, OpenVINO і NCNN; FP16 тут дає NCNN, INT8 - ONNX Runtime (QDQ),
OpenVINO (NNCF) і NCNN. Мій NCNN FP16 на Pi 5 - 60.2 мс на мережу, на рівні 64-67 мс із заняття 17, і так само
удвічі швидший за ONNX Runtime FP32 (122.2 мс; у занятті 64.4 проти 127 мс).

## Метрики

- **Детекція** на VisDrone2019-DET val (548 кадрів): mAP50-95, mAP50, recall об'єктів < 32 px.
- **Трекінг** на VisDrone2019-VID val (7 послідовностей, 2846 кадрів): HOTA з розкладом на DetA і AssA, MOTA, IDF1
  (TrackEval).
- **Швидкість**: p50 і p99 кожної стадії кадру (читання, препроцесинг, інференс, постпроцесинг, трекер) і к/с кінця в
  кінець за один прохід по всьому VID val; швидкість самої мережі - окремо, раундами по черзі, як у заняттях 15-17.
  На Pi ще температура, частота і прапорці троттлінгу.

## План

| # | Етап | Заняття | Стан |
|---|------|---------|------|
| 1 | Донавчання YOLO26n (основна) і YOLO11n на VisDrone-DET, Colab T4 | 15 | готово |
| 2 | Baseline на ноутбуці: PyTorch FP32, ByteTrack, TrackEval, профіль стадій кадру | 9, 17 | готово |
| 3 | Експорт ONNX і рантайми: ONNX Runtime і OpenVINO на ноутбуці, NCNN і ONNX Runtime на Pi | 17 | готово |
| 4 | FP16 і INT8 PTQ з перевіркою малих цілей | 16 | готово |
| 5 | Pi 5: профіль кадру, температура, троттлінг, тривале навантаження | 17 | готово, підсумкові заміри із зовнішнім кулером |
| 6 | Трансляція в браузер (WebRTC) | 10 | готово |
| 7 | Архітектура, бюджет затримки і деградація під навантаженням (`docs/architecture.md`) | 18 | бюджет, черги, FMEA і драбина є; в коді L0 і IDR з L2, L1, L3, L4 - план |
| 8 | Підсумкова таблиця проти baseline, демо, презентація (`docs/edge_tracking_presentation.pptx`) | 19 | готово |

## Результати

### Підсумок

Таблицю збирає `scripts/summary.py` з `results/*.json`. mAP і recall - мого пайплайна на DET val, HOTA і IDF1 - на VID
val, к/с - увесь кадр (читання, letterbox, мережа, NMS, ByteTrack), прискорення - до baseline того самого пристрою.

<!-- summary:start -->
| Пристрій | Варіант | mAP50-95 | recall < 32 px | HOTA | IDF1 | к/с усього кадру | затримка кадру p50 / p99, мс | мережа p50, мс | прискорення к/с |
|---|---|---|---|---|---|---|---|---|---|
| ноутбук i7-1260P | PyTorch FP32, 4 потоки (baseline) | 0.151 | 0.381 | 0.397 | 0.450 | 11.4 | 91 / 123 | 73.0 | 1.00 x |
| ноутбук i7-1260P | ONNX Runtime INT8, 3 + потік читання | 0.145 | 0.373 | 0.390 | 0.443 | 26.0 |  | 27.5 | 2.28 x |
| ноутбук i7-1260P | OpenVINO INT8, 3 + потік читання | 0.142 | 0.358 | 0.388 | 0.439 | 27.7 |  | 21.5 | 2.43 x |
| Raspberry Pi 5 | PyTorch FP32, 4 потоки (baseline) | 0.151 | 0.381 | 0.396 | 0.447 | 3.7 | 275 / 334 | 234.0 | 1.00 x |
| Raspberry Pi 5 | ONNX Runtime INT8, 4 потоки | 0.145 | 0.374 |  |  |  |  | 66.3 |  |
| Raspberry Pi 5 | OpenVINO FP16, 4 потоки | 0.150 | 0.381 |  |  |  |  | 60.9 |  |
| Raspberry Pi 5 | NCNN FP16, 3 + потік читання | 0.151 | 0.380 | 0.397 | 0.449 | 11.9 |  | 60.2 | 3.22 x |
| Raspberry Pi 5 | NCNN FP16, 4 потоки, без черги | 0.151 | 0.380 | 0.397 | 0.449 | 10.7 | 99 / 171 | 60.2 | 2.90 x |

mAP50-95 і recall < 32 px - мого пайплайна на DET val; HOTA й IDF1 - на VID val; к/с - увесь кадр (читання, letterbox, мережа, NMS, ByteTrack), середнє по послідовностях; мережа p50 - окремий замір лише мережі на 4 потоках, раунди по черзі; затримка кадру - від початку читання кадру до виходу з ByteTrack (у прогонах з чергою на 4 кадри не міряна, з чергою на 1 кадр - 257 / 302 мс, `results/track_pi_cooler_e2e_ncnn_t3_pf1.json`); прискорення - к/с до baseline того самого пристрою. На Pi частота весь час 2.4 ГГц без троттлінгу (поле `thermal` у JSON).

Середнє по послідовностях дає кожному з 7 відео однакову вагу. Загальна пропускна здатність (усі кадри / сумарний час = 1000 / середній кадр, мс) трохи нижча: ноутбук i7-1260P, PyTorch FP32, 4 потоки (baseline): 10.6; ноутбук i7-1260P, ONNX Runtime INT8, 3 + потік читання: 24.6; ноутбук i7-1260P, OpenVINO INT8, 3 + потік читання: 26.0; Raspberry Pi 5, PyTorch FP32, 4 потоки (baseline): 3.6; Raspberry Pi 5, NCNN FP16, 3 + потік читання: 11.8; Raspberry Pi 5, NCNN FP16, 4 потоки, без черги: 9.8.
<!-- summary:end -->

### Baseline: YOLO26n, донавчена на VisDrone-DET (40 епох, Colab T4)

Детекція, VisDrone2019-DET val (548 кадрів, 38759 цілей), `max_det` 1000 (`results/det_yolo26n_visdrone.json`):

| mAP50-95 | mAP50 | recall < 16 px | recall 16-32 px | recall < 32 px |
|---|---|---|---|---|
| 0.164 | 0.302 | 0.286 | 0.666 | 0.378 |

92 % цілей у val менші за 32 px, 70 % - менші за 16 px, тож саме найдрібніші цілі - головне слабке місце, і кожне
прискорення перевіряю насамперед на них. `max_det` 1000, бо на щільних кадрах VisDrone дефолтних 300 боксів
замало: у val на кадрі буває до 317 цілей. Ultralytics сам піднімає ліміт до 317, і з ним mAP50-95 0.160, mAP50 0.291
(`results/det_yolo26n_visdrone_maxdet300.json`), а з 1000 - 0.164 і 0.302. Навчання вийшло на плато: на валідації під
час навчання епохи 30-40 додали лише 0.002 mAP50-95 (`results/train_yolo26n_visdrone.csv`).

Трекінг, VisDrone2019-VID val (7 послідовностей, 2846 кадрів), ByteTrack, ноутбук i7-1260P, 4 потоки
(`results/track_*.json`):

| Рантайм | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | кадр p50 / p99, мс | к/с (1000 / кадр p50) | інференс p50, мс |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 (baseline) | 0.397 | 0.356 | 0.463 | 0.304 | 0.450 | 1127 | 91.9 / 135.0 | 10.9 | 60.9 |
| ONNX Runtime FP32 | 0.397 | 0.356 | 0.463 | 0.304 | 0.450 | 1127 | 68.4 / 89.8 | 14.6 | 36.6 |
| OpenVINO FP32 | 0.397 | 0.356 | 0.463 | 0.304 | 0.450 | 1130 | 65.3 / 98.8 | 15.3 | 34.5 |

Якість трекінгу на всіх трьох рантаймах однакова, змінюється лише швидкість. Решта кадру поза мережею - близько 30 мс:
читання JPEG з диска 19 мс, letterbox 5 мс, NMS 1 мс, ByteTrack 3.5 мс. На OpenVINO це вже майже половина кадру, тож
далі, крім самої мережі, читання кадру треба винести в окремий потік. Це один прохід по всіх кадрах, а не раунди по
черзі, тому швидкість самої мережі я окремо міряю раундами за протоколом занять 15-17 (`scripts/bench.py`, нижче).

### Два mAP: як у Ultralytics і як у пайплайні

Валідатор Ultralytics рахує mAP у режимі multi-label: один якір може дати бокси кількох класів. Трекер так не працює,
у нього один клас на бокс. На тому самому виході мережі multi-label NMS дає mAP50-95 0.166 і mAP50 0.303, а мій
пайплайн з одним класом на бокс - 0.151 і 0.270, recall < 32 px майже однаковий (0.383 і 0.381,
`results/det_heads.json`, `results/detp_fp32.json`). Для порівняння з курсом і статтями наводжу mAP Ultralytics, а FP32 з INT8 порівнюю за mAP пайплайна.
NMS-free голова YOLO26 (top-1000) дає 0.160 mAP50-95, але recall < 32 px лише 0.341 проти 0.381 (там само), тож
лишаю голову з NMS: вона краща на дрібних цілях, а сам NMS займає близько 1 мс.

### INT8 на ноутбуці

Калібрування - 128 кадрів MDMT (інший датасет з дрона, не перетинається з DET val і VID val), рецепт заняття 16:
квантую лише згортки, ваги int8 per-channel, 6 вихідних згорток голови у float. Для ONNX Runtime активації u8: тоді
він зливає всі 96 int8-згорток у QLinearConv (`results/ort_ops.json`). Чому саме u8 - з мого ДЗ 16: там зі
знаковими int8-активаціями ONNX Runtime на x86 злив у QLinearConv лише 3 з 81 згортки, а решту рахував у float. Різниці - до FP32 з 95 % CI
парного бутстрепу за кадрами (`results/detp_*.json`, `results/track_*int8*.json`):

| Варіант | mAP50-95 | різниця mAP, п.п. | recall < 32 px | різниця recall < 32, п.п. | HOTA | MOTA | IDF1 |
|---|---|---|---|---|---|---|---|
| FP32 | 0.151 | | 0.381 | | 0.397 | 0.304 | 0.450 |
| ONNX Runtime INT8 (u8) | 0.145 | -0.57 (-0.73...-0.43) | 0.377 | -0.41 (-0.61...-0.22) | 0.392 | 0.293 | 0.446 |
| OpenVINO INT8 (NNCF) | 0.142 | -0.96 (-1.12...-0.78) | 0.358 | -2.27 (-2.54...-2.01) | 0.388 | 0.306 | 0.439 |

INT8 в ONNX Runtime майже безкоштовний, а OpenVINO INT8 губить на дрібних цілях у 5.5 раза більше (-2.27 проти -0.41
п.п.) - так само, як у ДЗ 16 на іншій моделі й іншому датасеті.

### Звірка детекцій з PyTorch

Як радить заняття 17, крім mAP звіряю самі бокси: для кожного бокса PyTorch FP32 з conf >= 0.25 шукаю бокс варіанта
того самого класу з IoU >= 0.9 на тих самих 548 кадрах DET val (25 532 бокси, 88 % з них менші за 32 px на вході 640;
`scripts/parity.py`, `results/parity_laptop.json`). Прапорці експорту - у `results/export_flags.json`: opset 18,
статичний вхід 1 x 3 x 640 x 640, simplify, NMS поза графом, голова one-to-many (end2end False), 368 вузлів.

| Варіант (ноутбук) | збіг, IoU >= 0.9 | з них < 32 px | збіг, IoU >= 0.5 | середня різниця score |
|---|---|---|---|---|
| ONNX Runtime FP32 | 100 % | 100 % | 100 % | 0.000001 |
| OpenVINO, точність за замовчуванням (f32) | 100 % | 100 % | 100 % | 0.000001 |
| NCNN (x86) | 100 % | 100 % | 100 % | 0.000001 |
| ONNX Runtime INT8 (u8) | 60.7 % | 56.8 % | 89.1 % | 0.031 |
| OpenVINO INT8 (NNCF) | 48.5 % | 43.7 % | 82.6 % | 0.041 |
| NCNN INT8, перцентиль 99.999 | 33.2 % | 28.4 % | 89.6 % | 0.031 |
| NCNN INT8, KL | 6.5 % | 3.6 % | 41.0 % | 0.094 |

Експорт без тихих помилок: три рантайми FP32 дають ті самі бокси, score відрізняється щонайбільше на 0.000012, і на
conf >= 0.1, з якого бере ByteTrack, збіг теж 100 %. OpenVINO на i7-1260P за замовчуванням рахує у f32
(`INFERENCE_PRECISION_HINT`; у занятті 17 на іншому x86 за замовчуванням був bf16). INT8 при IoU >= 0.9 збігається
лише на 33-61 %: цілі дрібні, і зсув рамки на пів пікселя вже дає IoU < 0.9. При IoU >= 0.5 ті самі цілі є на
83-90 %, тобто INT8 здебільшого зсуває рамки, а не губить цілі. Тому звірка IoU >= 0.9 - перевірка експорту FP-моделей,
а INT8 оцінюю за mAP і recall з CI (таблиця вище). Звідси ж видно різницю між INT8: NCNN INT8 при IoU 0.5 не гірший за
ONNX Runtime (89.6 проти 89.1 %), а при 0.9 - майже вдвічі гірший, тобто втрачає саме точність рамок; OpenVINO INT8
найгірший при IoU 0.5 - це ті самі загублені дрібні цілі. NCNN FP16 на самому Pi так не звіряв; його різниця mAP до
FP32 на Pi: -0.03 п.п., CI містить нуль (нижче).

### Швидкість мережі на ноутбуці

Лише мережа, вхід 640, раунди по черзі (прогрів 30, 5 раундів по 200 викликів), прив'язка до різних фізичних ядер
(`results/bench_laptop_t*.json`). Розмах p50 між раундами не більший за 1.5 мс. Ноутбук у режимі енергозбереження
(турбо вимкнено, до 2.1 ГГц), тож важать відношення, а не мілісекунди. Таблиці швидкості мережі нижче - з різних
сесій (`bench_laptop_t*`, `bench_laptop_ortmodes_t*`, `bench_laptop_all_t4`): порівнювати варто відношення всередині
однієї таблиці, між сесіями той самий варіант відрізняється до 11 %.

| Варіант | 1 потік p50, мс | 4 потоки p50, мс | 4 потоки, час до PyTorch |
|---|---|---|---|
| PyTorch FP32 (baseline) | 162.2 | 74.2 | 1.00 |
| ONNX Runtime FP32 | 114.0 | 36.1 | 0.49 |
| ONNX Runtime INT8 (u8) | 88.8 | 43.9 | 0.59 |
| OpenVINO FP32 | 117.5 | 35.4 | 0.48 |
| OpenVINO INT8 (NNCF) | 69.7 | 21.5 | 0.29 |

OpenVINO INT8 у 3.5 раза швидший за baseline, але ціною recall дрібних цілей. INT8 в ONNX Runtime за рецептом
заняття 16 (лише згортки) на одному потоці швидший за свій FP32 (у 1.28 раза), а на чотирьох повільніший: FP32
прискорюється від потоків у 3.2 раза, INT8 лише у 2. Причина - SiLU у float між int8-згортками: у графі після
оптимізацій ONNX Runtime лишаються 88 Sigmoid і 88 Mul у float і сотні Q/DQ навколо них. Якщо квантувати й SiLU
(`scripts/quantize.py --ort-mode silu`), а потім ще Add і Concat (`--ort-mode full`), Q/DQ майже зникають
(`results/bench_laptop_ortmodes_t*.json`, `results/detp_int8_ort_*.json`, вузли графа - `results/ort_ops.json`):

| ONNX Runtime INT8 | що в int8 після оптимізацій | 1 потік p50, мс | 4 потоки p50, мс | різниця mAP, п.п. | різниця recall < 32, п.п. |
|---|---|---|---|---|---|
| FP32 | | 115.2 | 34.3 | | |
| лише згортки | 96 QLinearConv, Q/DQ 85 / 208 | 82.5 | 39.3 | -0.57 (-0.73...-0.43) | -0.41 (-0.61...-0.22) |
| + SiLU | + 87 QLinearSigmoid і QLinearMul, Q/DQ 32 / 61 | 65.5 | 28.1 | -0.53 (-0.70...-0.36) | -0.74 (-0.96...-0.52) |
| + Add і Concat | Q/DQ 23 / 17 | 59.8 | 26.3 | -0.58 (-0.72...-0.41) | -0.78 (-1.01...-0.56) |

Повне квантування дає ONNX Runtime 26.3 мс на чотирьох потоках, у 1.3 раза швидше за FP32, ціною 0.8 п.п. recall дрібних
цілей - утричі менше, ніж OpenVINO INT8 (2.3 п.п. за 21.5 мс). Це другий кандидат для плати поруч з OpenVINO.

NCNN на ноутбуці дає ту саму точність, що й PyTorch (різниця mAP і recall 0.00, `results/detp_fp32_ncnn.json`), але
на x86 він повільний: 73.7 мс на чотирьох потоках, як PyTorch (`results/bench_laptop_all_t4.json`). Його оптимізовано
під ARM, тож міряти його по-справжньому буду на Pi.

### Увесь кадр на ноутбуці

Детектор, ByteTrack і всі стадії кадру на всьому VID val, процес прив'язаний до чотирьох різних фізичних ядер, як у
Pi 5 (`results/track_e2e_*.json`). К/с - середнє по послідовностях (кадрів / тривалість послідовності).

| Варіант | HOTA | MOTA | IDF1 | кадр (з потоком читання - період циклу) p50 / p99, мс | к/с |
|---|---|---|---|---|---|
| PyTorch FP32, 4 потоки, читання в тому самому потоці (baseline) | 0.397 | 0.304 | 0.450 | 91.2 / 122.7 | 11.4 |
| ONNX Runtime INT8 (повне квантування), 4 потоки | 0.389 | 0.297 | 0.442 | 57.5 / 117.0 | 19.0 |
| ONNX Runtime INT8, 4 потоки + потік читання | 0.389 | 0.297 | 0.442 | 47.0 / 125.9 | 20.3 |
| ONNX Runtime INT8, 3 потоки + потік читання | 0.390 | 0.297 | 0.443 | 38.7 / 51.5 | 26.0 |
| OpenVINO INT8, 4 потоки + потік читання | 0.388 | 0.306 | 0.439 | 40.5 / 82.7 | 26.2 |
| OpenVINO INT8, 3 потоки + потік читання | 0.388 | 0.306 | 0.439 | 37.2 / 60.4 | 27.7 |

Уже на ноутбуці ціль виконано: уся система в 2.3-2.4 раза швидша за baseline ціною 0.7-0.9 п.п. HOTA. Найкорисніше
для плати - розклад потоків: на чотирьох ядрах 3 потоки мережі й окремий потік читання кращі за 4 + 1, бо інакше
вони заважають одне одному (інференс ONNX Runtime INT8 зростає з 26.7 до 41.6 мс). У Pi 5 теж чотири ядра, тож
на платі я взяв той самий розклад 3 + 1.

### Raspberry Pi 5

Плата: Raspberry Pi 5, 8 ГБ, Raspberry Pi OS 13 (trixie, 64 bit), Python 3.13, середовище з `requirements-rpi.txt`.
Блок живлення на 3 А. Кожен замір іде разом із температурою, частотою й прапорцями троттлінгу (`edgetrack/thermal.py`).
Перші заміри я зробив без охолодження, підсумкові - із зовнішнім кулером (нижче).

Швидкість мережі без охолодження, 4 потоки, раунди по черзі (прогрів 10, 3 раунди по 50 викликів, `results/bench_pi_nocooler_*.json`):

| Варіант | p50, мс | час до PyTorch |
|---|---|---|
| PyTorch FP32 (baseline) | 241.0 | 1.00 |
| ONNX Runtime FP32 | 137.8 | 0.57 |
| ONNX Runtime INT8 (повне квантування) | 72.9 | 0.30 |
| OpenVINO (на ARM рахує у FP16) | 77.8 | 0.32 |
| OpenVINO INT8 (NNCF) | 137.3 | 0.57 |
| NCNN (на ARM рахує у FP16) | 69.8 | 0.29 |

У цьому замірі плата нагрілася від 59 до 87 °C і скидала частоту з 2.4 до 1.5 ГГц, тож розмах раундів широкий, а
відношення між варіантами чесні, бо раунди йдуть по черзі. Окремий короткий замір NCNN, уже без троттлінгу (частота
весь час 2.4 ГГц, до 79 °C, `results/bench_pi_nocooler_ncnn_int8_t4.json`): NCNN 59.6 мс, NCNN INT8 66.5 мс,
ONNX Runtime INT8 66.0 мс, розмах раундів менший за 0.3 мс.

Із зовнішнім кулером (прогрів 20, 5 раундів по 100 викликів, `results/bench_pi_cooler_t4.json`, плата до
75 °C, частота весь час 2.4 ГГц, прапорців троттлінгу немає): PyTorch FP32 234.0 мс, ONNX Runtime FP32 122.2, ONNX Runtime
INT8 66.3, OpenVINO у FP16 60.9, OpenVINO INT8 108.1, NCNN у FP16 60.2 мс - у 3.9 раза швидше за baseline, розмах
медіан між раундами NCNN 0.2 мс. Попередній замір із настільним вентилятором (`results/bench_pi_fan_t4.json`) дав ті
самі медіани з різницею до 1.2 мс (до 0.6 %), хоча плата тоді доходила до 86 °C і скидала частоту до 1.5 ГГц.

Увесь кадр на всьому VID val з кулером (`results/track_pi_cooler_e2e_*.json`, частота весь час 2.4 ГГц): baseline
PyTorch FP32 на 4 потоках - 3.7 к/с, HOTA 0.396, IDF1 0.447, а NCNN FP16, 3 потоки мережі й окремий потік читання -
11.9 к/с, HOTA 0.397, IDF1 0.449, плата до 69 °C. Тобто вся система на Pi у 3.2 раза швидша за baseline без втрати
якості трекінгу. Розклад кадру за стадіями, справжня затримка кадру й бюджет затримки - у `docs/architecture.md`.

Затримка кадру - від початку читання кадру до виходу з ByteTrack. У baseline це 275 / 334 мс p50 / p99. NCNN FP16 на
4 потоках без потоку читання дає 99 / 171 мс при 10.7 к/с (`results/track_pi_e2e_ncnn_t4_pf0.json`, частота весь час
2.4 ГГц, HOTA та сама 0.397), тобто затримка у 2.8 раза менша. Потік читання з чергою додає к/с (11.8-11.9), але й
затримку: з чергою на 1 кадр у системі одночасно 3 кадри, і затримка 257 / 302 мс
(`results/track_pi_cooler_e2e_ncnn_t3_pf1.json`, закон Літтла - у `docs/architecture.md`). Тож черга годиться для
обробки файлів, а для живої камери - Latest(1) без запасу кадрів.

Що дав кожен крок (критерій треку 4 із заняття 17: к/с "кадр -> треки" при тих самих HOTA / IDF1, множник кожного
кроку; увесь VID val, кулер, частота весь час 2.4 ГГц):

| Крок | Що змінив | мережа в кадрі p50, мс | кадр p50 / p99, мс | затримка p50 / p99, мс | к/с | к/с до baseline | HOTA |
|---|---|---|---|---|---|---|---|
| 0. Baseline | PyTorch FP32, 4 потоки, один цикл | 232.6 | 275 / 334 | 275 / 334 | 3.7 | 1.0 x | 0.396 |
| 1. Рантайм | NCNN FP16, 4 потоки, один цикл | 59.1 | 99 / 171 | 99 / 171 | 10.7 | 2.9 x | 0.397 |
| 2. Конвеєр | + потік читання, 3 потоки мережі, черга на 1 кадр | 76.7 | 85 / 116 (період циклу) | 257 / 302 | 11.8 | 3.2 x | 0.397 |

Мережа в кадрі прискорилась у 3.9 раза, а кадр - лише у 2.8: читання й декодування JPEG (22 мс), letterbox (8 мс),
ByteTrack (4 мс) і NMS (1 мс) лишились як були (закон Амдала; у занятті 17 той самий ефект: engine у 4.7 раза, кадр у
1.4). Конвеєр додає ще 10 % к/с ціною затримки у 2.6 раза, тому для живої камери беру крок 1 (Latest(1), див. вище).
Після кроку 1 кадр на Pi - це мережа 60 %, читання JPEG 23 %, letterbox 8 %, ByteTrack 4 %, NMS 1 %
(`results/track_pi_e2e_ncnn_t4_pf0.json`). Звідси наступні кроки: камера замість файлів прибирає декодування JPEG (кадр
NV12 після ISP; у занятті 17 кадр з камери 71 мс проти 85 мс з JPEG); NMS-free голова виграє щонайбільше 1 мс і
втрачає recall < 32 px (0.381 -> 0.341, `results/det_heads.json`); мережа впирається в CPU, і далі допоможе лише
прискорювач (YOLO26n на Hailo-8 - 8.5 мс на чипі).

Точність на самому Pi, різниця до FP32 з 95 % CI парного бутстрепу (детекції рахує Pi, бутстреп - ноутбук,
`scripts/compare_det.py`, `results/detp_pi_*.json`):

| Варіант | mAP50-95 | різниця mAP, п.п. | recall < 32 px | різниця recall < 32, п.п. |
|---|---|---|---|---|
| NCNN, FP16 на ARM | 0.151 | -0.03 (-0.08...+0.02) | 0.380 | -0.09 (-0.20...+0.02) |
| OpenVINO, FP16 на ARM | 0.150 | -0.09 (-0.14...-0.04) | 0.381 | -0.01 (-0.10...+0.09) |
| ONNX Runtime INT8 | 0.145 | -0.61 (-0.78...-0.43) | 0.374 | -0.61 (-0.83...-0.37) |
| NCNN INT8, перцентиль 99.999 | 0.136 | -1.53 (-1.68...-1.33) | 0.372 | -0.86 (-1.09...-0.61) |
| NCNN INT8, KL | 0.063 | -8.78 (-9.32...-8.23) | 0.194 | -18.69 (-19.39...-17.87) |

Ті самі моделі NCNN INT8 на ноутбуці (x86) дають близькі числа: -1.41 і -8.76 п.п. mAP (`results/detp_int8_ncnn_*.json`).

На Pi 5 розклад інший, ніж на ноутбуці. Ядра Cortex-A76 мають швидку арифметику FP16, і NCNN та OpenVINO рахують у ній
за замовчуванням: це й прискорення, і майже нульова втрата точності (CI NCNN містить нуль). INT8 тут не дає виграшу над FP16: найшвидший
INT8 (ONNX Runtime, 66.3 мс) обганяє свій FP32 (122.2 мс) у 1.8 раза, але повільніший за NCNN FP16 (60.2 мс). NCNN INT8 (`scripts/quantize_ncnn.py`, інструменти ncnn 20261020) повільніший за FP16 на 12 % і гірший за точністю,
OpenVINO INT8 у 1.8 раза повільніший за свій FP16, а KL-калібрування NCNN ламає модель - як і в занятті 16, де KL теж
найгірший. Тому на платі лишаю NCNN у FP16: у замірі з кулером 60.2 мс на мережу проти 234.0 мс у PyTorch FP32 (у 3.9 раза
швидше), без втрати точності.

### YOLO26n чи YOLO11n

Обидві моделі донавчено тим самим рецептом (40 епох, Colab T4, `results/det_yolo11n_visdrone.json`,
`results/detp_fp32_y11.json`, `results/track_e2e_y11_fp32_pt_t4_pf0.json`):

| Модель | mAP50-95 (Ultralytics) | mAP50-95 пайплайна | recall < 32 px | HOTA | MOTA | IDF1 | IDSW | інференс PyTorch, 4 потоки |
|---|---|---|---|---|---|---|---|---|
| YOLO26n | 0.164 | 0.151 | 0.381 | 0.397 | 0.304 | 0.450 | 1127 | 60.8 мс |
| YOLO11n | 0.171 | 0.159 | 0.385 | 0.395 | 0.288 | 0.449 | 1210 | 62.9 мс |

За детекцією YOLO11n трохи краща: mAP пайплайна +0.76 п.п. (95 % CI від +0.42 до +1.16), recall < 32 px +0.42 п.п.
(CI від 0.00 до +0.76). За трекінгом ні: HOTA і IDF1 майже ті самі, MOTA нижча на 1.6 п.п., ID switch більше (це
один прогін без CI). Швидкість близька: мережа 62.9 проти 60.8 мс, увесь кадр 10.7 проти 11.4 к/с. Тому основною лишаю YOLO26n, яку використовують і заняття 15 та 17.

## Демо на Raspberry Pi 5

На Pi потрібні: клон репозиторію, ваги з релізу `v1.0` у `weights/` (як у розділі "Дані й ваги" нижче), для демо -
одна послідовність VID val (`data/visdrone/VisDrone2019-VID-val/sequences/uav0000086_00000_v`, можна скопіювати
`rsync` з ноутбука) і `ffmpeg` (`sudo apt install ffmpeg`). Замість теки кадрів `--source 0` бере USB-камеру.

```bash
# один раз: середовище (torch - лише CPU-збірка) і MediaMTX для arm64
python3 -m venv .venv
.venv/bin/pip install --no-cache-dir -r requirements-rpi.txt --extra-index-url https://download.pytorch.org/whl/cpu
mkdir -p third_party/mediamtx_arm64 && curl -sL https://github.com/bluenviron/mediamtx/releases/download/v1.21.4/mediamtx_v1.21.4_linux_arm64.tar.gz | tar xz -C third_party/mediamtx_arm64

# демо: MediaMTX і живий режим з NCNN FP16, потім відкрити http://<адреса Pi>:8889/edge/ у браузері
third_party/mediamtx_arm64/mediamtx configs/mediamtx.yml &
.venv/bin/python scripts/live.py --backend ncnn --model weights/yolo26n_visdrone_ncnn_model --threads 3 --mode async \
    --source data/visdrone/VisDrone2019-VID-val/sequences/uav0000086_00000_v --out rtsp --seconds 600
```

Без MediaMTX можна `--out mjpeg` і сторінка `http://<адреса Pi>:8080/`. Під час тривалих замірів на Pi варто
запускати `scripts/health_log.sh`: він раз на 5 с пише на карту температуру, частоту, прапорці троттлінгу й напругу.

## Обмеження й застереження

- Прискорення на Pi складається з двох частин: рантайм і точність (NCNN FP16 замість PyTorch FP32) та розклад потоків з
  окремим потоком читання. Внесок самого розкладу потоків я міряв лише на ноутбуці (ONNX Runtime INT8: 19.0 -> 26.0 к/с
  як середнє по послідовностях, 16.4 -> 24.6 к/с як усі кадри / сумарний час), на Pi окремо - ні.
- HOTA, MOTA й IDF1 - один прогін без довірчого інтервалу, тож різниці 0.1-0.2 п.п. між пристроями й рантаймами - у
  межах шуму, а не покращення.
- Метрики трекінгу - для режиму, де кожен кадр проходить детектор. Асинхронне демо (детектор близько 9 Гц, рамки між
  детекціями зсуваються за швидкістю треку) я метриками трекінгу не оцінював.
- recall < 32 px - у пікселях входу мережі 640, ціль знайдено, якщо є бокс того самого класу з IoU від 0.5 (не
  обов'язково один до одного). CI - парний бутстреп на 200 повторів.
- Протокол трекінгу: 5 класів VisDrone-MOT як один клас, тож числа напряму не порівнянні з офіційним VisDrone-MOT,
  а частоту кадрів VID val беру 30 к/с.
- mAP baseline на Pi окремо не міряв: це та сама модель у FP32, тож беру прогін з ноутбука. Точність NCNN, OpenVINO й
  ONNX Runtime INT8 міряв на самій Pi.

## Залізо

- Raspberry Pi 5 - цільовий пристрій.
- Ноутбук з Intel Core i7-1260P без NVIDIA GPU - розробка і другий вимірюваний пристрій (OpenVINO).
- Google Colab, T4 - лише навчання детектора.

## Структура

```
edgetrack/visdrone.py     кадри й розмітка VisDrone, DET val у форматі YOLO
edgetrack/pipeline.py     стадії кадру: letterbox, рантайм, декодування і NMS, ByteTrack, замір кожної стадії
edgetrack/stream.py       читання й letterbox кадрів в окремому потоці, справжня затримка кадру
edgetrack/mot_eval.py     HOTA / MOTA / IDF1 через TrackEval за протоколом VisDrone-MOT
edgetrack/det_metrics.py  mAP і recall за розміром для мого пайплайна, парний бутстреп за кадрами
edgetrack/live.py         живий режим: джерело Latest(1), асинхронний детектор, MJPEG / RTSP
edgetrack/thermal.py      температура, частота й троттлінг під час заміру
edgetrack/env.py          опис пристрою, версій і вибір різних фізичних ядер

scripts/check_eval.py     перевірка протоколу трекінгу: розмітка, подана як вихід трекера, дає 1.0
scripts/det_eval.py       mAP валідатора Ultralytics і recall за розміром цілі -> results/det_*.json
scripts/det_pipeline.py   mAP пайплайна і різниця до опорної моделі з 95 % CI -> results/detp_*.json
scripts/det_heads.py      single-label, multi-label і NMS-free на тому самому виході мережі -> results/det_heads.json
scripts/compare_det.py    різниця точності двох прогонів з CI (детекції з Pi, бутстреп на ноутбуці)
scripts/parity.py         збіг детекцій кожного рантайму з PyTorch (IoU >= 0.9) і прапорці експорту
scripts/quantize.py       INT8: ONNX Runtime (QDQ, активації u8) і OpenVINO (NNCF), калібрування на MDMT
scripts/quantize_ncnn.py  INT8 для NCNN (ncnn2table + ncnn2int8), ті самі кадри MDMT
scripts/count_ops.py      вузли графа ONNX Runtime після оптимізацій для кожного режиму INT8 -> results/ort_ops.json
scripts/check_runtimes.py чи працюють усі варіанти моделі на пристрої
scripts/bench.py          швидкість мережі раундами по черзі, прив'язка до фізичних ядер -> results/bench_*.json
scripts/track_eval.py     детектор + трекер на VID val: метрики трекінгу, час стадій і затримка -> results/track_*.json
scripts/summary.py        підсумкова таблиця -> results/summary.md і блок у README
scripts/live.py           живий режим: Latest(1), рамки треків, MJPEG або RTSP -> MediaMTX -> WebRTC
scripts/pi_final.sh       підсумкові заміри на Pi (швидкість мережі й увесь кадр)
scripts/health_log.sh     стан Pi раз на 5 с на карту (температура, частота, напруга)

colab/                    ноутбук донавчання детектора в Colab
configs/mediamtx.yml      MediaMTX: RTSP на вході, WebRTC для браузера
docs/                     архітектура й бюджет затримки, план і файл презентації
results/                  усі заміри в JSON, криві навчання (train_*.csv), лог здоров'я Pi
requirements.txt          залежності для ноутбука, requirements-rpi.txt - для Raspberry Pi 5
```

Детектор віддає сирий вихід (NMS поза графом), а декодування і NMS однакові для всіх рантаймів. PyTorch, ONNX Runtime і
OpenVINO дають практично ті самі треки: HOTA на VID val однакова до третього знака, а кількість перемикань ID
відрізняється на одиниці через дрібні відмінності арифметики рантаймів. Тож різниця між ними - у швидкості та точності
самої мережі.

Протокол трекінгу: цілі - 5 класів VisDrone-MOT (pedestrian, car, van, truck, bus) як один клас. Інші класи й цілі в
зонах ігнорування - відволікачі: бокс трекера, що збігся з ними або має центр у зоні ігнорування, не рахується ні як
TP, ні як FP.

## Встановлення

Ноутбук: потрібен Python 3.11 (не rc: torch 2.14 вимагає `sys.get_int_max_str_digits`).

```bash
git clone https://github.com/Zadorozhnyi/edge-tracking-rpi5.git && cd edge-tracking-rpi5
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Raspberry Pi 5 - розділ "Демо на Raspberry Pi 5" вище (`requirements-rpi.txt`, Python 3.13).

## Дані й ваги

Дані качаю скриптами репозиторію курсу (`UA_COMPUTER-VISION-ADVANCED`), потім даю посилання в `data/`:

```bash
# у репозиторії курсу
python tools/fetch_visdrone.py --dataset visdrone-vid --splits val    # VID val: 7 послідовностей
python tools/fetch_visdrone.py --dataset visdrone-det                 # DET val: 548 кадрів
python tools/fetch_mdmt.py                                            # MDMT: кадри для калібрування INT8
# у цьому репозиторії
mkdir -p data
ln -s <курс>/artifacts/visdrone data/visdrone
ln -s <курс>/artifacts/mdmt data/mdmt
# ваги й готові моделі з релізу v1.0
gh release download v1.0 --repo Zadorozhnyi/edge-tracking-rpi5 -p edge_tracking_weights_v1.0.zip
unzip edge_tracking_weights_v1.0.zip -d weights
# перевірка протоколу трекінгу на даних: розмітка, подана як вихід трекера, дає 1.0
.venv/bin/python scripts/check_eval.py
```

Інший корінь можна задати змінними `VISDRONE_ROOT` і `MDMT_ROOT`. Ваги, дані й проміжні моделі в git не йдуть.
Донавчені ваги й готові моделі (ONNX, INT8, NCNN) - у релізі `v1.0` цього репозиторію (без `gh` - архів зі сторінки
релізу). Ваги можна й донавчити заново ноутбуком `colab/` (40 епох, Colab T4, близько 1.6 години). ONNX і NCNN
`track_eval.py` експортує сам, якщо не задано `--model`. Для NCNN INT8 потрібні інструменти ncnn 20261020
(`ncnn2table`, `ncnn2int8`): тека з релізу ncnn у `third_party/ncnn/` або шлях у змінній `NCNN_TOOLS`.

## Відтворення результатів

Усі команди - з кореня репозиторію через `.venv/bin/python`. Кожен результат лягає в `results/`, таблиці README
зібрані з цих файлів.

| Що | Команда | Файл |
|---|---|---|
| перевірка протоколу трекінгу | `scripts/check_eval.py` | вивід: 1.0 |
| mAP валідатора Ultralytics | `scripts/det_eval.py --model weights/yolo26n_visdrone.pt` (і `--max-det 300`) | `det_yolo26n_visdrone*.json` |
| mAP пайплайна FP32 | `scripts/det_pipeline.py --backend pytorch --model weights/yolo26n_visdrone.pt --tag fp32` | `detp_fp32.json` |
| single- і multi-label NMS, NMS-free | `scripts/det_heads.py` | `det_heads.json` |
| збіг детекцій з PyTorch, прапорці експорту | `scripts/parity.py` | `parity_laptop.json`, `export_flags.json` |
| моделі INT8 | `scripts/quantize.py --ort-mode full`, `scripts/quantize_ncnn.py --method percentile` | `quant_*.json` |
| точність INT8 з CI | `scripts/det_pipeline.py --backend onnxruntime --model weights/yolo26n_visdrone.int8_ort_full.onnx --tag int8_ort_full --ref fp32` | `detp_int8_*.json` |
| вузли графа INT8 | `scripts/count_ops.py` | `ort_ops.json` |
| швидкість мережі | `scripts/bench.py --threads 4 --tag laptop_all_t4 fp32_pt=pytorch:weights/yolo26n_visdrone.pt ...` | `bench_*.json` |
| увесь кадр і трекінг | `scripts/track_eval.py --weights weights/yolo26n_visdrone.pt --backend onnxruntime --model weights/yolo26n_visdrone.int8_ort_full.onnx --threads 3 --prefetch 4 --pin 4 --tag e2e_int8_ort_full_t3_pf4` | `track_*.json` |
| точність на Pi | на Pi `scripts/det_pipeline.py --backend ncnn --model weights/yolo26n_visdrone_ncnn_model --tag pi_ncnn`, потім `runs/det_items/pi_ncnn.npz` на ноутбук і `scripts/compare_det.py --ref fp32 --test pi_ncnn` | `detp_pi_*.json` |
| підсумкові заміри на Pi | на Pi `scripts/pi_final.sh pi_cooler` | `bench_pi_cooler_t4.json`, `track_pi_cooler_*.json` |
| затримка кадру на Pi | на Pi `scripts/track_eval.py ... --backend ncnn --threads 3 --prefetch 1 --tag pi_cooler_e2e_ncnn_t3_pf1` | `track_pi_cooler_e2e_ncnn_t3_pf1.json` |
| живе демо | на Pi `scripts/live.py ... --mode async --out rtsp --seconds 120 --tag pi_demo_async` | `live_pi_demo_async.json` |
| підсумкова таблиця | `scripts/summary.py` | `summary.md` і блок у README |
