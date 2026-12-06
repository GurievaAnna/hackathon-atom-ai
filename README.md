# Плодомер

Веб-приложение находит и считает фрукты на фотографии. **YOLO26s** обрабатывает снимок на сервере, браузер показывает рамки и результат. Сдаваемая версия зафиксирована тегом **`v0.3.2-submission`**. [Снимок репозитория по тегу](https://github.com/GurievaAnna/hackathon-atom-ai/tree/v0.3.2-submission) · [Презентация для защиты](docs/defense.pptx) · [Пример результата](docs/banana-result.json) · [Метрики финальной модели](reports/fruits-v3-8s/test.json)

## 1. Идея и пользователь

Пользователь хочет узнать, какие фрукты лежат на столе и сколько их. Он выбирает JPEG или PNG, перетаскивает фото в окно или вставляет его через **Ctrl+V / ⌘V**, затем нажимает **Распознать**. Сайт показывает название и уверенность у каждой рамки, количество по классам и суммарный диапазон КБЖУ. Сцена автоматически сохраняется в истории этого браузера. Одну запись или всю историю можно скачать в JSON.

## 2. Установка и запуск

**Linux-сервер.** Нужны Bash, curl, tar, flock и доступ к Docker Engine. Контейнер использует Debian Bookworm, Python 3.12, CPU-сборку PyTorch 2.11.0, torchvision 0.26.0, Ultralytics 8.4.0, Flask 3.1.3 и Waitress 3.0.2. Установщик скачивает исходники и обученные веса тега, сверяет SHA-256 и запускает приложение. [Dockerfile](Dockerfile) · [Зависимости приложения](requirements.txt)

```bash
curl -fsSLo deploy.sh https://raw.githubusercontent.com/GurievaAnna/hackathon-atom-ai/v0.3.2-submission/deploy.sh && bash deploy.sh
```

Откройте `http://IP_СЕРВЕРА:8000`. Для другого порта выполните `PLODOMER_PORT=8080 bash deploy.sh`. Чтобы заменить веса, выполните `bash deploy.sh weights /путь/best.pt /путь/detector.json`. Установщик проверяет SHA-256 и восемь классов, затем перезапускает контейнер. Вернуть модель для сдачи можно командой `bash deploy.sh weights v0.3.2-submission`. История хранится в томе `plodomer-scenes`.

**Windows, PowerShell.** На компьютере команды проверены Python 3.14.4 x64, PyTorch 2.15.0+cpu и torchvision 0.29.2+cpu. Установите Git и Python, выполните команды ниже и откройте `http://127.0.0.1:8000`. Последующие команды с `python` предполагают активированное окружение проекта. В PowerShell вместо активации можно указывать `.\.venv\Scripts\python.exe`.

```powershell
git clone --branch v0.3.2-submission --depth 1 https://github.com/GurievaAnna/hackathon-atom-ai.git plodomer
cd plodomer
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m fruit_app
```

## 3. Структура проекта

| Путь | Назначение |
| --- | --- |
| [fruit_app/web.py](fruit_app/web.py), [templates](fruit_app/templates), [static](fruit_app/static) | Flask, загрузка, страницы результата и истории, экспорт. |
| [detection.py](fruit_app/detection.py), [nutrition.py](fruit_app/nutrition.py) | Подготовка фото, инференс, фильтрация рамок и расчёт диапазонов КБЖУ. |
| [detector.json](detector.json), [weights/best.pt](weights/best.pt) | Рабочие настройки сервера и пакетного прогона, контрольная сумма и финальные веса. |
| `instance/scenes.sqlite3` | SQLite создаётся при запуске. Хранит фото, время, объекты, счётчики и настройки для каждой браузерной истории. |
| [scripts](scripts), [data.example.yaml](data.example.yaml) | Подготовка экспорта, обучение, выбор параметров и порядок классов. |
| [tools.py](fruit_app/tools.py), [dataset.py](fruit_app/dataset.py), [metrics.py](fruit_app/metrics.py) | Командная строка для пакетного прогона, чтение разметки, аудит и оценка. |
| [tests](tests), [reports](reports/fruits-v3-8s), [docs](docs) | Автоматические тесты, журналы и результаты, примеры и презентация. |

## 4. Данные

Экспорт **Fruits detectiion v3** из Roboflow содержит 849 снимков с YOLO-разметкой. На диске команды фотографии разделены по происхождению и исходным выборкам. В папке **«Собственные»** 101 фото (65 train, 22 valid, 14 test), в **«Фото с Roboflow, Google и Kaggle»** — 747 (505, 80, 162). Снимки сопоставлены с экспортом по имени и MD5. Для одного тестового кадра источник по папкам Диска установить не удалось. Команда снимала одним телефоном в том числе улицы, машины, провода и жёлтые батончики — это примеры фона. [Группы фотографий на Яндекс Диске](https://disk.yandex.ru/d/Ua3zyrSSZ9-blw) · [Экспорт с разметкой (CC BY 4.0)](https://app.roboflow.com/s-workspace-lc3ry/fruits-detectiion/3) · [Сверка источников](reports/fruits-v3-8s/sources.json)

Из 101 собственного фото на 27 есть целые целевые фрукты, 74 кадра пустые. В исходной собственной разметке 42 яблока, 6 бананов, 84 апельсина и 0 груш. Условия требуют 200 собственных фото, снятых во время хакатона, включая 160 положительных и по 60 вхождений каждого класса. Подтверждённая собственная часть ниже этих минимумов. Дата съёмки всех 101 фото во время хакатона не подтверждена.

Рабочее разбиение сохраняет тест при пересечении имён, видео и серий телефонных кадров. Исключён 81 снимок из пересекающихся серий, ещё 12 кадров перенесены из train в val для представления целых фруктов. Изображения и метки хранятся локально. В таблице «фон» означает отсутствие рамок всех восьми целевых классов.

| Рабочая выборка | Всего фото | Собственные | Внешние | Источник не установлен | Фон |
| --- | ---: | ---: | ---: | ---: | ---: |
| Обучение | 492 | 17 | 475 | 0 | 136 |
| Валидация | 99 | 12 | 87 | 0 | 39 |
| Тест | 177 | 14 | 162 | 1 | 62 |

Каждая строка метки YOLO задаёт `class_id x_center y_center width height`, координаты нормированы к размерам фото. Классы 0–3 — целые яблоко, банан, груша, апельсин. Классы 4–7 — очищенные или нарезанные апельсин, банан, яблоко, груша. Лимоны и мандарины служат фоном. Их исходные рамки сохранены для диагностики ошибок. Все 17 собственных фото, вошедших в обучение после разделения серий, фоновые. [Схема классов](data.example.yaml)

**Как получить данные.** Для просмотра снимков откройте ссылку на Яндекс Диск выше, выберите нужную группу и нажмите **Скачать**. Для обучения и оценки откройте версию 3 проекта Roboflow, выберите **Download Dataset / Export Dataset → YOLO26 → ZIP** и распакуйте архив в `datasets/Fruits detectiion.v3i.yolo26`. В этом каталоге должны лежать `data.yaml` и папки `train`, `valid`, `test`, каждая с `images` и `labels`. Скрипт создаёт новую выходную папку, включая `split.csv`, восемь классов для обучения и `reference-labels` для оценки. Установщику сайта нужны только веса из тега. [Размеченный экспорт](https://app.roboflow.com/s-workspace-lc3ry/fruits-detectiion/3)

```bash
python scripts/prepare_fruits.py "datasets/Fruits detectiion.v3i.yolo26" datasets/fruits-v3-8 --max-side 640
```

## 5. Модель и обучение

YOLO26s дообучена из `yolo26s.pt` Ultralytics, предобученной на COCO. Для яблока, банана и апельсина перенесены соответствующие строки классификационной головы. На одной Tesla T4 в Kaggle выполнено 90 эпох за 46,3 мин. Параметры запуска — вход 640 px, batch 8, AdamW, начальный шаг 0,0005, seed 0, FP32. Лучшая **83-я эпоха** дала 62,05% mAP50:95 на валидации по восьми классам при 640 px. [Журнал всех эпох](reports/fruits-v3-8s/epochs-kaggle.csv) · [Параметры обучения](reports/fruits-v3-8s/kaggle-args.yaml) · [Ноутбук фактического запуска](scripts/train-kaggle.ipynb)

Для повторного обучения на подготовленных восьмиклассовых данных нужен PyTorch с CUDA и доступ к стартовым весам. Итоговый файл появится в `runs/fruit-small/yolo26s-640/weights/best.pt`. Рабочий режим выбран на 99 валидационных фото. Модель использует вход 512 px и порог уверенности 0,20. Когда пересечение рамок занимает хотя бы 95% площади меньшей рамки, приложение сохраняет рамку с большей уверенностью. [Выбор рабочей точки](reports/fruits-v3-8s/settings-kaggle.json) · [Контрольная сумма весов](detector.json)

```bash
python scripts/train_fruits_small.py datasets/fruits-v3-8/data.yaml --project runs/fruit-small --epochs 90
```

## 6. Проверка качества

В зачёте четыре класса целых фруктов. Для Precision, Recall и F1 совпадение с эталоном определяется при IoU ≥ 0,50 и уверенности ≥ 0,20. Macro F1 — среднее четырёх поклассовых F1. MAE — среднее по фото абсолютное расхождение общего числа зачётных объектов. mAP50:95 усредняет AP по порогам IoU от 0,50 до 0,95 с шагом 0,05.

**Собственная съёмка команды.** В тесте 14 фотографий из папки «Собственные/test». На них размечены 5 яблок, 1 банан и 11 апельсинов, 10 кадров фоновые. Груш в эталоне нет. В реализации mAP усредняется по трём представленным классам, а Macro F1 включает все четыре (для груши F1 = 0). [Список 14 кадров](reports/fruits-v3-8s/own-test.txt) · [Полный отчёт](reports/fruits-v3-8s/own-test.json)

| Фото | mAP50 | mAP50:95 | Macro F1 | MAE, объектов/фото |
| ---: | ---: | ---: | ---: | ---: |
| 14 | 53,47% | 45,63% | 35,71% | 0,929 |

| Класс | Экземпляры | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Яблоко | 5 | 0% | 0% | 0% |
| Банан | 1 | 100% | 100% | 100% |
| Груша | 0 | 0% | — | 0% |
| Апельсин | 11 | 100% | 27,27% | 42,86% |

**Полный тест проекта.** На 177 отложенных фото Fruits v3 (включая эти 14) размечены 404 целых фрукта. Получены **mAP50 75,01%, mAP50:95 57,32%, Macro F1 72,78%, MAE 0,887**. На Tesla T4 при 512 px и batch 1 валидатор Ultralytics измерил в среднем 10,5 мс на подготовку, инференс и постобработку одного фото. Сетевая передача и сохранение в SQLite в этот замер не входят. [Отчёт по 177 фото](reports/fruits-v3-8s/test.json) · [Замеры T4 по стадиям](reports/fruits-v3-8s/kaggle-validation.csv)

| Класс | Экземпляры | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Яблоко | 58 | 85,19% | 79,31% | 82,14% |
| Банан | 45 | 79,07% | 75,56% | 77,27% |
| Груша | 249 | 95,24% | 80,32% | 87,15% |
| Апельсин | 52 | 32,46% | 71,15% | 44,58% |

**Набор организаторов.** По указанию в метаданных `to_test.rar` качество оценено на 287 оригинальных фотографиях с 492 размеченными фруктами. Использованы веса и настройки тега `v0.3.2-submission` с порогом уверенности 0,20. [Отчёт по оригиналам](reports/organizer-v0.3.2-submission/metrics-original-287.json) · [Отчёт по всему архиву с 80 аугментированными копиями](reports/organizer-v0.3.2-submission/metrics-all-367.json) · [Предсказания для 367 фото](reports/organizer-v0.3.2-submission/predictions-367.json)

| Фото | mAP50 | mAP50:95 | Macro F1 | MAE, фруктов/фото |
| ---: | ---: | ---: | ---: | ---: |
| 287 | 62,65% | 45,62% | 61,41% | 0,606 |

| Класс на оригиналах | Экземпляры | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Яблоко | 132 | 85,90% | 50,76% | 63,81% |
| Банан | 123 | 77,60% | 78,86% | 78,23% |
| Груша | 135 | 51,44% | 79,26% | 62,39% |
| Апельсин | 102 | 93,10% | 26,47% | 41,22% |

Для повторения проверки собственной съёмки скопируйте только имена из опубликованного списка в новую папку. Ниже команды для PowerShell из корня проекта.

```powershell
New-Item -ItemType Directory -Force -Path datasets/own-test/images,datasets/own-test/labels | Out-Null
Get-Content reports/fruits-v3-8s/own-test.txt | ForEach-Object {
    Copy-Item -LiteralPath "datasets/fruits-v3-8/images/test/$_" -Destination datasets/own-test/images
    $label = [IO.Path]::ChangeExtension($_, '.txt')
    Copy-Item -LiteralPath "datasets/fruits-v3-8/reference-labels/test/$label" -Destination datasets/own-test/labels
}
python -m fruit_app.tools evaluate datasets/own-test/images datasets/own-test/labels --reference-citrus --out reports/own-recheck.json
python -m fruit_app.tools evaluate datasets/fruits-v3-8/images/test datasets/fruits-v3-8/reference-labels/test --reference-citrus --out reports/test-recheck.json
```

Для повторения прогона организаторов распакуйте `to_test.rar`. Из `to_test/annotations.json` перенесите рамки COCO в `to_test/labels/<имя фото>.txt` в формате YOLO. Для рамки `[x, y, w, h]` на фото ширины `W` и высоты `H` строка содержит `category_id-1 (x+w/2)/W (y+h/2)/H w/W h/H`. Индексы 0–3 соответствуют яблоку, банану, груше и апельсину. Скопируйте фото без поля `parent_image_id` в `original/images`, а соответствующие метки — в `original/labels`. Из корня версии `v0.3.2-submission` выполните команды:

```bash
python -m fruit_app.tools evaluate original/images original/labels --out reports/recheck-original.json
python -m fruit_app.tools batch to_test/images --out reports/recheck-predictions.json
python -m fruit_app.tools evaluate to_test/images to_test/labels --out reports/recheck-all.json
```

## 7. Тесты и проверки

```bash
python -m unittest discover -s tests -v
python -m fruit_app.tools audit datasets/fruits-v3-8 --out reports/audit-recheck.json
```

**16 из 16 тестов прошли.** Проверяются JPEG/PNG и EXIF, порог перекрытия 95%, соседние фрукты, пустые сцены, КБЖУ, сохранение и изоляция историй, экспорт, чтение разметки и расчёт метрик. Аудит общего train/val завершился без замечаний и охватывает как собственные, так и внешние кадры. В Chrome проверены вставка из буфера, распознавание, повторное открытие сцены и вёрстка шириной 390 и 1360 px. [Тесты](tests/test_fruit.py) · [Результат аудита](reports/fruits-v3-8s/dataset-audit.json)

## 8. Демонстрация и ограничения

Загрузите пример JPEG и нажмите **Распознать**. Финальная модель выделяет один банан с уверенностью 89,1% и показывает 90–121 ккал. Откройте **Историю**, выберите снимок и скачайте JSON. [Фото](docs/banana.jpg) · [Данные этого результата](docs/banana-result.json) · [Экран загрузки](docs/upload.png) · [Презентация](docs/defense.pptx)

![Результат распознавания одного банана и диапазон КБЖУ всего фото](docs/detection.png)

На полном тесте модель нашла 37 из 52 апельсинов и поставила 77 ложных рамок этого класса. Основной источник путаницы — мандарины. На собственной выборке модель пропустила все пять яблок. КБЖУ оценивается по типичной съедобной массе каждого найденного объекта. Для целого очищенного плода применяется порция кусочка, поэтому оценка может быть занижена.

## 9. Участники и источники

| Участник | Личный вклад |
| --- | --- |
| Пётр Крупинский | Собрал датасет, разметил фотографии, создал сайт и подготовил презентацию. |
| Анна Гурьева | Дообучила модель YOLO26s, оформила сайт, протестировала приложение и код. |

Для модели использованы COCO-веса Ultralytics. Группа внешних фотографий собрана из Roboflow, Google и Kaggle. Состав и массы порций взяты из USDA FoodData Central (SR Legacy), доли плода для кусочков — допущение проекта. Автор демонстрационной фотографии — Renee Comet, National Cancer Institute (public domain). [Исходные веса YOLO26s](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt) · [Источники фото](https://disk.yandex.ru/d/Ua3zyrSSZ9-blw) · [USDA](https://fdc.nal.usda.gov/download-datasets/) · [Демонстрационное фото](https://commons.wikimedia.org/wiki/File:Banana_(1).jpg)
