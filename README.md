# YOLO для хакатона

Стартовая модель для object detection — `yolo26n.pt`, предобученная на COCO. На этом ноутбуке (Celeron N4100, Intel UHD 600, 8 ГБ ОЗУ) удобно готовить датасет и проверять пайплайн на нескольких изображениях. Основное дообучение запускаем на NVIDIA GPU, например в Colab. [Ultralytics YOLO Detect](https://docs.ultralytics.com/tasks/detect/) · [Доступность GPU в Colab](https://research.google.com/colaboratory/faq.html#resource-limits)

## Датасет

Поместите `data.example.yaml` в корень датасета как `data.yaml`. Замените `names` на реальные имена классов и сохраните соответствие между их индексами и ID в разметке. Если датасет уже экспортирован в YOLO, используйте его YAML и проверьте пути. [Формат Ultralytics YOLO](https://docs.ultralytics.com/datasets/detect/)

```text
dataset/
├── data.yaml
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

Для `images/train/frame.jpg` разметка лежит в `labels/train/frame.txt`. Каждая строка задаёт один объект в формате `class_id x_center y_center width height`. ID начинаются с `0`, координаты и размеры нормированы по ширине и высоте кадра. Для изображения без объектов файл `.txt` можно оставить пустым или опустить. Кадры одного видео или одной серии держите в одном сплите, чтобы близкие дубли не завышали результат валидации.

## Быстрая проверка на Windows

Из корня проекта в PowerShell. Для локальной проверки используем Python 3.14.4 x64 и `polars[rtcompat]`. Совместимая сборка Polars нужна для сохранения весов на Celeron N4100, у которого отсутствует AVX. [Документация Polars](https://docs.pola.rs/user-guide/installation/#legacy-cpu)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt 'polars[rtcompat]'
$yolo = '.\.venv\Scripts\yolo.exe'
$env:YOLO_CONFIG_DIR = (Get-Location).Path
$projectPath = Join-Path (Get-Location).Path 'runs\detect'
& $yolo detect train model=yolo26n.pt data=coco8.yaml epochs=1 imgsz=320 batch=2 device=cpu workers=0 plots=False "project=$projectPath" name=smoke-coco8
```

Первый запуск скачает веса и тестовый набор COCO8. Для проверки своей разметки так же запустите одну эпоху на небольшой отдельной копии датасета, передав абсолютный путь к её `data.yaml` вместо `coco8.yaml`. Включите в копию размеченные изображения для `train` и `val` и хотя бы один объект каждого класса, который проверяете. Посмотрите, сколько кадров и объектов загрузилось и какие предупреждения появились. [Установка CPU-сборки PyTorch](https://pytorch.org/get-started/locally/) · [Параметры обучения](https://docs.ultralytics.com/modes/train/)

## Дообучение в Colab

Готовый [ноутбук Colab](train-colab.ipynb) по умолчанию запускает одну эпоху YOLO26n на COCO8 и собирает веса с метриками в ZIP. Если T4 недоступна, тест можно провести в среде без ускорителя. Для хакатона выберите доступную NVIDIA GPU и укажите путь к своему `data.yaml` в первой ячейке с параметрами. [Доступность ускорителей Colab](https://research.google.com/colaboratory/faq.html#resource-limits)

Включите GPU в настройках среды. Загрузите в `/content` архив `dataset.zip` с `data.yaml`, `images/` и `labels/` в корне архива. В ячейках Colab выполните:

```python
!nvidia-smi
%pip install -q ultralytics==8.4.0
!unzip -q /content/dataset.zip -d /content/dataset
```

Сначала проверяем полный датасет одной эпохой. Она также даст замер для оценки времени основного запуска при тех же `imgsz` и `batch`.

```python
!yolo detect train model=yolo26n.pt data=/content/dataset/data.yaml epochs=1 imgsz=640 batch=8 device=0 workers=2 project=/content/runs name=smoke
```

Если разметка загрузилась и результат помещается в лимит времени, запускаем первый полноценный эксперимент с предобученных весов. При нехватке видеопамяти уменьшите `batch` до `4`.

```python
!yolo detect train model=yolo26n.pt data=/content/dataset/data.yaml epochs=30 imgsz=640 batch=8 device=0 workers=2 project=/content/runs name=baseline
```

Сохраните `weights/best.pt` и `results.csv` из каталога, который напечатает команда.

## Дообучение в Kaggle

Откройте [ноутбук](train-colab.ipynb) в Kaggle, выберите **Settings → Accelerator → GPU T4 ×2** и включите **Internet** для установки Ultralytics и скачивания стартовых весов. Подключите размеченный датасет через **Input** и укажите в `dataset_yaml` полный путь к его `data.yaml` из панели файлов. [Настройки Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)

1. Выполните `epochs = 1` с `validation_sizes = ()` и проверьте, сколько изображений и объектов загружено и сколько занимает эпоха.
2. Для первого полноценного эксперимента задайте `image_size = 640`, `batch_size = 8` и `validation_sizes = (640, 512)`. Начните с `epochs = 30` и подстройте число эпох под время, которое показала проверка.
3. Скачайте ZIP. В `validation.csv` будут mAP и время по стадиям для двух разрешений на одном `best.pt` и одном `val` с `batch=1`. Финальный замер повторите по регламенту хакатона. [Валидация Ultralytics](https://docs.ultralytics.com/modes/val/)

## Управление Colab из Windows через MCP

`colab_client.py` запускает официальный сервер Google и обновляет список команд после подключения браузера. Из PowerShell в корне проекта:

```powershell
.\.venv\Scripts\python.exe -m pip install --target .\.venv\colab-mcp-tools 'colab-mcp @ https://codeload.github.com/googlecolab/colab-mcp/zip/refs/tags/v1.0.2'
.\.venv\Scripts\python.exe colab_client.py --connect
```

Сервер откроет тестовый ноутбук Colab. Вкладка должна оставаться открытой, пока идут команды. Если Google запросит вход или подтверждение подключения, сделайте это во вкладке. Для обучения выберите GPU в настройках среды. [Colab MCP от Google](https://github.com/googlecolab/colab-mcp)

Чтобы сразу запустить проверку на COCO8 через MCP, используйте `.\.venv\Scripts\python.exe colab_client.py --notebook train-colab.ipynb`.

## Скорость и качество инференса

| Кандидат | Что проверяем |
| --- | --- |
| YOLO26n, 640 px | Стартовый вариант. |
| YOLO26n, 512 px | Те же веса. Проверяем, сколько времени экономит уменьшение входа и как меняется полнота по мелким объектам. |
| YOLO26s, 640 px | Отдельное дообучение. Проверяем, окупает ли прирост качества дополнительную задержку. |

На COCO при 640 px у `n` и `s` соответственно 40,1 и 47,8 mAP50–95 в режиме end-to-end. Ultralytics приводит 38,9 и 87,2 мс на CPU с ONNX и 1,7 и 2,5 мс на T4 с TensorRT. На нашем датасете измеряем обе метрики заново. [Замеры Ultralytics для YOLO26](https://github.com/ultralytics/ultralytics/blob/v8.4.0/docs/en/models/yolo26.md#performance-metrics)

Для `s` повторите запуск с тем же датасетом и числом эпох, заменив `model=yolo26n.pt` на `model=yolo26s.pt` и `name=baseline` на `name=small`. Затем проверьте три варианта на одном `val`. Если каталоги запусков получили числовой суффикс, подставьте пути из лога.

```python
!yolo detect val model=/content/runs/baseline/weights/best.pt data=/content/dataset/data.yaml imgsz=640 batch=1 device=0 rect=False plots=False
!yolo detect val model=/content/runs/baseline/weights/best.pt data=/content/dataset/data.yaml imgsz=512 batch=1 device=0 rect=False plots=False
!yolo detect val model=/content/runs/small/weights/best.pt data=/content/dataset/data.yaml imgsz=640 batch=1 device=0 rect=False plots=False
```

Запишите `mAP50–95` и задержки из строки `Speed` в мс на кадр. До получения регламента это ориентир. Для выбора модели повторите замер на устройстве и в формате организаторов с их размером батча и границами замера. Например, для разрешённого ONNX на CPU можно проверить `n` при 512 px так:

```python
!yolo export model=/content/runs/baseline/weights/best.pt format=onnx imgsz=512 batch=1 device=cpu
!yolo detect val model=/content/runs/baseline/weights/best.onnx data=/content/dataset/data.yaml imgsz=512 batch=1 device=cpu plots=False
```

Выбираем модель по итоговой формуле баллов, когда она станет известна. Если у двух вариантов близкая точность, берём тот, у которого ниже задержка на целевом устройстве.
