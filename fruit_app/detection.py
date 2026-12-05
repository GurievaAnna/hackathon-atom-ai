import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, replace
from io import BytesIO
from pathlib import Path
from threading import Lock

from PIL import Image, ImageOps, UnidentifiedImageError


ROOT = Path(__file__).resolve().parents[1]
CLASSES = (
    "apple", "banana", "pear", "orange", "sliced orange", "sliced banana",
    "sliced apple", "sliced pear",
)
OFFICIAL = CLASSES[:4]
VISIBLE = CLASSES
RUSSIAN = dict(zip(VISIBLE, (
    "Яблоко", "Банан", "Груша", "Апельсин", "Очищенный / нарезанный апельсин",
    "Очищенный / нарезанный банан", "Очищенное / нарезанное яблоко", "Очищенная / нарезанная груша",
)))
DEMO_CLASSES = ("apple", "banana", "orange")
SUFFIXES = {".jpg", ".jpeg", ".png"}
DEFAULT_DUPLICATE_OVERLAP = 0.95


class InvalidPhoto(ValueError):
    pass


def decode_photo(stream):
    try:
        with Image.open(stream, formats=("JPEG", "PNG")) as source:
            if source.width * source.height > 32_000_000:
                raise InvalidPhoto("Слишком большое разрешение. Максимум 32 мегапикселя.")
            source.load()
            image = ImageOps.exif_transpose(source) if source.getexif().get(274) in range(2, 9) else source
            if image.mode in ("RGBA", "LA") or "transparency" in image.info:
                rgba = image if image.mode == "RGBA" else image.convert("RGBA")
                canvas = Image.new("RGB", image.size, "white")
                canvas.paste(rgba, mask=rgba)
                return canvas
            return image if image.mode == "RGB" else image.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidPhoto("Не удалось прочитать фото. Выберите исправный JPEG или PNG.") from exc


def preview_bytes(image):
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=92, exif=b"")
    return buf.getvalue()


@dataclass(frozen=True)
class Config:
    weights: Path
    size: int
    confidence: float
    iou: float
    max_det: int
    device: str
    sha256: str | None = None
    duplicate_overlap: float = DEFAULT_DUPLICATE_OVERLAP

    @classmethod
    def read(cls, path, demo=False):
        path = Path(path).resolve()
        values = json.loads(path.read_text(encoding="utf-8"))
        # Older configs specified intersection over union, a different scale.
        values.pop("duplicate_iou", None)
        values["weights"] = (path.parent / values["weights"]).resolve()
        conf = cls(**values)
        if not (0 < conf.confidence <= 1 and 0 < conf.iou <= 1 and 0 < conf.duplicate_overlap <= 1 and
                conf.size > 0 and conf.size % 32 == 0 and conf.max_det > 0):
            raise ValueError("Проверьте размер входа, пороги и max_det в конфигурации.")
        return replace(conf, weights=ROOT / "yolo26n.pt", sha256=None) if demo else conf


class ModelError(RuntimeError):
    pass


class Detector:
    def __init__(self, config, demo=False):
        self.config = config
        self.demo = demo
        self._model = None
        self._lock = Lock()
        self.metadata = {}

    def _load(self):
        if self._model is not None:
            return
        cfg = self.config
        if not cfg.weights.is_file():
            raise ModelError(f"Файл весов {cfg.weights.name} отсутствует. Проверьте конфигурацию сервера.")
        with cfg.weights.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if cfg.sha256 and digest != cfg.sha256:
            raise ModelError("Контрольная сумма весов отличается от зафиксированной.")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "instance"))
        from ultralytics import YOLO, __version__

        model = YOLO(str(cfg.weights))
        names = tuple(model.names[i] for i in range(len(model.names)))
        if model.task != "detect" or (not self.demo and names != CLASSES):
            raise ModelError("Для основного режима нужны веса детекции с 8 классами из data.example.yaml.")
        if self.demo and not all(name in names for name in DEMO_CLASSES):
            raise ModelError("Для демонстрации нужны исходные веса YOLO26n COCO.")
        self.metadata = {**asdict(cfg), "weights": cfg.weights.name, "sha256": digest,
                         "mode": "demo-coco" if self.demo else "fruit-8", "ultralytics": __version__}
        self._model = model

    def prepare(self):
        with self._lock:
            self._load()

    def predict(self, image, *, confidence=None):
        cfg = self.config
        with self._lock:
            self._load()
            threshold = cfg.confidence if confidence is None else confidence
            source = image
            # Большой снимок иначе несколько раз копируется целиком в загрузчике YOLO.
            longest = max(image.size)
            if longest > 2 * cfg.size:
                ratio = 2 * cfg.size / longest
                size = tuple(max(1, round(side * ratio)) for side in image.size)
                source = image.resize(size, Image.Resampling.BILINEAR, reducing_gap=2)
            result = self._model.predict(source, imgsz=cfg.size, conf=threshold, iou=cfg.iou,
                                         device=cfg.device, max_det=cfg.max_det, rect=False,
                                         batch=1, verbose=False, save=False)[0]
            rows = result.boxes.data.cpu().tolist()
        scale_x, scale_y = image.width / source.width, image.height / source.height
        objects = []
        for x1, y1, x2, y2, score, label in rows:
            name = result.names[int(label)]
            if name not in CLASSES or (self.demo and name not in DEMO_CLASSES):
                continue
            if not all(map(math.isfinite, (x1, y1, x2, y2, score))):
                continue
            box = [max(0., x1 * scale_x), max(0., y1 * scale_y),
                   min(image.width, x2 * scale_x), min(image.height, y2 * scale_y)]
            if box[2] > box[0] and box[3] > box[1]:
                objects.append({"class": name, "confidence": score, "bbox": box})
        return suppress_duplicates(objects, cfg.duplicate_overlap)


def box_area(box):
    return max(0., box[2] - box[0]) * max(0., box[3] - box[1])


def intersection_area(a, b):
    width = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


def iou(a, b):
    overlap = intersection_area(a, b)
    return overlap / (box_area(a) + box_area(b) - overlap) if overlap else 0.


def smaller_box_overlap(a, b):
    overlap = intersection_area(a, b)
    return overlap / min(box_area(a), box_area(b)) if overlap else 0.


def suppress_duplicates(objects, threshold):
    kept = []
    for obj in sorted(objects, key=lambda item: item["confidence"], reverse=True):
        if all(smaller_box_overlap(obj["bbox"], other["bbox"]) < threshold for other in kept):
            kept.append(obj)
    return kept


def selection(objects, allowed=VISIBLE):
    counts = dict.fromkeys(allowed, 0)
    selected = []
    for obj in objects:
        if obj["class"] in counts:
            counts[obj["class"]] += 1
            selected.append(obj)
    return selected, counts
