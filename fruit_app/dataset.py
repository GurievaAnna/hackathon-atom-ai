"""Проверка собственной съёмки и чтение разметки YOLO."""

import hashlib
import math
from collections import Counter
from pathlib import Path

import yaml

from .detection import CLASSES, OFFICIAL, SUFFIXES, decode_photo


BACKGROUND_CITRUS = ("tangerine", "sliced tangerine", "lemon", "sliced lemon")


def photo_files(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Нет папки с фотографиями: {directory}")
    files = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES)
    if not files:
        raise ValueError(f"В папке нет JPEG или PNG: {directory}")
    return files


def annotations(path, width, height, names=CLASSES):
    if not path.is_file():
        raise ValueError(f"Отсутствует разметка {path}. Для подтверждённого фона сохраните пустой .txt.")
    objects = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            label, *coords = line.split()
            label = int(label)
            x, y, w, h = map(float, coords)
            if not (0 <= label < len(names) and w > 0 and h > 0 and
                    all(math.isfinite(v) for v in (x, y, w, h)) and
                    min(x-w/2, y-h/2) >= -0.0001 and max(x+w/2, y+h/2) <= 1.0001):
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"Некорректная рамка YOLO в {path}, строка {line_no}.") from exc
        box = [max(0, x-w/2)*width, max(0, y-h/2)*height,
               min(1, x+w/2)*width, min(1, y+h/2)*height]
        objects.append({"class": names[label], "bbox": box})
    return objects


def audit(root):
    root = Path(root)
    spec = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8-sig"))
    names = spec.get("names")
    if isinstance(names, dict):
        names = [names.get(i) for i in range(len(names))]
    if names != list(CLASSES):
        raise ValueError("Названия и индексы классов должны совпадать с data.example.yaml.")
    if spec.get("path") and (root / spec["path"]).resolve() != root.resolve():
        raise ValueError("Аудит ожидает data.yaml в проверяемом корне датасета.")
    summary, issues, seen = {}, [], {}
    for split, min_images, min_background, min_objects in (("train", 150, 30, 40), ("val", 50, 10, 15)):
        if Path(spec[split]) != Path("images") / split:
            raise ValueError(f"Для проверки ожидается {split}: images/{split} в data.yaml.")
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        files = photo_files(image_dir)
        used_labels, counts, positive = set(), Counter(), 0
        for path in files:
            label_path = label_dir / path.relative_to(image_dir).with_suffix(".txt")
            if label_path in used_labels:
                raise ValueError(f"Два изображения используют одну разметку {label_path}.")
            used_labels.add(label_path)
            with path.open("rb") as stream:
                image = decode_photo(stream)
            digest = hashlib.sha256(image.tobytes()).digest(), image.size
            if digest in seen:
                issues.append(f"Дубликат изображения: {seen[digest]} и {path}")
            else:
                seen[digest] = str(path)
            objects = annotations(label_path, *image.size)
            counts.update(obj["class"] for obj in objects)
            positive += any(obj["class"] in OFFICIAL for obj in objects)
        for orphan in sorted(set(label_dir.rglob("*.txt")) - used_labels):
            issues.append(f"Разметка без соответствующего фото: {orphan}")
        background = len(files) - positive
        summary[split] = {"photos": len(files), "positive": positive, "background": background,
                          "objects": {name: counts[name] for name in CLASSES}}
        if len(files) < min_images or background < min_background:
            issues.append(f"{split}: требуется минимум {min_images} фото, из них {min_background} без зачётных фруктов.")
        for name in OFFICIAL:
            if counts[name] < min_objects:
                issues.append(f"{split}: требуется минимум {min_objects} экземпляров {name}.")
    if sum(s["positive"] for s in summary.values()) < 160:
        issues.append("Для своей съёмки требуется минимум 160 фотографий с зачётными фруктами.")
    for name in OFFICIAL:
        if sum(s["objects"][name] for s in summary.values()) < 60:
            issues.append(f"Для своей съёмки требуется минимум 60 экземпляров {name}.")
    missing = {split: [name for name in CLASSES if not data["objects"][name]]
               for split, data in summary.items()}
    return {"splits": summary, "issues": issues, "classes_without_examples": missing}
