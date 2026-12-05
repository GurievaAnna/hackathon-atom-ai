"""Проверка данных, выбор рабочей точки и пакетный прогон."""

import argparse
import json
import os
import platform
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from .dataset import BACKGROUND_CITRUS, annotations, audit, photo_files
from .detection import CLASSES, OFFICIAL, ROOT, Config, Detector, ModelError, decode_photo, selection
from .metrics import evaluate


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temp = Path(file.name)
            json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def run_folder(detector, images, labels=None, *, reference_citrus=False):
    files = photo_files(images)
    detector.prepare()
    frames, records, times = [], [], []
    label_names = CLASSES + BACKGROUND_CITRUS if reference_citrus else CLASSES
    for path in files:
        relative = path.relative_to(images)
        with path.open("rb") as stream:
            image = decode_photo(stream)
        if not times:
            detector.predict(image)  # Прогрев модели до замера.
        start = perf_counter()
        predictions = detector.predict(image)
        times.append((perf_counter() - start) * 1000)
        objects, counts = selection(predictions, OFFICIAL)
        records.append({"file": relative.as_posix(), "width": image.width, "height": image.height,
                        "counts": counts, "objects": [{**obj, "class_id": OFFICIAL.index(obj["class"])+1}
                                                      for obj in objects]})
        if labels is not None:
            targets = annotations((labels / relative).with_suffix(".txt"), *image.size, label_names)
            # AP требует ранжированного списка, а рабочие метрики требуют точного выхода приложения.
            low = min(0.001, detector.config.confidence)
            ranked = detector.predict(image, confidence=low)
            threshold = detector.config.confidence
            frames.append((targets, predictions + [o for o in ranked if o["confidence"] < threshold]))
    import torch

    device = detector.config.device
    hardware = (torch.cuda.get_device_name(torch.device(device) if str(device).startswith("cuda") else int(device))
                if str(device).startswith("cuda") or str(device).isdigit() else platform.processor() or platform.machine())
    report = {"model": detector.metadata, "speed": {"hardware": hardware, "device": device,
              "platform": platform.platform(), "torch": str(torch.__version__), "threads": torch.get_num_threads(),
              "batch": 1, "photos": len(times), "mean_ms": mean(times), "median_ms": median(times),
              "scope": "Ориентированный RGB в памяти → объекты на CPU, после одного прогрева. Без чтения и сети."}}
    if frames:
        report["metrics"] = evaluate(frames, detector.config.confidence)
        report["all_eight"] = evaluate(frames, detector.config.confidence, classes=CLASSES)
        if reference_citrus:
            negatives = [p for t, p in frames if t and all(o["class"] in BACKGROUND_CITRUS for o in t)]
            report["citrus_only"] = {
                "photos": len(negatives),
                "photos_with_detections": sum(any(o["class"] in CLASSES and o["confidence"] >= detector.config.confidence
                                                  for o in preds) for preds in negatives),
            }
    else:
        report["images"] = records
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check = commands.add_parser("audit", help="Проверить минимум собственной съёмки")
    check.add_argument("dataset", type=Path)
    check.add_argument("--out", type=Path, default=Path("reports/dataset.json"))
    for name in ("batch", "evaluate", "freeze"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, default=ROOT / "detector.json")
        command.add_argument("--out", type=Path, required=True)
        if name != "freeze":
            command.add_argument("images", type=Path)
        if name == "evaluate":
            command.add_argument("labels", type=Path)
            command.add_argument("--reference-citrus", action="store_true",
                                 help="Эталон Fruits v3 с диагностическими ID 8–11 в каноническом порядке")
            command.add_argument("--size", type=int, choices=(512, 640))
            command.add_argument("--confidence", type=float)
    args = parser.parse_args(argv)
    try:
        if args.action == "audit":
            report = audit(args.dataset)
            write_json(args.out, report)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return int(bool(report["issues"]))
        config = Config.read(args.config)
        if args.action == "evaluate":
            if args.size:
                config = replace(config, size=args.size)
            if args.confidence is not None:
                if not 0 < args.confidence <= 1:
                    parser.error("Порог должен быть в диапазоне (0, 1].")
                config = replace(config, confidence=args.confidence)
        detector = Detector(config)
        if args.action == "freeze":
            if args.config.resolve() == args.out.resolve():
                parser.error("Укажите отдельный выходной файл для зафиксированных настроек.")
            detector.prepare()
            try:
                weights = os.path.relpath(config.weights, args.out.parent.resolve())
            except ValueError:  # Windows, разные диски.
                weights = str(config.weights)
            report = {**asdict(config), "weights": Path(weights).as_posix(), "sha256": detector.metadata["sha256"]}
        else:
            report = run_folder(detector, args.images, getattr(args, "labels", None),
                                reference_citrus=getattr(args, "reference_citrus", False))
        write_json(args.out, report)
        print(args.out.resolve())
        return 0
    except (OSError, ValueError, ModelError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
