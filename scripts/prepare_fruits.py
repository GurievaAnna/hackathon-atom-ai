"""Подготовить экспорт Roboflow Fruits для обучения и локальной оценки."""

import argparse
import csv
import random
import re
import shutil
import sys
from collections import Counter
from datetime import datetime
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fruit_app.dataset import BACKGROUND_CITRUS


def separate_series(samples):
    shots = []
    groups = []
    for sample in samples:
        name = sample["image"].name.split(".rf.", 1)[0].lower()
        groups.append(("file:" + name, sample))
        video = re.match(r"(.+_(?:mp4|mov|avi))-\d+", name)
        if video:
            groups.append(("video:" + video[1], sample))
        match = re.match(r"pxl_(\d{8}_\d{6})", name)
        if match:
            shots.append((datetime.strptime(match[1], "%Y%m%d_%H%M%S"), sample))
    shots.sort(key=lambda shot: shot[0])
    previous, series = None, 0
    for taken_at, sample in shots:
        if previous is None or (taken_at - previous).total_seconds() > 180:
            series += 1
        groups.append((f"phone:{series}", sample))
        previous = taken_at
    excluded = set()
    priority = {"train": 0, "val": 1, "test": 2}
    for _, members in groupby(sorted(groups, key=lambda row: row[0]), key=lambda row: row[0]):
        items = [sample for _, sample in members]
        keep = max(priority[s["split"]] for s in items)
        excluded.update(s["image"] for s in items if priority[s["split"]] < keep)
    return [s for s in samples if s["image"] not in excluded]


def copy_photo(image, target, max_side):
    if max_side:
        with Image.open(image) as original:
            if max(original.size) > max_side:
                original.draft("RGB", (max_side, max_side))
                scaled = ImageOps.exif_transpose(original)
                scaled.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                scaled.convert("RGB").save(target, quality=95, subsampling=0)
                return
    shutil.copyfile(image, target)


def prepare(source, destination, max_side=None):
    source_names = yaml.safe_load((source / "data.yaml").read_text(encoding="utf-8-sig"))["names"]
    template = yaml.safe_load((ROOT / "data.example.yaml").read_text(encoding="utf-8"))
    names = list(template["names"].values())
    if isinstance(source_names, dict):
        source_names = [source_names[i] for i in range(len(source_names))]
    reference_names = names + list(BACKGROUND_CITRUS)
    remap = [reference_names.index(name) for name in source_names]
    samples = []
    for split, subset in (("train", "train"), ("valid", "val"), ("test", "test")):
        for image in sorted((source / split / "images").glob("*.jpg")):
            labels = source / split / "labels" / (image.stem + ".txt")
            rows, reference, counts = [], [], Counter()
            for line in labels.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                label, *coords = line.split()
                if len(coords) != 4 or not 0 <= int(label) < len(remap):
                    raise ValueError(f"Некорректная рамка в {labels}")
                target = remap[int(label)]
                row = " ".join([str(target), *coords])
                reference.append(row)
                if target < len(names):
                    rows.append(row)
                counts[source_names[int(label)]] += 1
            samples.append(dict(source=split, split=subset, image=image, labels=rows, reference=reference, counts=counts))
    samples = separate_series(samples)
    # Дополняем исходный valid снимками из train. Только обычные
    # одиночные классы, чтобы редкая нарезка оставалась в обучении.
    rng = random.Random(42)
    original_names = Counter(s["image"].name.split(".rf.", 1)[0].lower() for s in samples)
    for name in ("apple", "banana", "orange"):
        already = sum(s["counts"][name] for s in samples if s["split"] == "val")
        candidates = [s for s in samples if s["split"] == "train" and set(s["counts"]) == {name}
                      and s["image"].name.lower().startswith(name)
                      and not re.search(r"_(?:mp4|mov|avi)-\d+", s["image"].name, re.I)
                      and original_names[s["image"].name.split(".rf.", 1)[0].lower()] == 1]
        rng.shuffle(candidates)
        for sample in candidates:
            if already >= 20:
                break
            sample["split"] = "val"
            already += sample["counts"][name]
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        work = Path(temp) / "dataset"
        work.mkdir()
        with (work / "split.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["filename", "source_split", "training_split"])
            for s in samples:
                image, split = s["image"], s["split"]
                images, labels = work / "images" / split, work / "labels" / split
                images.mkdir(parents=True, exist_ok=True)
                labels.mkdir(parents=True, exist_ok=True)
                copy_photo(image, images / image.name, max_side)
                (labels / (image.stem + ".txt")).write_text(
                    "".join(row + "\n" for row in s["labels"]), encoding="utf-8")
                if split in ("val", "test"):
                    reference = work / "reference-labels" / split
                    reference.mkdir(parents=True, exist_ok=True)
                    (reference / (image.stem + ".txt")).write_text(
                        "".join(row + "\n" for row in s["reference"]), encoding="utf-8")
                writer.writerow([image.name, s["source"], split])
        template["test"] = "images/test"
        (work / "data.yaml").write_text(yaml.safe_dump(template, sort_keys=False), encoding="utf-8")
        work.rename(destination)
    for split in ("train", "val", "test"):
        part = [s for s in samples if s["split"] == split]
        kept = sum((s["counts"] for s in part), Counter())
        print(split, len(part), {name: kept[name] for name in names})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--max-side", type=int, help="Ограничить размер рабочей копии для экономии памяти")
    args = parser.parse_args()
    prepare(args.source, args.destination, args.max_side)
