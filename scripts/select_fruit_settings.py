"""Выбрать размер и порог на val для обученных весов. Test здесь не используется."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fruit_app.dataset import annotations, photo_files
from fruit_app.detection import Config, Detector, decode_photo
from fruit_app.metrics import evaluate
from fruit_app.tools import write_json


def compare(dataset, config, sizes):
    images = dataset / "images" / "val"
    files = photo_files(images)
    options = []
    for size in sizes:
        detector = Detector(replace(config, size=size))
        detector.prepare()
        frames, times = [], []
        for path in files:
            with path.open("rb") as stream:
                image = decode_photo(stream)
            if not frames:
                detector.predict(image)
            start = perf_counter()
            predictions = detector.predict(image, confidence=.001)
            times.append((perf_counter() - start) * 1000)
            label = (dataset / "labels" / "val" / path.relative_to(images)).with_suffix(".txt")
            frames.append((annotations(label, *image.size), predictions))
        thresholds = []
        for threshold in (.05, .10, .15, .20, .25, .30, .35, .40, .50, .60):
            scores = evaluate(frames, threshold)
            thresholds.append({"confidence": threshold, "macro_F1": scores["macro_F1"],
                               "count_MAE": scores["count_MAE_total_per_photo"]})
        best = max(thresholds, key=lambda row: (row["macro_F1"], -row["count_MAE"]))
        options.append({"size": size, **best, "mAP50": scores["mAP50"], "mAP50:95": scores["mAP50:95"],
                        "ranking_median_ms": median(times), "thresholds": thresholds})
        print(size, best, flush=True)
    # При близком F1 и AP выбираем более быстрый вариант на этом устройстве.
    best_f1 = max(o["macro_F1"] for o in options)
    close = [o for o in options if o["macro_F1"] >= best_f1-.01]
    best_ap = max(o["mAP50:95"] for o in close)
    selected = min((o for o in close if o["mAP50:95"] >= best_ap-.02), key=lambda o: o["ranking_median_ms"])
    return {"photos": len(files), "sha256": detector.metadata["sha256"], "options": options,
            "selected": {"size": selected["size"], "confidence": selected["confidence"]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "detector.json")
    parser.add_argument("--sizes", nargs="+", type=int, default=[320, 512, 640])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = replace(Config.read(args.config), weights=args.weights.resolve(), sha256=None)
    report = compare(args.dataset, config, args.sizes)
    write_json(args.out, report)
    print(report["selected"])
