"""Оценка детекций по скорости, полноте, точности и количеству на кадр."""

from collections import Counter, defaultdict
from statistics import mean

from .dataset import BACKGROUND_CITRUS
from .detection import OFFICIAL


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union else 0


def match(ranked, truth, threshold):
    used = defaultdict(set)
    hits = []
    for frame, prediction in ranked:
        best, best_iou = None, threshold
        for idx, target in enumerate(truth[frame]):
            if idx in used[frame]:
                continue
            overlap = iou(prediction["bbox"], target["bbox"])
            if overlap >= best_iou:
                best, best_iou = idx, overlap
        hits.append(best is not None)
        if best is not None:
            used[frame].add(best)
    return hits


def average_precision(hits, n):
    if not n:
        return None
    points, tp = [], 0
    for rank, hit in enumerate(hits, 1):
        tp += hit
        points.append((tp / n, tp / rank))
    # Interpolated precision at the 101 recall levels used by COCO.
    precision = [0.] * 101
    level, best = 100, 0.
    for recall, value in reversed(points):
        while level >= 0 and level / 100 > recall:
            precision[level] = best
            level -= 1
        best = max(best, value)
    for idx in range(level+1):
        precision[idx] = best
    return mean(precision)


def evaluate(frames, confidence, classes=OFFICIAL):
    if not frames:
        raise ValueError("Пустая выборка.")
    per_class, ap50, aps, total_errors = {}, [], [], []
    confusion = Counter()
    for name in classes:
        truth = [[o for o in targets if o["class"] == name] for targets, _ in frames]
        total = sum(map(len, truth))
        ranked = sorted(((idx, obj) for idx, (_, predictions) in enumerate(frames)
                         for obj in predictions if obj["class"] == name),
                        key=lambda item: -item[1]["confidence"])
        hits = match(ranked, truth, 0.5)
        working = [hit for hit, (_, obj) in zip(hits, ranked) if obj["confidence"] >= confidence]
        tp = sum(working)
        p = tp / len(working) if working else 0
        r = tp / total if total else 0
        errors = [abs(sum(o["class"] == name and o["confidence"] >= confidence for o in pred) - len(target))
                  for target, (_, pred) in zip(truth, frames)]
        per_class[name] = {"ground_truth": total, "tp": tp, "fp": len(working)-tp, "fn": total-tp,
                           "precision": p, "recall": r, "f1": 2*p*r/(p+r) if p+r else 0,
                           "count_MAE": mean(errors)}
        if total:
            ap50.append(average_precision(hits, total))
            aps.append(ap50[-1])
            aps.extend(average_precision(match(ranked, truth, level/100), total)
                       for level in range(55, 96, 5))
    for targets, pred in frames:
        working = [o for o in pred if o["confidence"] >= confidence]
        total_errors.append(abs(sum(o["class"] in classes for o in working)
                                - sum(o["class"] in classes for o in targets)))
        for target in targets:
            if target["class"] not in BACKGROUND_CITRUS:
                continue
            candidates = [p for p in working if p["class"] in ("orange", "sliced orange")
                          and iou(p["bbox"], target["bbox"]) >= 0.5]
            if candidates:
                guess = max(candidates, key=lambda p: p["confidence"])["class"]
                confusion[f"{target['class']} -> {guess}"] += 1
    return {"photos": len(frames), "confidence": confidence, "matching_iou": 0.5,
            "mAP50": mean(ap50) if ap50 else None, "mAP50:95": mean(aps) if aps else None,
            "macro_F1": mean(c["f1"] for c in per_class.values()),
            "count_MAE_per_class": mean(c["count_MAE"] for c in per_class.values()),
            "count_MAE_total_per_photo": mean(total_errors), "classes": per_class,
            "citrus_misidentifications": dict(confusion)}
