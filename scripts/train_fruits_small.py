"""Дообучить YOLO26s на восьми классах Fruits v3."""

import argparse
import math
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer


class FruitTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        if weights is None:
            return model
        # Выходные слои COCO имеют 80 строк. Три класса совпадают по смыслу
        # и могут начать обучение с готовых весов даже при другой нумерации.
        original_ids = {name: i for i, name in weights.names.items()}
        shared = [(i, original_ids[name]) for i, name in self.data["names"].items() if name in original_ids]
        source, target = weights.model[-1], model.model[-1]
        with torch.no_grad():
            for head in ("cv3", "one2one_cv3"):
                for src, dst in zip(getattr(source, head), getattr(target, head), strict=True):
                    for target_id, source_id in shared:
                        dst[-1].weight[target_id].copy_(src[-1].weight[source_id])
                        dst[-1].bias[target_id].copy_(src[-1].bias[source_id])
        return model


def train_small(data, project, epochs=90):
    from tempfile import TemporaryDirectory

    data = Path(data).resolve(strict=True)
    spec = yaml.safe_load(data.read_text(encoding="utf-8-sig"))
    names = spec["names"]
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    expected = ["apple", "banana", "pear", "orange", "sliced orange", "sliced banana", "sliced apple", "sliced pear"]
    if names != expected:
        raise ValueError("Для обучения нужны восемь классов в порядке data.example.yaml.")
    spec["path"] = str((data.parent / spec.get("path", ".")).resolve())
    model = YOLO("yolo26s.pt")

    def epoch_done(trainer):
        metrics = {k: round(float(v), 4) for k, v in trainer.metrics.items() if k.startswith("metrics/")}
        print(f"FRUITS epoch {trainer.epoch + 1}/{trainer.epochs} {metrics}", flush=True)
        if any(not math.isfinite(float(value)) for value in trainer.metrics.values()):
            raise FloatingPointError("Non-finite validation metric or loss")

    model.add_callback("on_fit_epoch_end", epoch_done)
    with TemporaryDirectory() as local:
        config = Path(local) / "data.yaml"
        config.write_text(yaml.safe_dump(spec), encoding="utf-8")
        model.train(trainer=FruitTrainer, data=str(config), epochs=epochs, patience=20, imgsz=640,
                    batch=8, device=0, workers=2, seed=0, optimizer="AdamW", lr0=0.0005,
                    warmup_bias_lr=0.0, amp=False, lrf=0.05, cos_lr=True, mosaic=0.5, close_mosaic=10,
                    project=str(Path(project).resolve()), name="yolo26s-640", plots=False)
    return Path(model.trainer.save_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--epochs", type=int, default=90)
    args = parser.parse_args()
    train_small(args.data, args.project, args.epochs)
