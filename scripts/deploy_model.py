"""Подготовить настройки и проверить веса внутри того же образа, что обслуживает сайт."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fruit_app.detection import Config, Detector


def prepare(directory, use_existing_hash):
    settings = json.loads((directory / "source.json").read_text(encoding="utf-8-sig"))
    weights = directory / "weights" / "best.pt"
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if use_existing_hash and settings.get("sha256") != digest:
        raise ValueError("SHA-256 весов отличается от выбранной конфигурации")
    settings.update(weights="weights/best.pt", sha256=digest, device="cpu")
    output = directory / "detector.json"
    output.write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    detector = Detector(Config.read(output))
    detector.prepare()
    (directory / "source.json").unlink()
    print(f"Модель проверена: {detector.metadata['mode']}, SHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify-hash", action="store_true")
    args = parser.parse_args()
    prepare(args.directory, args.verify_hash)
