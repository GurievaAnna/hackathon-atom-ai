import io
import json
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

from PIL import Image

import yaml

from fruit_app.dataset import BACKGROUND_CITRUS, annotations, audit
from fruit_app.detection import (CLASSES, DEFAULT_DUPLICATE_OVERLAP, OFFICIAL, ROOT, VISIBLE,
                                Config, Detector, ModelError, iou, suppress_duplicates)
from fruit_app.metrics import evaluate
from fruit_app.tools import run_folder
from fruit_app.web import create_app
from scripts.prepare_fruits import prepare


def object_at(name, score=0.9, box=(0, 0, 10, 10)):
    return {"class": name, "confidence": score, "bbox": list(box)}


def photo(fmt="PNG", orientation=None):
    buffer = io.BytesIO()
    exif = Image.Exif()
    if orientation:
        exif[274] = orientation
    Image.new("RGB", (30, 20), "orange").save(buffer, fmt, exif=exif)
    buffer.seek(0)
    return buffer


class FixtureDetector:
    demo = False
    metadata = {"mode": "fixture", "duplicate_overlap": DEFAULT_DUPLICATE_OVERLAP}
    config = Config(ROOT / "unused.pt", 640, .25, .7, 300, "cpu")

    def __init__(self):
        self.objects = [object_at(name) for name in CLASSES + BACKGROUND_CITRUS]
        self.calls = 0

    def prepare(self):
        pass

    def predict(self, image, *, confidence=None):
        self.calls += 1
        return self.objects


class AppTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "scenes.sqlite3"
        self.detector = FixtureDetector()
        self.app = create_app(self.detector, self.db)
        self.client = self.app.test_client()

    def upload(self, stream=None):
        response = self.client.post("/detect", data={"photo": (stream or photo(), "фрукты.png")})
        self.assertEqual(response.status_code, 303)
        return response.location

    def test_save_reopen_export_and_isolation(self):
        scene = self.upload(photo("JPEG", 6))
        page = self.client.get(scene).get_data(as_text=True)
        self.assertIn("sliced pear", page)
        self.assertNotIn("tangerine", page)
        self.assertNotIn("lemon", page)
        saved = self.client.get(scene + "/export").json
        self.assertEqual(saved["saved_at"], saved["created_at"])
        self.assertNotIn("Сохранить сцену", page)
        self.assertEqual(self.client.get(scene).status_code, 200)
        self.assertEqual(self.client.get("/export").json, [saved])
        self.assertEqual(self.client.post(scene + "/save").status_code, 303)
        restarted = create_app(self.detector, self.db).test_client()
        restarted.set_cookie("fruit_browser", self.client.get_cookie("fruit_browser").value)
        record = restarted.get(scene + "/export").json
        self.assertEqual((record["width"], record["height"]), (20, 30))
        self.assertEqual(record["counts"], dict.fromkeys(VISIBLE, 1))
        self.assertEqual(len(record["objects"]), 8)
        self.assertEqual(restarted.get("/export").json, [record])
        self.assertIn(record["filename"], restarted.get("/history").get_data(as_text=True))
        self.assertEqual(Image.open(io.BytesIO(restarted.get(record["image_url"]).data)).size, (20, 30))
        self.assertEqual(self.detector.calls, 1)
        stranger = self.app.test_client()
        for path in (scene, scene + "/photo", scene + "/export"):
            self.assertEqual(stranger.get(path).status_code, 404)
        self.assertEqual(stranger.post(scene + "/save").status_code, 404)
        self.assertEqual(stranger.get("/export").json, [])

    def test_only_internal_citrus_and_empty(self):
        for objects in ([], [object_at(name) for name in BACKGROUND_CITRUS]):
            self.detector.objects = objects
            scene = self.upload()
            record = self.client.get(scene + "/export").json
            self.assertEqual(record["objects"], [])
            self.assertEqual(record["counts"], dict.fromkeys(VISIBLE, 0))
            self.assertTrue(all(bounds == [0, 0] for bounds in record["nutrition"].values()))

    def test_nutrition_sums_visible_objects_and_reopens_old_records(self):
        self.detector.objects = [object_at(name) for name in ("banana", "banana", "sliced orange", "lemon")]
        scene = self.upload()
        page = self.client.get(scene).get_data(as_text=True)
        self.assertIn("184–253 ккал", page)
        self.assertNotIn("<select", page)
        self.assertNotIn('id="grams"', page)
        expected = {"energy_kcal": [184, 253], "protein_g": [2.3, 3.2], "fat_g": [.7, .9], "carbs_g": [47.1, 64.8]}
        self.assertEqual(self.client.get(scene + "/export").json["nutrition"], expected)
        with closing(sqlite3.connect(self.db)) as db:
            row = json.loads(db.execute("SELECT result FROM scenes").fetchone()[0])
            del row["nutrition"]
            db.execute("UPDATE scenes SET result=?", (json.dumps(row),))
            db.commit()
        self.assertEqual(self.client.get("/export").json[0]["nutrition"], expected)
        self.assertIn("184–253 ккал", self.client.get(scene).get_data(as_text=True))
        self.assertEqual(self.detector.calls, 1)

    def test_bad_image(self):
        for stream in (io.BytesIO(b"corrupt"), photo("GIF")):
            res = self.client.post("/detect", data={"photo": (stream, "fake.jpg")})
            self.assertEqual(res.status_code, 400)
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/export").json, [])

    def test_batch_agrees_with_ui_for_official_classes(self):
        images = self.root / "inputs"
        images.mkdir()
        (images / "scene.jpg").write_bytes(photo("JPEG", 6).read())
        scene = self.upload(photo("JPEG", 6))
        record = self.client.get(scene + "/export").json
        batch = run_folder(self.detector, images)["images"][0]
        self.assertEqual(batch["counts"], {name: record["counts"][name] for name in OFFICIAL})
        self.assertEqual([o["class_id"] for o in batch["objects"]], [1, 2, 3, 4])
        for obj, expected in zip(batch["objects"], record["objects"]):
            self.assertEqual(expected, {k: v for k, v in obj.items() if k != "class_id"})

    def test_audit_and_annotation_errors(self):
        shutil.copyfile(ROOT / "data.example.yaml", self.root / "data.yaml")
        for split in ("train", "val"):
            images, labels = self.root / "images" / split, self.root / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            (images / "sample.png").write_bytes(photo().read())
            (labels / "sample.txt").write_text("7 0.5 0.5 1 1\n", encoding="utf-8")
        report = audit(self.root)
        self.assertEqual(report["splits"]["val"]["background"], 1)
        self.assertEqual(report["splits"]["val"]["objects"]["sliced pear"], 1)
        self.assertTrue(any("Дубликат" in message for message in report["issues"]))
        labels.joinpath("sample.txt").write_text("8 0.5 0.5 1 1", encoding="utf-8")
        with self.assertRaises(ValueError):
            annotations(labels / "sample.txt", 30, 20)
        with self.assertRaises(ValueError):
            annotations(labels / "missing.txt", 30, 20)

    def test_prepare_preserves_background_and_remaps_mixed_photo(self):
        source = self.root / "raw"
        images, labels = source / "train/images", source / "train/labels"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        names = sorted(CLASSES + BACKGROUND_CITRUS)
        (source / "data.yaml").write_text(yaml.safe_dump({"names": names}))
        rows = {"mixed": ["lemon", "sliced pear"], "background": ["sliced tangerine"]}
        for stem, objects in rows.items():
            (images / (stem + ".jpg")).write_bytes(photo("JPEG").read())
            (labels / (stem + ".txt")).write_text("".join(f"{names.index(n)} .5 .5 1 1\n" for n in objects))
        for folder in ("images", "labels"):
            (source / "test" / folder).mkdir(parents=True)
        shutil.copyfile(images / "mixed.jpg", source / "test/images/diagnostic.jpg")
        shutil.copyfile(labels / "mixed.txt", source / "test/labels/diagnostic.txt")
        target = self.root / "eight"
        prepare(source, target)
        self.assertEqual(list(yaml.safe_load((target / "data.yaml").read_text())["names"].values()), list(CLASSES))
        self.assertEqual((target / "labels/train/mixed.txt").read_text(), "7 .5 .5 1 1\n")
        self.assertTrue((target / "images/train/background.jpg").is_file())
        self.assertEqual((target / "labels/train/background.txt").read_text(), "")
        self.assertEqual((target / "reference-labels/test/diagnostic.txt").read_text(), "10 .5 .5 1 1\n7 .5 .5 1 1\n")

    def test_reference_citrus_counts_false_orange_in_both_reports(self):
        image_dir, label_dir = self.root / "images", self.root / "labels"
        image_dir.mkdir()
        label_dir.mkdir()
        (image_dir / "scene.jpg").write_bytes(photo("JPEG").read())
        (label_dir / "scene.txt").write_text("8 .5 .5 1 1")
        self.detector.objects = [object_at("orange", box=(0, 0, 30, 20))]
        report = run_folder(self.detector, image_dir, label_dir, reference_citrus=True)
        self.assertEqual(report["citrus_only"], {"photos": 1, "photos_with_detections": 1})
        self.assertEqual(report["metrics"]["citrus_misidentifications"], {"tangerine -> orange": 1})
        self.assertEqual(tuple(report["metrics"]["classes"]), OFFICIAL)
        self.assertEqual(tuple(report["all_eight"]["classes"]), CLASSES)
        self.assertEqual(report["all_eight"]["classes"]["orange"]["fp"], 1)

    def test_missing_and_changed_weights(self):
        base = {"weights": "best.pt", "size": 640, "confidence": .25, "max_det": 300,
                "iou": .7, "duplicate_iou": .85, "device": "cpu", "sha256": "0"*64}
        config = self.root / "detector.json"
        config.write_text(json.dumps(base), encoding="utf-8")
        model = Detector(Config.read(config))
        self.assertEqual(model.config.duplicate_overlap, .95)
        with self.assertRaisesRegex(ModelError, "отсутствует"):
            model.prepare()
        (self.root / "best.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ModelError, "сумма"):
            model.prepare()

    def test_large_photo_boxes_use_original_pixel_coordinates(self):
        image = Image.new("RGB", (2801, 1503))
        detector = Detector(self.detector.config)
        detector._model = Mock()
        def fake_predict(photo, **kwargs):
            self.assertEqual(photo.size, (1280, 687))
            result = Mock(names={0: "apple"})
            result.boxes.data.cpu.return_value.tolist.return_value = [[320, 0, 1280, 687, .9, 0]]
            return [result]
        detector._model.predict.side_effect = fake_predict
        self.assertEqual(detector.predict(image)[0]["bbox"], [700.25, 0, 2801, 1503])

    def test_old_scene_removes_duplicate_before_counts_and_nutrition(self):
        strong = object_at("orange", .52, (270, 310, 401, 440))
        repeat = object_at("orange", .24, (272, 309, 400, 440))
        self.detector.objects = [repeat, strong]
        scene = self.upload()
        with closing(sqlite3.connect(self.db)) as db:
            row = json.loads(db.execute("SELECT result FROM scenes").fetchone()[0])
            del row["model"]["duplicate_overlap"]
            row["model"]["duplicate_iou"] = .85
            db.execute("UPDATE scenes SET result=?", (json.dumps(row),))
            db.commit()
        record = self.client.get(scene + "/export").json
        self.assertEqual(record["objects"], [strong])
        self.assertEqual(record["counts"]["orange"], 1)
        self.assertEqual(record["nutrition"]["energy_kcal"], [45, 86])
        self.assertEqual(self.client.get("/export").json, [record])
        self.assertEqual(self.client.get(scene).get_data(as_text=True).count('class="box color-'), 1)
        self.assertEqual(self.detector.calls, 1)


class MetricTests(unittest.TestCase):
    def test_duplicate_geometry_keeps_distinct_neighbors_and_best_class(self):
        strong = object_at("orange", .8, (0, 0, 100, 100))
        repeat = object_at("orange", .6, (1, 0, 101, 100))
        other_guess = object_at("apple", .35, (0, 0, 100, 100))
        neighbor = object_at("orange", .5, (20, 0, 120, 100))
        self.assertGreater(iou(strong["bbox"], repeat["bbox"]), .95)
        self.assertEqual(suppress_duplicates([repeat, other_guess, neighbor, strong], DEFAULT_DUPLICATE_OVERLAP),
                         [strong, neighbor])

    def test_overlap_threshold_includes_exactly_95_percent_of_smaller_box(self):
        strong = object_at("banana", .9, (0, 0, 120, 100))
        for offset, is_duplicate in [(25, True), (25.01, False)]:
            with self.subTest(offset=offset):
                second = object_at("banana", .5, (offset, 0, offset + 100, 100))
                expected = [strong] if is_duplicate else [strong, second]
                self.assertEqual(suppress_duplicates([second, strong], DEFAULT_DUPLICATE_OVERLAP), expected)

    def test_banana_bunch_drops_two_duplicates_and_preserves_neighbors(self):
        # Two duplicate pairs and one neighboring banana from the 740 x 553 photo.
        upper = object_at("banana", .311, (164, 164, 429, 237))
        upper_repeat = object_at("banana", .220, (161, 166, 435, 265))
        middle = object_at("banana", .553, (161, 207, 438, 291))
        middle_repeat = object_at("banana", .383, (167, 217, 440, 287))
        lower = object_at("banana", .562, (161, 252, 443, 347))
        actual = suppress_duplicates([upper_repeat, lower, middle_repeat, upper, middle],
                                     DEFAULT_DUPLICATE_OVERLAP)
        self.assertEqual(actual, [lower, middle, upper])

    def test_duplicates_citrus_and_negative_frame(self):
        frames = [([object_at("orange")], [object_at("orange"), object_at("orange", .8)]),
                  ([object_at("lemon")], [object_at("orange", .7)]), ([], [])]
        result = evaluate(frames, .75)
        self.assertEqual(result["classes"]["orange"]["tp"], 1)
        self.assertEqual(result["classes"]["orange"]["fp"], 1)
        self.assertEqual(result["count_MAE_total_per_photo"], 1/3)
        self.assertAlmostEqual(result["macro_F1"], (2/3)/4)
        self.assertEqual(result["mAP50:95"], 1)
        self.assertEqual(evaluate(frames, .5)["citrus_misidentifications"], {"lemon -> orange": 1})

    def test_iou_sweep_and_ranked_false_positive(self):
        frames = [([object_at("pear")], [object_at("pear", .8, (0, 0, 8, 10))]),
                  ([], [object_at("pear", .95)])]
        r = evaluate(frames, .9)
        self.assertEqual(r["mAP50"], .5)
        self.assertAlmostEqual(r["mAP50:95"], .35)
        self.assertEqual(r["classes"]["pear"]["fn"], 1)
        self.assertEqual(r["classes"]["pear"]["fp"], 1)


if __name__ == "__main__":
    unittest.main()
