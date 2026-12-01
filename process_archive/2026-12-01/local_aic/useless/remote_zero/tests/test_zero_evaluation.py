from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from common.metrics import confusion_from_official
from zero.evaluate_yolo26l_pretrained_zero import (
    EXPECTED_CHECKPOINT_SHA256,
    EXPECTED_FOLD_SHA256,
    build_parser,
    checkpoint_metadata,
    extract_source_mask,
    load_mapping,
    map_source_mask,
    per_image_row,
    render_report,
    resolve_run_output,
    require_contained_output,
    resolve_mapping,
    sha256_file,
    summarize_metrics,
    validate_formal_names,
    validate_source_paths,
    verify_checkpoint,
    write_source_list,
)


EXPECTED_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic light", "traffic sign", "vegetation", "terrain", "sky",
    "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle",
]
OFFICIAL = ["Background", "Building", "Road", "Water", "Barren", "Vegetation", "Agricultural", "Vehicle"]
MAPPING_PATH = Path(__file__).parents[1] / "zero_class_mapping.yaml"


class ZeroEvaluationTests(unittest.TestCase):
    def test_checkpoint_identity_and_model_metadata(self) -> None:
        class TinyModule:
            def parameters(self):
                return [np.zeros((2, 3)), np.zeros((4,))]

        class TinyModel:
            task = "semantic"
            names = {i: name for i, name in enumerate(EXPECTED_NAMES)}
            model = TinyModule()

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "yolo26l-sem.pt"
            checkpoint.write_bytes(b"frozen")
            expected = hashlib.sha256(b"frozen").hexdigest()
            self.assertEqual(verify_checkpoint(checkpoint, expected), expected)
            with self.assertRaisesRegex(ValueError, "SHA"):
                verify_checkpoint(checkpoint, "0" * 64)
            metadata = checkpoint_metadata(TinyModel(), checkpoint, expected, "test-version")
        self.assertEqual(metadata["task"], "semantic")
        self.assertEqual(metadata["params"], 10)
        self.assertEqual(metadata["source_classes"], EXPECTED_NAMES)

    def test_run_output_is_fixed_and_contained(self) -> None:
        formal = resolve_run_output("formal", 16, None)
        self.assertEqual(formal, (Path("/root/autodl-tmp/aic/code/zero/outputs/yolo26l_sem_pretrained_zero_v1")).resolve())
        smoke = resolve_run_output("smoke", 12, None)
        self.assertEqual(smoke.name, "smoke_12")
        with self.assertRaisesRegex(ValueError, "fixed"):
            resolve_run_output("formal", 16, Path("/root/autodl-tmp/aic/code/zero/outputs/other"))

    def test_source_list_preserves_absolute_paths_without_touching_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_a = root / "a.png"
            image_b = root / "b.png"
            image_a.write_bytes(b"a")
            image_b.write_bytes(b"b")
            source = write_source_list([image_a, image_b], root / "output")
            self.assertEqual(source.name, "fold0_source_paths.txt")
            self.assertEqual(source.read_text(encoding="utf-8").splitlines(), [str(image_a.resolve()), str(image_b.resolve())])

    def test_extract_source_mask_requires_semantic_result(self) -> None:
        class ArrayData:
            def cpu(self):
                return self

            def numpy(self):
                return np.array([[0, 18]], dtype=np.uint8)

        class Mask:
            data = ArrayData()

        class Result:
            semantic_mask = Mask()

        class Missing:
            semantic_mask = None

        self.assertEqual(extract_source_mask(Result()).tolist(), [[0, 18]])
        with self.assertRaisesRegex(RuntimeError, "semantic mask"):
            extract_source_mask(Missing())

    def test_mapping_is_complete_and_conservative(self) -> None:
        cfg = load_mapping(MAPPING_PATH)
        lut, resolved = resolve_mapping({i: n for i, n in enumerate(EXPECTED_NAMES)}, cfg)
        self.assertEqual(lut.tolist(), [3, 1, 2, 1, 1, 1, 1, 1, 6, 1, 1, 1, 1, 8, 8, 8, 8, 8, 8])
        self.assertEqual({x["id"] for x in cfg["aic_classes_without_direct_source"]}, {4, 5, 7})
        self.assertEqual(resolved["source_to_aic"]["person"]["name"], "Background")
        self.assertEqual(resolved["source_to_aic"]["rider"]["name"], "Background")

    def test_list_style_model_names_resolve_by_id(self) -> None:
        lut, _ = resolve_mapping(EXPECTED_NAMES, load_mapping(MAPPING_PATH))
        self.assertEqual(lut.shape, (19,))
        self.assertEqual(int(lut[0]), 3)
        self.assertEqual(int(lut[18]), 8)

    def test_mapping_rejects_source_vocabulary_drift(self) -> None:
        for bad_names in (EXPECTED_NAMES[:-1], EXPECTED_NAMES + ["unknown"], [*EXPECTED_NAMES[:-1], "unknown"]):
            with self.subTest(bad_names=bad_names), self.assertRaisesRegex(ValueError, "vocabulary"):
                resolve_mapping(bad_names, load_mapping(MAPPING_PATH))

    def test_mapping_never_emits_unsupported_targets(self) -> None:
        lut, _ = resolve_mapping(EXPECTED_NAMES, load_mapping(MAPPING_PATH))
        pred = map_source_mask(np.arange(19, dtype=np.uint8).reshape(1, 19), lut)
        actual = set(np.unique(pred).tolist())
        self.assertLessEqual(actual, {1, 2, 3, 6, 8})
        self.assertFalse({4, 5, 7} & actual)

    def test_mapping_rejects_invalid_source_id(self) -> None:
        lut, _ = resolve_mapping(EXPECTED_NAMES, load_mapping(MAPPING_PATH))
        with self.assertRaisesRegex(ValueError, "outside"):
            map_source_mask(np.array([[19]], dtype=np.uint8), lut)

    def test_ignore_is_excluded_and_per_image_metrics_are_exact(self) -> None:
        gt = np.array([[0, 1, 2], [3, 6, 8]], dtype=np.uint8)
        pred = np.array([[8, 1, 1], [3, 6, 8]], dtype=np.uint8)
        cm = confusion_from_official(gt, pred)
        self.assertEqual(int(cm.sum()), 5)
        self.assertEqual(int(cm[1, 0]), 1)
        row = per_image_row("x.png", cm)
        self.assertEqual(row["filename"], "x.png")
        self.assertEqual(row["valid_pixels"], 5)
        self.assertAlmostEqual(row["pixel_accuracy"], 0.8)
        self.assertEqual(row["building_iou"], 0.0)

    def test_shared_metrics_have_unambiguous_denominators(self) -> None:
        cm = np.diag([10, 9, 8, 0, 0, 7, 0, 6]).astype(np.int64)
        summary = summarize_metrics(cm)
        self.assertAlmostEqual(summary["miou"], 5 / 8)
        self.assertAlmostEqual(summary["shared_foreground_miou"], 1.0)
        self.assertAlmostEqual(summary["background_plus_shared_miou"], 1.0)
        self.assertAlmostEqual(summary["pixel_accuracy"], 1.0)

    def test_empty_confusion_is_zero_not_nan(self) -> None:
        summary = summarize_metrics(np.zeros((8, 8), dtype=np.int64))
        self.assertEqual(summary["miou"], 0.0)
        self.assertEqual(summary["shared_foreground_miou"], 0.0)
        self.assertEqual(summary["pixel_accuracy"], 0.0)

    def test_formal_name_guard(self) -> None:
        names = [f"{i}.png" for i in range(1399)]
        validate_formal_names(names, formal=True)
        with self.assertRaisesRegex(ValueError, "1399"):
            validate_formal_names(names[:-1], formal=True)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_formal_names(names[:-1] + [names[0]], formal=True)
        validate_formal_names(names[:16], formal=False)

    def test_output_containment_and_test1_guards(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            root = tmp_path / "zero" / "outputs"
            self.assertEqual(require_contained_output(root / "run", root), (root / "run").resolve())
            with self.assertRaisesRegex(ValueError, "outside"):
                require_contained_output(tmp_path / "outside", root)
        validate_source_paths([Path("/root/autodl-tmp/aic/code/data_views/split_v1/images/val/a.png")])
        with self.assertRaisesRegex(ValueError, "Test1"):
            validate_source_paths([Path("/root/autodl-tmp/aic/test_1/images/a.png")])

    def test_sha256_streaming(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "x.bin"
            target.write_bytes(b"abc")
            self.assertEqual(sha256_file(target), hashlib.sha256(b"abc").hexdigest())

    def test_parser_defaults_and_identity_constants(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.imgsz, 1024)
        self.assertEqual(args.device, "0")
        self.assertEqual(args.batch, 1)
        self.assertEqual(args.mode, "smoke")
        self.assertEqual(EXPECTED_CHECKPOINT_SHA256, "e4dfbd78b4bd54cbcb984aef035248af7e2559d227dc8fbf41b4f1864bc2cd21")
        self.assertEqual(EXPECTED_FOLD_SHA256, "6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a")

    def test_report_contains_required_safety_and_delta_direction(self) -> None:
        mapping = yaml.safe_load(MAPPING_PATH.read_text(encoding="utf-8"))
        metrics = {
            "images": 1399, "imgsz": 1024, "batch": 8,
            "checkpoint": "/x/yolo26l-sem.pt", "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "task": "semantic", "source_dataset": "Cityscapes", "source_classes": EXPECTED_NAMES,
            "params": 1, "ultralytics_version": "8.4.143", "peak_gpu_memory_bytes": 10,
            "inference_time_seconds": 2.0, "milliseconds_per_image": 1.5,
            "per_class_iou": {n: 0.1 for n in OFFICIAL}, "miou": 0.1,
            "pixel_accuracy": 0.2, "shared_foreground_miou": 0.1,
            "background_plus_shared_miou": 0.1,
            "baseline": {"best_epoch": 118, "best_miou": 0.8, "per_class_iou": {n: 0.3 for n in OFFICIAL}},
        }
        report = render_report(metrics, mapping)
        self.assertIn("Zero-shot - Fine-tuned", report)
        self.assertIn("-0.200000", report)
        for statement in (
            "Training executed: NO", "Weights modified: NO",
            "Test1 full inference executed: NO", "Official dataset modified: NO", "Split modified: NO",
        ):
            self.assertIn(statement, report)


if __name__ == "__main__":
    unittest.main()
