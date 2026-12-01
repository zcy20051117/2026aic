from __future__ import annotations

import numpy as np
import pandas as pd
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image

from analysis.barren_metrics import (
    AREA_BIN_LABELS,
    area_bin_statistics,
    assign_area_bin,
    barren_confusion_tables,
    per_image_record,
    safe_divide,
    select_review_groups,
)
from analysis.analyze_barren_errors import assert_barren_iou_close, build_parser, chunked, sha256_file, validate_identity
from analysis.barren_visuals import make_contact_sheets, render_panel


class BarrenAnalysisTests(unittest.TestCase):
    def test_barren_iou_crosscheck_accepts_observed_numeric_delta_only(self) -> None:
        assert_barren_iou_close(0.5058996258572016, 0.5058454275131226)
        with self.assertRaises(RuntimeError):
            assert_barren_iou_close(0.5061, 0.5058454275131226)

    def test_chunked_limits_each_ultralytics_list_batch(self) -> None:
        self.assertEqual(list(chunked(list(range(10)), 4)), [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]])
        with self.assertRaises(ValueError):
            list(chunked([1], 0))

    def test_cli_defaults_defaults_are_formal_and_no_augmentation(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.batch, 8)
        self.assertEqual(args.device, "0")
        self.assertIsNone(args.limit)
        self.assertFalse(args.overwrite)

    def test_identity_validation_accepts_exact_hashes_and_count(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "best.pt"
            split = root / "fold_assignment.csv"
            model.write_bytes(b"model")
            split.write_bytes(b"split")
            result = validate_identity(
                model,
                split,
                ["a.png", "b.png"],
                sha256_file(model),
                sha256_file(split),
                2,
            )
            self.assertEqual(result["validation_count"], 2)

    def test_identity_validation_rejects_hash_or_count_mismatch(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "best.pt"
            split = root / "fold_assignment.csv"
            model.write_bytes(b"model")
            split.write_bytes(b"split")
            with self.assertRaises(ValueError):
                validate_identity(model, split, ["a.png"], "wrong", sha256_file(split), 1)
            with self.assertRaises(ValueError):
                validate_identity(model, split, ["a.png"], sha256_file(model), sha256_file(split), 2)

    def test_panel_and_paginated_contact_sheets_are_readable(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = np.full((32, 32, 3), 120, dtype=np.uint8)
            gt = np.ones((32, 32), dtype=np.uint8)
            pred = np.ones((32, 32), dtype=np.uint8)
            gt[4:16, 4:16] = 5
            pred[8:20, 8:20] = 5
            row = per_image_record("tile.png", gt, pred)
            panel = root / "tile.jpg"
            render_panel(image, gt, pred, row, panel)
            with Image.open(panel) as rendered:
                self.assertEqual(rendered.size, (128, 64))
            panel_paths = []
            for index in range(5):
                path = root / f"{index}.jpg"
                Image.open(panel).save(path)
                panel_paths.append(path)
            sheets = make_contact_sheets(panel_paths, root / "sheets", "worst_iou", columns=2, rows=2)
            self.assertEqual(len(sheets), 2)
            for sheet in sheets:
                with Image.open(sheet) as rendered:
                    rendered.verify()

    def test_safe_divide_returns_zero_for_zero_denominator(self) -> None:
        self.assertEqual(safe_divide(7, 0), 0.0)
        self.assertAlmostEqual(safe_divide(3, 4), 0.75)


    def test_per_image_record_excludes_ignore_and_counts_barren_errors(self) -> None:
        gt = np.array([[0, 5, 5], [1, 5, 2]], dtype=np.uint8)
        pred = np.array([[5, 5, 1], [5, 2, 5]], dtype=np.uint8)

        row = per_image_record("tile.png", gt, pred)

        self.assertEqual(row["valid_pixels"], 5)
        self.assertEqual(row["gt_barren_pixels"], 3)
        self.assertEqual(row["pred_barren_pixels"], 3)
        self.assertEqual((row["tp"], row["fp"], row["fn"]), (1, 2, 2))
        self.assertAlmostEqual(row["precision"], 1 / 3)
        self.assertAlmostEqual(row["recall"], 1 / 3)
        self.assertAlmostEqual(row["iou"], 1 / 5)
        self.assertAlmostEqual(row["gt_barren_ratio"], 3 / 5)
        self.assertAlmostEqual(row["pred_barren_ratio"], 3 / 5)
        self.assertEqual(row["dominant_barren_missed_as"], "Background")
        self.assertEqual(row["dominant_false_barren_from"], "Background")


    def test_per_image_record_zero_denominators_are_numeric_zero(self) -> None:
        gt = np.array([[1, 2]], dtype=np.uint8)
        pred = np.array([[1, 2]], dtype=np.uint8)
        row = per_image_record("empty.png", gt, pred)
        self.assertEqual((row["precision"], row["recall"], row["iou"]), (0.0, 0.0, 0.0))
        self.assertFalse(row["has_gt_barren"])
        self.assertFalse(row["has_pred_barren"])


    def test_confusion_tables_reconcile_barren_row_and_column(self) -> None:
        cm = np.zeros((8, 8), dtype=np.int64)
        cm[4, 4] = 10
        cm[4, 0] = 3
        cm[4, 6] = 2
        cm[0, 4] = 4
        cm[5, 4] = 1

        gt_table, pred_table, pairs = barren_confusion_tables(cm)

        self.assertEqual(int(gt_table["pixel_count"].sum()), 15)
        self.assertEqual(int(pred_table["pixel_count"].sum()), 15)
        self.assertAlmostEqual(gt_table.loc[gt_table.predicted_class_id == 1, "share_of_true_barren"].iloc[0], 3 / 15)
        self.assertAlmostEqual(pred_table.loc[pred_table.true_class_id == 1, "share_of_predicted_barren"].iloc[0], 4 / 15)
        self.assertEqual(set(pairs["direction"]), {"Barren_to_other", "other_to_Barren"})
        self.assertFalse(((pairs.source_class == "Barren") & (pairs.target_class == "Barren")).any())


    def test_area_bin_boundaries(self) -> None:
        cases = [
        (0.00001, "(0,1%]"),
        (0.01, "(0,1%]"),
        (0.01001, "(1%,5%]"),
        (0.05, "(1%,5%]"),
        (0.05001, "(5%,20%]"),
        (0.20, "(5%,20%]"),
        (0.20001, "(20%,50%]"),
        (0.50, "(20%,50%]"),
        (0.50001, "(50%,100%]"),
        (1.0, "(50%,100%]"),
        ]
        for ratio, expected in cases:
            with self.subTest(ratio=ratio):
                self.assertEqual(assign_area_bin(ratio), expected)


    def test_area_bin_rejects_absent_or_invalid_barren(self) -> None:
        with self.assertRaises(ValueError):
            assign_area_bin(0.0)
        with self.assertRaises(ValueError):
            assign_area_bin(1.01)


    def test_area_statistics_cover_each_gt_barren_image_once(self) -> None:
        rows = pd.DataFrame(
        [
            {"filename": "a.png", "gt_barren_ratio": 0.01, "tp": 1, "fp": 1, "fn": 0, "iou": 0.5, "precision": 0.5, "recall": 1.0},
            {"filename": "b.png", "gt_barren_ratio": 0.05, "tp": 2, "fp": 0, "fn": 2, "iou": 0.5, "precision": 1.0, "recall": 0.5},
            {"filename": "c.png", "gt_barren_ratio": 0.0, "tp": 0, "fp": 2, "fn": 0, "iou": 0.0, "precision": 0.0, "recall": 0.0},
        ]
        )
        stats = area_bin_statistics(rows)
        self.assertEqual(list(stats["area_bin"]), AREA_BIN_LABELS)
        self.assertEqual(int(stats["image_count"].sum()), 2)
        first = stats.loc[stats.area_bin == "(0,1%]"].iloc[0]
        self.assertAlmostEqual(first["pixel_weighted_iou"], 0.5)


    def test_review_selection_is_stable_and_deduplicated_with_flags(self) -> None:
        rows = pd.DataFrame(
        [
            {"filename": "b.png", "has_gt_barren": True, "iou": 0.1, "fn": 9, "fp": 1},
            {"filename": "a.png", "has_gt_barren": True, "iou": 0.1, "fn": 9, "fp": 8},
            {"filename": "c.png", "has_gt_barren": False, "iou": 0.0, "fn": 0, "fp": 10},
        ]
        )
        selected, groups = select_review_groups(rows, worst_n=1, fn_n=1, fp_n=1, best_n=1)
        self.assertEqual(groups["worst_iou"], ["a.png"])
        self.assertEqual(groups["highest_fn"], ["a.png"])
        self.assertEqual(groups["highest_fp"], ["c.png"])
        self.assertEqual(groups["best_iou"], ["a.png"])
        self.assertEqual(list(selected["filename"]), ["a.png", "c.png"])
        a = selected.loc[selected.filename == "a.png"].iloc[0]
        self.assertEqual(a["source_group"], "worst_iou|highest_fn|best_iou")
        self.assertTrue(bool(a["is_worst_iou"] and a["is_highest_fn"] and a["is_best_iou"]))


if __name__ == "__main__":
    unittest.main()
