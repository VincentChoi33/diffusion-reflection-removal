"""The evaluation scripts must be reproducible from the pixels they deliver."""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts import collect_rdnet_results as collector
from scripts import make_method_comparison as board


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def strict_json(path):
    def reject(token):
        raise ValueError(f"Non-standard JSON number {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "test/real20_420"
        self.inputs = self.data / "blended"
        self.targets = self.data / "transmission_layer"
        self.vis = self.root / "vis/Real20"
        self.out = self.root / "evaluation"
        for folder in (self.inputs, self.targets, self.vis):
            folder.mkdir(parents=True)

    def pair(self, name="grid.jpg", *, exact=False, shape=(23, 31)):
        y, x = np.indices(shape)
        colors = np.array([[11, 35, 163], [231, 127, 26]], dtype=np.uint8)
        target = Image.fromarray(colors[(x + y) % 2])
        target.save(self.inputs / name)
        target.save(self.targets / name)
        ref = read_rgb(self.targets / name)
        sample_dir = self.vis / Path(name).stem
        sample_dir.mkdir()
        latest = sample_dir / "demo_clean_epoch_10_step_2.png"
        # Make the earlier output plainly different. Lexical sorting gets it wrong.
        Image.new("RGB", target.size, "black").save(sample_dir / "demo_clean_epoch_2_step_60.png")
        predicted = ref if exact else np.where(ref == 255, 254, ref.astype(int) + 1).astype(np.uint8)
        Image.fromarray(predicted).save(latest)
        return latest

    def collect(self):
        argv = [
            "collect_rdnet_results.py",
            "--datasets",
            "Real20",
            "--data-root",
            str(self.root),
            "--visualization-root",
            str(self.root / "vis"),
            "--output-root",
            str(self.out),
        ]
        with patch.object(sys, "argv", argv):
            collector.main()
        summary = strict_json(self.out / "summary.json")["Real20"]
        self.assertEqual(summary, strict_json(self.out / "Real20/metrics.json"))
        return summary

    def test_jpeg_name_keeps_every_scored_pixel(self):
        source = self.pair()
        report = self.collect()
        row = report["samples"][0]
        self.assertEqual(row["file"], "grid.jpg")
        result = self.out / "Real20/result" / row.get("prediction_file", row["file"])
        np.testing.assert_array_equal(read_rgb(result), read_rgb(source))
        with Image.open(result) as saved:
            self.assertEqual(saved.format, "PNG")
        # All channels differ by exactly one. No library PSNR function in the oracle.
        self.assertAlmostEqual(row["psnr"], 20 * math.log10(255), places=10)
        self.assertAlmostEqual(row["psnr"], report["avg_psnr"], places=10)

    def test_exact_and_mixed_reports_are_standard_json(self):
        self.pair("exact.png", exact=True)
        self.pair("finite.jpg")
        report = self.collect()
        rows = {item["file"]: item for item in report["samples"]}
        self.assertEqual(report["count"], 2)
        self.assertTrue(rows["exact.png"]["exact_match"])
        self.assertIsNone(rows["exact.png"]["psnr"])
        self.assertEqual(rows["exact.png"]["ssim"], 1.0)
        self.assertIsNone(report["avg_psnr"])
        self.assertEqual(report["exact_matches"], 1)
        self.assertTrue(math.isfinite(rows["finite.jpg"]["psnr"]))
        self.assertEqual(
            board.select_files(self.out / "Real20/metrics.json"), ["exact.png", "finite.jpg"]
        )

    def test_constant_offset_ssim(self):
        pred = self.pair("flat.png")
        Image.new("RGB", (19, 11), (100, 100, 100)).save(self.targets / "flat.png")
        Image.new("RGB", (19, 11), (110, 110, 110)).save(pred)
        row = self.collect()["samples"][0]
        c1 = (0.01 * 255) ** 2
        self.assertAlmostEqual(row["ssim"], (2 * 100 * 110 + c1) / (100**2 + 110**2 + c1), places=10)

    def test_resize_is_recorded(self):
        path = self.pair("small.png")
        Image.new("RGB", (14, 10), "blue").save(path)
        row = self.collect()["samples"][0]
        self.assertEqual(row["prediction_size"], [14, 10])
        self.assertEqual(row["scored_size"], [31, 23])
        self.assertEqual(
            read_rgb(self.out / "Real20/result" / row["prediction_file"]).shape, (23, 31, 3)
        )

    def test_missing_prediction_cannot_shrink_denominator(self):
        self.pair("one.png")
        self.pair("two.png").parent.rename(self.root / "missing")
        with self.assertRaisesRegex(ValueError, "two"):
            self.collect()
        self.assertFalse(self.out.exists())

    def test_missing_partner_and_duplicate_stem(self):
        self.pair()
        self.pair("second.png")
        (self.targets / "second.png").rename(self.root / "missing.png")
        with self.assertRaisesRegex(ValueError, "second"):
            self.collect()
        (self.root / "missing.png").rename(self.targets / "second.png")
        Image.new("RGB", (16, 16)).save(self.inputs / "grid.png")
        with self.assertRaisesRegex(ValueError, "grid"):
            self.collect()
        self.assertFalse(self.out.exists())

    def test_empty_dataset_refused(self):
        with self.assertRaisesRegex(ValueError, "No .*images"):
            self.collect()
        self.assertFalse(self.out.exists())

    def test_corrupt_later_prediction_does_not_publish_partial_results(self):
        self.pair("a.png")
        self.pair("b.png").write_bytes(b"incomplete")
        with self.assertRaises((ValueError, OSError)):
            self.collect()
        self.assertFalse(self.out.exists())

    def test_tiny_reference_has_an_actionable_error(self):
        self.pair("tiny.png", shape=(6, 10))
        with self.assertRaisesRegex(ValueError, "tiny.png.*7"):
            self.collect()
        self.assertFalse(self.out.exists())

    def test_previous_run_is_preserved(self):
        self.pair()
        self.out.mkdir()
        old = self.out / "summary.json"
        old.write_bytes(b"previous result")
        with self.assertRaises(FileExistsError):
            self.collect()
        self.assertEqual(old.read_bytes(), b"previous result")

    def test_board_uses_scored_pixels(self):
        pred = self.pair()
        self.collect()
        out = self.root / "comparison.png"
        argv = [
            "make_method_comparison.py",
            "--dataset",
            "Real20",
            "--data-root",
            str(self.root),
            "--rdnet-root",
            str(self.out),
            "--dai-root",
            str(self.out),
            "--output",
            str(out),
        ]
        with patch.object(sys, "argv", argv):
            board.main()
        pixels = read_rgb(out)
        np.testing.assert_array_equal(pixels[30:, 31:62], read_rgb(pred))
        np.testing.assert_array_equal(pixels[30:, 62:93], read_rgb(pred))

    def test_duplicate_latest_step_cannot_be_resolved_by_sort_order(self):
        prediction = self.pair()
        (prediction.parent / "other_clean_epoch_10_step_2.png").write_bytes(prediction.read_bytes())
        with self.assertRaisesRegex(ValueError, "Ambiguous.*grid"):
            self.collect()
        self.assertFalse(self.out.exists())

    def test_case_collisions_are_rejected_before_writing(self):
        self.pair("tile.jpg")
        Image.new("RGB", (19, 19)).save(self.inputs / "TILE.png")
        Image.new("RGB", (19, 19)).save(self.targets / "TILE.png")
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.collect()
        self.assertFalse(self.out.exists())

    def test_dai_boundary_works_without_a_model(self):
        from scripts import run_dai_eval as dai

        self.pair()
        self.pair("next.png")
        args = [
            "--data-root",
            str(self.root),
            "--output-root",
            str(self.out),
            "--datasets",
            "Real20",
            "--dai-root",
            str(self.root / "unused"),
        ]

        # Only the external predictor is replaced. The real writer and metrics run.
        def constant(image):
            width, height = image.size
            return dai.tensor_to_pil(np.zeros((height, width, 3), dtype=np.float32))

        with patch.object(dai, "build_predictor", return_value=constant) as builder:
            report = dai.main(args)
        builder.assert_called_once()
        self.assertEqual(report, strict_json(self.out / "summary.json"))
        self.assertEqual(report["Real20"]["count"], 2)
        result = read_rgb(self.out / "Real20/result/grid.png")
        self.assertTrue(np.all(result == 127))
        for value in (np.nan, np.inf, -np.inf):
            with self.assertRaisesRegex(ValueError, "finite"):
                dai.tensor_to_pil(np.full((10, 10, 3), value))

    def test_bad_pair_fails_before_model_setup(self):
        from scripts import run_dai_eval as dai

        Image.new("RGB", (10, 10)).save(self.inputs / "missing.png")
        args = [
            "--data-root",
            str(self.root),
            "--output-root",
            str(self.out),
            "--datasets",
            "Real20",
            "--dai-root",
            str(self.root / "unused"),
        ]
        with (
            patch.object(dai, "build_predictor") as builder,
            self.assertRaisesRegex(ValueError, "missing"),
        ):
            dai.main(args)
        builder.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_legacy_board_and_different_target_extension(self):
        pred = self.pair()
        # A legacy report has no prediction_file and uses the full input name.
        legacy = self.root / "legacy/Real20"
        (legacy / "result").mkdir(parents=True)
        (legacy / "result/grid.jpg").write_bytes((self.inputs / "grid.jpg").read_bytes())
        old = {"samples": [{"file": "grid.jpg", "psnr": 12.3}]}
        (legacy / "metrics.json").write_text(json.dumps(old))
        self.collect()
        out = self.root / "both.png"
        args = [
            "make_method_comparison.py",
            "--dataset",
            "Real20",
            "--data-root",
            str(self.root),
            "--rdnet-root",
            str(legacy.parent),
            "--dai-root",
            str(self.out),
            "--output",
            str(out),
        ]
        with patch.object(sys, "argv", args):
            board.main()
        np.testing.assert_array_equal(read_rgb(out)[30:, 62:93], read_rgb(pred))
        (self.targets / "grid.jpg").rename(self.targets / "grid.jpeg")
        self.out = self.root / "different-extension"
        self.assertEqual(self.collect()["samples"][0]["target_file"], "grid.jpeg")

    def test_demo_preserves_the_known_one_level_bound(self):
        from scripts import demo_exports

        args = ["--output", str(self.out)]
        demo_exports.main(args)
        report = strict_json(self.out / "scores/summary.json")["Synthetic"]
        self.assertEqual(report["count"], 2)
        expected = read_rgb(self.out / "transmission_layer/window.png").astype(int)
        actual = read_rgb(self.out / "scores/Synthetic/result/window.png")
        self.assertEqual(int(np.abs(actual - expected).max()), 1)
        self.assertFalse(strict_json(self.out / "controls.json")["model_used"])

    def test_unsupported_image_does_not_disappear_from_mixed_dataset(self):
        self.pair()
        for folder in (self.inputs, self.targets):
            Image.new("RGB", (20, 20)).save(folder / "other.bmp")
        with self.assertRaisesRegex(ValueError, "Unsupported image.*other.bmp"):
            self.collect()
        self.assertFalse(self.out.exists())

    def test_second_dataset_failure_withholds_the_whole_run(self):
        self.pair()
        group = self.root / "test/Nature"
        for name in ("blended", "transmission_layer"):
            folder = group / name
            folder.mkdir(parents=True)
            Image.new("RGB", (16, 16)).save(folder / "not_scored.png")
        args = [
            "--datasets",
            "Real20",
            "Nature",
            "--data-root",
            str(self.root),
            "--visualization-root",
            str(self.root / "vis"),
            "--output-root",
            str(self.out),
        ]
        with self.assertRaisesRegex(ValueError, "not_scored"):
            collector.main(args)
        self.assertFalse(self.out.exists())

    def test_empty_destination_and_non_image_metadata(self):
        self.pair()
        self.out.mkdir()
        (self.inputs / "README.txt").write_text("ignore this")
        self.assertEqual(self.collect()["count"], 1)
