"""Offline regression tests for the published comparison (standard library only)."""
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

from scripts import verify_benchmarks as verify


class BenchmarkTests(unittest.TestCase):
    def test_identically_truncated_reports_fail(self):
        row = {"file": "demo.jpg", "psnr": 20.0, "ssim": 0.9}
        report = {"Real20": {"count": 1, "samples": [row], "avg_psnr": 20, "avg_ssim": 0.9}}
        with tempfile.TemporaryDirectory() as root, patch.object(verify, "BENCHMARKS", Path(root)):
            for method in ("rdnet", "dai"):
                (Path(root) / f"2026-04-17-{method}-summary.json").write_text(json.dumps(report))
            with patch("sys.argv", ["verify_benchmarks.py"]), self.assertRaisesRegex(ValueError, "coverage"):
                verify.main()

    def test_deltas_use_filenames_and_preserve_ties(self):
        a = {"file": "a.jpg", "psnr": 10, "ssim": 0.5}
        b = {"file": "b.jpg", "psnr": 20, "ssim": 0.8}
        left = {"Demo": {"samples": [a, b]}}
        right = {"Demo": {"samples": [b, dict(a, psnr=11, ssim=0.25)]}}
        deltas = verify.paired_deltas(left, right)
        self.assertEqual(deltas["Demo"]["a.jpg"], {"psnr": 1, "ssim": -0.25})
        self.assertEqual(deltas["Demo"]["b.jpg"], {"psnr": 0, "ssim": 0})

    def test_saved_chart_and_summary(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(StringIO()) as stdout:
            target = Path(root) / "nested" / "chart.svg"
            verify.main(["--chart", str(target)])
            self.assertIn("54/95", stdout.getvalue())
            self.assertIn("65/95", stdout.getvalue())
            self.assertEqual(target.read_bytes(), (verify.BENCHMARKS.parent / "assets" / "paired-psnr.svg").read_bytes())
            bars = ET.parse(target).findall(".//{*}rect/{*}title")
            self.assertEqual(len(bars), 95)


if __name__ == "__main__":
    unittest.main()
