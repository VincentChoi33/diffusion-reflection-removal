"""Recompute the published averages from saved per-image metrics, offline."""
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

BENCHMARKS = Path(__file__).resolve().parents[1] / "docs" / "benchmarks"
METRICS = ("psnr", "ssim")


def summarize(report):
    rows = {}
    for dataset, data in report.items():
        samples = data["samples"]
        if not samples or len(samples) != data["count"]:
            raise ValueError(f"Invalid sample count for {dataset}")
        for sample in samples:
            key = (dataset, sample["file"])
            if key in rows:
                raise ValueError(f"Duplicate sample {key}")
            if not all(isfinite(sample[m]) for m in METRICS):
                raise ValueError(f"Non-finite metric for {key}")
            rows[key] = sample
        for metric in METRICS:
            if not isclose(fmean(s[metric] for s in samples), data[f"avg_{metric}"], abs_tol=1e-8):
                raise ValueError(f"Incorrect {dataset} average for {metric}")
    if not rows:
        raise ValueError("Empty benchmark report")
    return set(rows), {m: fmean(s[m] for s in rows.values()) for m in METRICS}


def main():
    reference = None
    for method in ("rdnet", "dai"):
        report = json.loads((BENCHMARKS / f"2026-04-17-{method}-summary.json").read_text())
        samples, scores = summarize(report)
        if reference is not None and samples != reference:
            raise ValueError("Benchmark methods scored different image sets")
        reference = samples
        print(f"{method.upper()}  {len(samples)} images  PSNR {scores['psnr']:.4f}  SSIM {scores['ssim']:.4f}")


if __name__ == "__main__":
    main()
