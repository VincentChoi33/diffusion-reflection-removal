"""Recompute the published averages from saved per-image metrics, offline."""
import argparse
import json
from html import escape
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import fmean

BENCHMARKS = Path(__file__).resolve().parents[1] / "docs" / "benchmarks"
METRICS = ("psnr", "ssim")
COVERAGE = {"Real20": 20, "Nature": 20, "SIR2-Wild": 55}
PUBLISHED = {"rdnet": (26.3704, 0.8744), "dai": (26.9718, 0.8856)}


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


def paired_deltas(rdnet, dai):
    """Join validated samples by dataset and filename, never by row position."""
    result = {}
    for dataset, data in rdnet.items():
        baseline = {s["file"]: s for s in data["samples"]}
        result[dataset] = {
            s["file"]: {m: s[m] - baseline[s["file"]][m] for m in METRICS}
            for s in dai[dataset]["samples"]
        }
    return result


def psnr_chart(deltas):
    """Draw a sorted bar per image. No external assets or plotting packages."""
    scores = [row["psnr"] for group in deltas.values() for row in group.values()]
    wins = sum(value > 0 for value in scores)
    limit = max(2, 2 * ceil(max(map(abs, scores)) / 2))
    scale = 130 / limit
    title = f"DAI leads on {wins} of {len(scores)} images by PSNR"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="448" viewBox="0 0 1040 448" role="img">',
        f'<title>{title}</title>',
        '<desc>Each bar is a paired PSNR difference in decibels. Positive values favor DAI.</desc>',
        '<rect width="1040" height="448" fill="#f9faf8"/>',
        '<g font-family="Arial, sans-serif" fill="#163347">',
        f'<text x="38" y="46" font-size="30" font-weight="bold">{title}</text>',
        f'<text x="1000" y="45" text-anchor="end" font-size="24">Mean {fmean(scores):+.4f} dB</text>',
        '<text x="40" y="78" font-size="18">DAI minus RDNet in dB  ·  One bar per image, sorted within each dataset</text>',
        '<g font-size="16" text-anchor="end" fill="#526875">',
    ]
    for tick in (limit, limit // 2, 0, -limit // 2, -limit):
        y = 248 - tick * scale
        stroke = "#8a9ba2" if tick == 0 else "#dce4e5"
        svg.append(f'<path d="M78 {y:g}H1000" stroke="{stroke}"/>')
        svg.append(f'<text x="64" y="{y+5:g}">{tick:+d}</text>' if tick else '<text x="64" y="253">0</text>')
    svg.append('</g>')
    x = 78
    gap = 30
    step = (922 - gap * (len(deltas) - 1)) / len(scores)
    for dataset in COVERAGE:
        group = deltas[dataset]
        middle = x + step * len(group) / 2
        for name, row in sorted(group.items(), key=lambda item: (item[1]["psnr"], item[0])):
            value = row["psnr"]
            color = "#087d77" if value > 0 else "#be582c"
            label = f"{escape(dataset)} / {escape(name)}  {value:+.4f} dB"
            svg.append(f'<rect x="{x:.2f}" y="{248-max(0,value)*scale:.2f}" width="{step-1:.2f}" '
                       f'height="{abs(value)*scale:.2f}" fill="{color}"><title>{label}</title></rect>')
            x += step
        count = sum(row["psnr"] > 0 for row in group.values())
        svg.append(f'<text x="{middle:.2f}" y="405" text-anchor="middle" font-size="20" '
                   f'font-weight="bold">{escape(dataset)}</text>')
        svg.append(f'<text x="{middle:.2f}" y="429" text-anchor="middle" font-size="17">'
                   f'DAI higher on {count}/{len(group)}</text>')
        x += gap
    return "\n".join(svg + ["</g></svg>", ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", type=Path, help="Write paired PSNR differences as SVG")
    args = parser.parse_args(argv)
    reference = None
    reports = {}
    for method, expected in PUBLISHED.items():
        report = json.loads((BENCHMARKS / f"2026-04-17-{method}-summary.json").read_text())
        samples, scores = summarize(report)
        if {name: data["count"] for name, data in report.items()} != COVERAGE:
            raise ValueError(f"Unexpected dataset coverage for {method}. Expected {COVERAGE}")
        if reference is not None and samples != reference:
            raise ValueError("Benchmark methods scored different image sets")
        if tuple(round(scores[m], 4) for m in METRICS) != expected:
            raise ValueError(f"Incorrect published overall scores for {method}")
        reference = samples
        reports[method] = report
        print(f"{method.upper()}  {len(samples)} images  PSNR {scores['psnr']:.4f}  SSIM {scores['ssim']:.4f}")

    deltas = paired_deltas(reports["rdnet"], reports["dai"])
    for metric in METRICS:
        values = [row[metric] for group in deltas.values() for row in group.values()]
        wins = sum(value > 0 for value in values)
        print(f"{metric.upper()}  DAI higher on {wins}/{len(values)}  mean difference {fmean(values):+.4f}")
    if args.chart:
        args.chart.parent.mkdir(parents=True, exist_ok=True)
        args.chart.write_text(psnr_chart(deltas), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
