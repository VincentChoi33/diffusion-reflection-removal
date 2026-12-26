"""Shared, model-independent export and scoring for the two external evaluators."""

import json
import unicodedata
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

DATASET_MAP = {
    "Real20": "test/real20_420",
    "Nature": "test/Nature",
    "SIR2-Wild": "test/SIR2/WildSceneDataset",
}


def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def image_index(directory):
    files = {}
    output_names = set()
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png"}:
            if suffix in Image.registered_extensions():
                raise ValueError(f"Unsupported image format: {path.name}. Use JPEG or PNG.")
            continue
        # PNG names must stay unique on case-insensitive or normalizing filesystems too.
        key = unicodedata.normalize("NFC", path.stem).casefold()
        if key in output_names:
            raise ValueError(f"Ambiguous image stem {path.stem} in {directory}")
        output_names.add(key)
        files[path.stem] = path
    return files


def pairs(directory):
    inputs = image_index(directory / "blended")
    targets = image_index(directory / "transmission_layer")
    if not inputs:
        raise ValueError(f"No input images in {directory}")
    missing = inputs.keys() ^ targets.keys()
    if missing:
        raise ValueError(f"Unpaired images in {directory}: {', '.join(sorted(missing))}")
    return [(image, targets[stem]) for stem, image in inputs.items()]


def make_concat(input_img, pred_img, gt_img):
    images = [input_img, pred_img, gt_img]
    height = max(image.height for image in images)
    images = [
        image
        if image.height == height
        else image.resize(
            (max(1, round(image.width * height / image.height)), height), Image.Resampling.BICUBIC
        )
        for image in images
    ]
    canvas = Image.new("RGB", (sum(image.width for image in images), height + 28), "white")
    draw = ImageDraw.Draw(canvas)
    x = 0
    for label, image in zip(("input", "prediction", "gt"), images):
        canvas.paste(image, (x, 28))
        draw.text((x + 6, 6), label, fill="black")
        x += image.width
    return canvas


def export_sample(directory, source, target, image, prediction, reference):
    original_size = prediction.size
    if original_size != reference.size:
        prediction = prediction.resize(reference.size, Image.Resampling.BICUBIC)

    # The benchmark key is the input filename. The scored pixels always live
    # in a PNG, even when the input was a JPEG. Reopen it before scoring.
    result = directory / "result" / f"{source.stem}.png"
    prediction.save(result, format="PNG")
    saved = load_rgb(result)
    observed = np.asarray(saved)
    if not np.array_equal(observed, np.asarray(prediction)):
        raise ValueError(f"Prediction did not round-trip for {source.name}")

    expected = np.asarray(reference)
    exact = np.array_equal(expected, observed)
    psnr = None if exact else float(peak_signal_noise_ratio(expected, observed, data_range=255))
    ssim = float(structural_similarity(expected, observed, channel_axis=2, data_range=255, win_size=7))
    make_concat(image, saved, reference).save(directory / "concat" / result.name)
    return {
        "file": source.name,
        "target_file": target.name,
        "prediction_file": result.name,
        "prediction_size": list(original_size),
        "scored_size": list(saved.size),
        "psnr": psnr,
        "ssim": ssim,
        "exact_match": exact,
    }


def summarize(rows):
    if not rows:
        raise ValueError("Cannot report an empty evaluation")
    exact = sum(row["exact_match"] for row in rows)
    return {
        "count": len(rows),
        "exact_matches": exact,
        # An exact match has infinite PSNR. Never silently drop that row or
        # replace its infinite value with a finite cap in the arithmetic mean.
        "avg_psnr": None if exact else fmean(row["psnr"] for row in rows),
        "avg_ssim": fmean(row["ssim"] for row in rows),
        "samples": rows,
    }


def write_report(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate(data_root, output_root, datasets, predict, *, progress=None, layout=DATASET_MAP):
    """Only publish a complete run. predict receives dataset, input path and RGB image."""
    output = Path(output_root)
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise FileExistsError(f"Choose a new or empty output directory: {output}")
    if not datasets or len(set(datasets)) != len(datasets):
        raise ValueError("Select each dataset exactly once")
    plan = {key: pairs(Path(data_root) / layout[key]) for key in datasets}

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "run"
        summary = {}
        for dataset, samples in plan.items():
            directory = staging / dataset
            (directory / "result").mkdir(parents=True)
            (directory / "concat").mkdir()
            rows = []
            for source, target in progress(samples, desc=dataset) if progress else samples:
                reference = load_rgb(target)
                if min(reference.size) < 7:
                    raise ValueError(f"{target.name}: SSIM requires at least 7 x 7 pixels")
                image = load_rgb(source)
                prediction = predict(dataset, source, image)
                rows.append(export_sample(directory, source, target, image, prediction, reference))
            summary[dataset] = summarize(rows)
            write_report(directory / "metrics.json", summary[dataset])
        write_report(staging / "summary.json", summary)
        staging.rename(output)
    return summary
