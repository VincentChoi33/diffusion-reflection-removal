import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

METHODS = ["input", "rdnet", "dai", "gt"]
DATASET_MAP = {
    "Real20": "test/real20_420",
    "Nature": "test/Nature",
    "SIR2-Wild": "test/SIR2/WildSceneDataset",
}


def open_img(path):
    with Image.open(path) as img:
        return img.convert("RGB")


def select_files(metrics_path, top_n=3):
    data = json.loads(Path(metrics_path).read_text())

    def rank(row):
        return float("inf") if row.get("exact_match") else row["psnr"]

    samples = sorted(data["samples"], key=rank, reverse=True)
    picks = []
    if samples:
        picks.append(samples[0]["file"])
    if len(samples) > 2:
        picks.append(samples[len(samples) // 2]["file"])
    if len(samples) > 1:
        picks.append(samples[-1]["file"])
    return list(dict.fromkeys(picks))[:top_n]


def result_index(directory):
    path = directory / "metrics.json"
    if not path.exists():
        return None  # Legacy layout with explicit --files and no report.
    samples = json.loads(path.read_text(encoding="utf-8"))["samples"]
    rows = {row["file"]: row for row in samples}
    if len(rows) != len(samples):
        raise ValueError(f"Duplicate entries in {path}")
    return rows


def filename(name):
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError(f"Expected a single filename: {name}")
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--rdnet-root", required=True)
    parser.add_argument("--dai-root", required=True)
    parser.add_argument("--dataset", choices=list(DATASET_MAP), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--files", nargs="*", default=None)
    args = parser.parse_args()

    roots = {"rdnet": Path(args.rdnet_root) / args.dataset, "dai": Path(args.dai_root) / args.dataset}
    reports = {method: result_index(root) for method, root in roots.items()}
    files = args.files or select_files(roots["rdnet"] / "metrics.json")
    ds_data = Path(args.data_root) / DATASET_MAP[args.dataset]
    rows = []
    for fname in files:
        paths = {"input": ds_data / "blended" / filename(fname)}
        targets = set()
        for method, directory in roots.items():
            index = reports[method]
            if index is not None and fname not in index:
                raise ValueError(f"No score for {fname} in {method}")
            row = index[fname] if index is not None else {}
            paths[method] = directory / "result" / filename(row.get("prediction_file", fname))
            targets.add(filename(row.get("target_file", fname)))
        if len(targets) != 1:
            raise ValueError(f"Conflicting references for {fname}")
        paths["gt"] = ds_data / "transmission_layer" / targets.pop()

        imgs = [open_img(paths[key]) for key in METHODS]
        target_h = max(img.height for img in imgs)
        row_imgs = []
        for img in imgs:
            if img.height != target_h:
                scale = target_h / img.height
                img = img.resize((max(1, round(img.width * scale)), target_h), Image.Resampling.BICUBIC)
            row_imgs.append(img)

        row_w = sum(img.width for img in row_imgs)
        row = Image.new("RGB", (row_w, target_h + 30), color=(255, 255, 255))
        # Draw labels on a separate strip. Even long names cannot overwrite pixels.
        header = Image.new("RGB", (row_w, 30), "white")
        draw = ImageDraw.Draw(header)
        x = 0
        for label, img in zip(METHODS, row_imgs):
            row.paste(img, (x, 30))
            draw.text((x + 4, 16), label, fill=(0, 0, 0))
            x += img.width
        draw.text((4, 1), fname, fill=(0, 0, 0))
        row.paste(header, (0, 0))
        rows.append(row)

    if not rows:
        raise SystemExit("No rows created")

    width = max(row.width for row in rows)
    height = sum(row.height for row in rows)
    canvas = Image.new("RGB", (width, height), color=(255, 255, 255))
    y = 0
    for row in rows:
        canvas.paste(row, (0, y))
        y += row.height

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


if __name__ == "__main__":
    main()
