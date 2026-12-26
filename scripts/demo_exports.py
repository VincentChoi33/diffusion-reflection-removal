"""Create two controlled RGB fixtures and exercise the real evaluation writer."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

if __package__:
    from .evaluation import evaluate, load_rgb, write_report
else:
    from evaluation import evaluate, load_rgb, write_report


def chart():
    """A high-frequency target exposes damage from another JPEG encode."""
    y, x = np.indices((128, 192))
    rgb = np.stack((25 + 189 * x / 192, 18 + 195 * y / 128, 175 - 110 * x / 192 + 40 * y / 128), axis=2)
    stripe = (x // 3 + 2 * y // 5) % 2 == 1
    rgb[(y < 40) & stripe] = [244, 112, 26]
    rgb[(y < 40) & ~stripe] = [7, 61, 83]
    radius2 = (x - 51) ** 2 + (y - 81) ** 2
    for radius, color in [(28, (225, 103, 45)), (21, (230, 232, 218)), (12, (16, 55, 67))]:
        rgb[radius2 < radius**2] = color
    rgb[(x > 99) & (x < 180) & (y > 53) & (y < 106) & ((x + 2 * y) % 12 < 4)] = [18, 65, 87]
    return np.rint(rgb).astype(np.uint8)


def layers():
    """Two analytic color fields. All positions and intensities are synthetic."""
    y, x = np.indices((256, 448))
    t = np.minimum(y / 180, 1)[..., None]
    scene = (1 - t) * np.array([66, 155, 173]) + t * np.array([252, 208, 144])
    scene[(x - 315) ** 2 + (y - 76) ** 2 < 35**2] = [255, 241, 187]
    ridge = 117 + 23 * np.sin(x / 48) + 11 * np.cos(x / 21) + 5 * np.sin(x / 9)
    scene[y > ridge] = [87, 135, 134]
    scene[y > 150 - 20 * np.cos(x / 47) + 4 * np.sin(x / 13)] = [33, 99, 106]
    lake = y > 170
    scene[lake] = [62, 142, 151]
    scene[lake & (abs(x - 315) < 28 + ((y * 7) % 23)) & (y % 7 < 2)] = [248, 191, 105]
    for i in range(13):
        px = 9 + 23 * i
        py = 154 - (i * 37 % 29)
        block = (x >= px) & (x < px + 19) & (y >= py) & (y <= 172)
        scene[block] = [21, 61, 73]
        scene[block & ((x - px) % 6 < 3) & ((y - py) % 8 < 4) & (y > py + 1)] = [251, 190, 104]
    scene[y > 218 + x / 9 - 8 * np.sin(x / 37)] = [15, 54, 61]
    glass = np.full(scene.shape, (32, 44, 55), dtype=np.uint8)
    slant = y + 0.33 * x
    for start in (64, 151, 238):
        glass[(abs(slant - start) < 18) & (x > 36) & (x < 415)] = [141, 110, 85]
        glass[(abs(slant - start) < 11) & (x > 41) & (x < 409)] = [255, 235, 193]
    glass[(x + y // 7) % 150 < 9] = [13, 17, 24]
    return np.rint(scene).astype(np.uint8), glass


def generate(root):
    raw = root / "blended"
    targets = root / "transmission_layer"
    raw.mkdir()
    targets.mkdir()
    clean, glass = layers()
    # Integer form of round(0.65 * clean + 0.35 * glass).
    mixture = (65 * clean.astype(int) + 35 * glass.astype(int) + 50) // 100
    Image.fromarray(clean).save(targets / "window.png")
    Image.fromarray(glass).save(root / "known-layer.png")
    Image.fromarray(mixture.astype(np.uint8)).save(raw / "window.png")
    Image.fromarray(chart()).save(targets / "chart.jpg", quality=96, subsampling=0)
    chart_rgb = np.asarray(load_rgb(targets / "chart.jpg"), dtype=int)
    Image.fromarray((chart_rgb * 0.8 + 40).astype(np.uint8)).save(
        raw / "chart.jpg", quality=96, subsampling=0
    )

    def controlled_prediction(_dataset, source, image):
        if source.name == "chart.jpg":
            # This is an analytic control, deliberately built from the reference.
            values = np.where(chart_rgb == 255, 254, chart_rgb + 1)
        else:
            # Only the observed mixture and the supplied layer enter the inverse.
            observed = np.asarray(image, dtype=int)
            known = np.asarray(load_rgb(root / "known-layer.png"), dtype=int)
            values = np.clip((100 * observed - 35 * known + 32) // 65, 0, 255)
        return Image.fromarray(values.astype(np.uint8))

    report = evaluate(
        root, root / "scores", ["Synthetic"], controlled_prediction, layout={"Synthetic": "."}
    )
    rows = {row["file"]: row for row in report["Synthetic"]["samples"]}
    if not math.isclose(rows["chart.jpg"]["psnr"], 20 * math.log10(255), abs_tol=1e-9):
        raise ValueError("Unit-error calibration failed")
    result = np.asarray(load_rgb(root / "scores/Synthetic/result/window.png"), dtype=int)
    error = np.abs(result - clean.astype(int))
    if error.max() > 1:
        raise ValueError("The inverse exceeded the known quantization bound")
    views = [np.asarray(load_rgb(raw / "window.png")), glass, result.astype(np.uint8)]
    Image.fromarray(np.concatenate(views, axis=1)).save(root / "preview.png")
    write_report(
        root / "controls.json",
        {
            "synthetic": True,
            "model_used": False,
            "known_layer_percent": 35,
            "window_max_byte_error": int(error.max()),
            "chart_expected_mse": 1,
            "chart_expected_psnr_db": 20 * math.log10(255),
        },
    )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new demo directory")
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        parser.error("Choose a new demo directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        work = Path(temp) / "demo"
        work.mkdir()
        rows = generate(work)
        work.rename(args.output)
    print("Synthetic controls only. No model was used.")
    print(f"One-level RGB error | PSNR {rows['chart.jpg']['psnr']:.6f} dB | expected MSE 1")
    print(f"Known reflection layer | PSNR {rows['window.png']['psnr']:.4f} dB | max error <= 1 level")
    print("Mixture, supplied layer, reconstruction:", args.output / "preview.png")
    print("Scores:", args.output / "scores/summary.json")


if __name__ == "__main__":
    main()
