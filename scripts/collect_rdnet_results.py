"""Score local XReflection predictions against complete, paired datasets."""

import argparse
import re
from pathlib import Path

if __package__:
    from .evaluation import DATASET_MAP, evaluate, load_rgb
else:
    from evaluation import DATASET_MAP, evaluate, load_rgb


def latest_pred(sample_dir: Path):
    def key(path):
        match = re.search(r"epoch_(\d+)_step_(\d+)", path.name)
        return (int(match.group(1)), int(match.group(2))) if match else (-1, -1)

    preds = sorted(sample_dir.glob("*_clean_*.png"), key=key)
    if not preds:
        raise ValueError(f"Missing prediction for {sample_dir.name}")
    if len(preds) > 1 and key(preds[-1]) == key(preds[-2]):
        raise ValueError(f"Ambiguous latest prediction for {sample_dir.name}")
    return preds[-1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visualization-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", choices=list(DATASET_MAP), default=list(DATASET_MAP))
    args = parser.parse_args(argv)

    def prediction(dataset, source, _image):
        return load_rgb(latest_pred(args.visualization_root / dataset / source.stem))

    return evaluate(args.data_root, args.output_root, args.datasets, prediction)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Evaluation failed: {error}") from error
