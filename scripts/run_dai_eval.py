import argparse
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .evaluation import DATASET_MAP, evaluate
else:
    from evaluation import DATASET_MAP, evaluate


def load_upstream_modules(dai_root: Path):
    sys.path.insert(0, str(dai_root.resolve()))
    from DAI.controlnetvae import ControlNetVAEModel
    from DAI.decoder import CustomAutoencoderKL
    from DAI.pipeline_all import DAIPipeline

    return ControlNetVAEModel, CustomAutoencoderKL, DAIPipeline


def pil_to_tensor(img, device):
    import torch

    arr = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def tensor_to_pil(pred: np.ndarray) -> Image.Image:
    if pred.ndim != 3 or pred.shape[-1] != 3 or not np.isfinite(pred).all():
        raise ValueError("Expected a finite H x W x 3 prediction")
    pred = ((pred + 1) / 2).clip(0.0, 1.0)
    pred = (pred * 255).astype(np.uint8)
    return Image.fromarray(pred)


def build_predictor(args):
    # No model imports, allocation or downloads during CLI parsing and pair validation.
    import torch
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import AutoTokenizer, CLIPTextModel

    ControlNetVAEModel, CustomAutoencoderKL, DAIPipeline = load_upstream_modules(Path(args.dai_root))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    controlnet = ControlNetVAEModel.from_pretrained(
        args.hf_model, subfolder="controlnet", torch_dtype=dtype
    ).to(device)
    unet = UNet2DConditionModel.from_pretrained(args.hf_model, subfolder="unet", torch_dtype=dtype).to(
        device
    )
    vae_2 = CustomAutoencoderKL.from_pretrained(args.hf_model, subfolder="vae_2", torch_dtype=dtype).to(
        device
    )
    vae = AutoencoderKL.from_pretrained(args.hf_model, subfolder="vae").to(device)
    text_encoder = CLIPTextModel.from_pretrained(args.hf_model, subfolder="text_encoder").to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.hf_model, subfolder="tokenizer", use_fast=False)
    pipeline = DAIPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        controlnet=controlnet,
        safety_checker=None,
        scheduler=None,
        feature_extractor=None,
        t_start=0,
    ).to(device)

    def predict(input_img):
        resolution = None if max(input_img.size) < 768 else 0
        pred = pipeline(
            image=pil_to_tensor(input_img, device),
            prompt="remove glass reflection",
            vae_2=vae_2,
            processing_resolution=resolution,
        ).prediction[0]
        return tensor_to_pil(pred)

    return predict


def main(argv=None):
    from tqdm import tqdm

    parser = argparse.ArgumentParser()
    parser.add_argument("--dai-root", required=True, help="Path to the Dereflection-Any-Image clone")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--datasets", nargs="+", choices=list(DATASET_MAP), default=list(DATASET_MAP))
    parser.add_argument("--hf-model", default="sjtu-deepvision/dereflection-any-image-v0")
    args = parser.parse_args(argv)

    @lru_cache(maxsize=1)
    def predictor():
        return build_predictor(args)

    def predict(_dataset, _source, image):
        return predictor()(image)

    return evaluate(args.data_root, args.output_root, args.datasets, predict, progress=tqdm)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Evaluation failed: {error}") from error
