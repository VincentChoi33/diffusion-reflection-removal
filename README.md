# Single-image reflection removal

Compare two public methods on 95 paired images, or explore the original conditional diffusion prototype. The image below shows the input, RDNet, Dereflection Any Image (DAI) and ground truth, in that order.

![Comparison on Real20](docs/assets/real20_targeted.png)

## Can you reproduce the score from the saved pixels?

Try the [synthetic CPU check](scripts/demo_exports.py) with Python 3.12. It uses
no model weights or photographs. The panels show **a mixture, the supplied
reflection layer and the reconstructed scene**.

![Synthetic window with reflected lights, the known reflection layer and the reconstruction using that layer.](docs/assets/synthetic-window.png)

```bash
python3.12 -m venv .venv-eval
. .venv-eval/bin/activate
python -m pip install -r requirements-eval.txt
out=$(mktemp -d)
python scripts/demo_exports.py --output "$out/demo"
python -m unittest -v test_exports
```

Open `$out/demo/preview.png` and `$out/demo/scores/summary.json`.

- **Known layer.** The input contains 65% scene and 35% reflection, rounded
  to 8-bit RGB. Subtract the supplied reflection and divide by 0.65. The
  largest reconstruction error is one level per channel in this fixture.
  The reflection is given, so this cannot measure a model's ability to infer it.
- **One-level error.** A second test deliberately changes every decoded
  reference channel by exactly one. MSE is 1 and PSNR must be 48.130804 dB.
  Re-encoding the prediction as a JPEG can change the pixels after scoring.
  Both external evaluators now reopen the saved PNG and score those pixels.

The [regression tests](test_exports.py) also check incomplete inputs, exact
matches, older comparison folders and a model-free DAI output stub.
The historical 95-pair comparison below uses separate, previously saved scores.

## Verify the saved comparison

DAI averaged **+0.6014 dB** over RDNet, but RDNet had higher PSNR on **41 of 95** images. DAI had higher SSIM on 65. Each bar below compares the two predictions for one file. Orange bars favor RDNet, green bars favor DAI.

![Paired PSNR differences. DAI scored higher on 11 of 20 Real20, 16 of 20 Nature and 27 of 55 SIR2-Wild images.](docs/assets/paired-psnr.svg)

Use Python 3.12 and the standard library to check the 20/20/55 split, match filenames, recompute averages and regenerate the chart from the saved April 17, 2026 scores. Open the SVG in a browser and hover over a bar for the filename and difference. This verifies the stored scores without running either model.

```bash
python scripts/verify_benchmarks.py --chart outputs/paired-psnr.svg
python -m unittest -v test_benchmarks
```

| Dataset | Count | RDNet PSNR | RDNet SSIM | DAI PSNR | DAI SSIM | Δ PSNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real20 | 20 | 24.1751 | 0.8189 | **25.2353** | **0.8367** | **+1.0601** |
| Nature | 20 | 26.3320 | 0.8367 | **27.0547** | **0.8421** | **+0.7227** |
| SIR2-Wild | 55 | 27.1827 | 0.9083 | **27.5731** | **0.9192** | **+0.3904** |

Across all 95 images, RDNet averaged 26.3704 dB PSNR and 0.8744 SSIM. DAI averaged 26.9718 dB and 0.8856 SSIM. These scores cover the two external methods only. See the [benchmark report](docs/benchmarks/2026-04-17-benchmark-report.md), [RDNet results](docs/benchmarks/2026-04-17-rdnet-summary.json), [DAI results](docs/benchmarks/2026-04-17-dai-summary.json) and comparison boards for [Nature](docs/assets/nature_targeted.png) and [SIR2-Wild](docs/assets/sir2_wild_targeted.png).

## Check the original model on CPU

The Swin encoder and decoder condition each denoising step on the input photograph. The tests use a smaller configuration and synthetic images to exercise pairing, gradients, a four-step reverse trajectory and a checkpoint round trip. No weights or datasets are required.

For the in-memory API, call `diffusion.sample(model, condition=batch)` with a normalized RGB batch shaped `[B, 3, H, H]` (H divisible by 8). This retains every step on CPU. Use the inference CLI below for long runs.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_reflection
```

## Training and inference

Provide at least two pairs of matching JPG, JPEG or PNG filenames in `data/real/blended/` and `data/real/transmission_layer/`. Set `REFLECTION_DATA_ROOT` for another location. Logs and checkpoints go under `REFLECTION_PROJECT_ROOT`, which defaults to the project directory. Training uses a seeded 90/10 split. To enable optional tracking, install `wandb` and set `WANDB_ENABLED=1`.

```bash
python test_dataloader.py
python train.py --batch-size 4 --epochs 100 --lr 2e-4
python train.py --resume checkpoints/best_model.pth --epochs 100
python inference.py --input example.jpg --checkpoint checkpoints/best_model.pth \
  --output_dir outputs/sample --save_interval 50
```

Use the resume command to continue an interrupted run. No pretrained checkpoint is included. Inference runs 1,000 steps on CPU, saving the input, intermediate images and a final image. See [historical prototype outputs](output/).

## External evaluations

Use separate environments following each upstream model's setup. For RDNet, run XReflection with [the evaluation configuration](configs/rdnet_eval.yml) and score its predictions with [collect_rdnet_results.py](scripts/collect_rdnet_results.py). For DAI, [run_dai_eval.py](scripts/run_dai_eval.py) needs the upstream checkout, its dependencies including `diffusers` and `transformers`, and model weights. Use [make_method_comparison.py](scripts/make_method_comparison.py) to build comparison boards. See [method notes](docs/latest-methods.md) for context.

[Original workflow notes and evaluation examples](https://github.com/VincentChoi33/diffusion-reflection-removal/blob/52867b5b126586f4ba7f7af1b598804810b56021/README.md) are preserved in the project history.

### Reading a new evaluation

- Use a new or empty `--output-root`. Supply one JPEG or PNG for every
  input and reference, paired by a unique filename stem. An incomplete
  pairing or missing RDNet prediction stops the run. The files present
  define the sample set. Use the separate 95-pair check for historical coverage.
- The sample key `file` stays the input filename. `target_file` identifies the
  reference and `prediction_file` identifies the lossless PNG under `result/`.
  The comparison script still reads old reports without those extra fields.
  Readers that previously opened `result/<file>` should use `prediction_file`.
- Each row records the predicted and scored sizes as `[width, height]`.
  Mismatched predictions use bicubic resizing to match the reference.
  Scores use decoded RGB, range 255 and a 7 × 7 SSIM window. Smaller
  references are rejected. The labelled comparison is for display only.
- An exact match has infinite PSNR. The JSON records `exact_match: true`
  and `psnr: null`. If any pair is exact, `avg_psnr` is also `null` and
  `exact_matches` gives the count. All samples contribute to mean SSIM.

## License

[Apache License 2.0](LICENSE).
