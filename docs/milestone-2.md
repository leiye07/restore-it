# Milestone 2 · EDSR ×4

The compact EDSR model uses 32 feature channels, eight residual blocks,
configurable residual scaling, a long feature skip, and two ×2 PixelShuffle
stages. It consumes encoded sRGB normalized to [0, 1]. Inference uses overlapping
LR tiles with convolutional context, then clips and rounds once to RGB8.
Bicubic and EDSR receive the same LR image in each evaluation.

## Training

Install the PyTorch 2.7.1 build for your device, then install the training and
evaluation extras. For the CPU build on Linux, use the commands below. For an
NVIDIA CUDA 12.8 environment use the `cu128` PyTorch index in the first command.

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-verified.txt -e '.[training,lpips]'
export OMP_NUM_THREADS=4
```

Use the official 800-image train manifest and the original 100-image validation
manifest. Training uses ×4 bicubic pairs at 32×32 LR and 128×128 HR, with shared
flips and right-angle rotations. Validation uses one fixed center patch per
image for IDs 0801–0850. IDs 0851–0900 remain reserved. Pair caches are local
rebuildable files under `data/features/`.

```bash
image-lab train --train-manifest "$TRAIN" --validation-manifest "$VALID" \
  --output models/edsr-l1
```

The default is Adam at 1e-4, batch size 8, 50,000 optimizer steps, seed 42,
and a factor of 0.5 learning-rate decay at steps 25,000 and 40,000.
Configuration can change the step budget and batch size. Copy
`configs/edsr.json` to make separate runs for `l1`, `mse` and `l1-edge`.
The edge term uses L1 differences of horizontal and vertical first derivatives.
Use a distinct output directory for each loss.

Validation and checkpoint intervals default to 2,000 and 5,000 steps. The final
step also validates and checkpoints. `best.pt` is selected by mean RGB PSNR on
the fixed validation patches with a four-pixel border shave. A perfect patch is
capped at 120 dB for checkpoint selection. Pass `--resume` with the same manifests,
device, output path and resolved configuration. You may increase the step cap.
`latest.pt` stores model, optimizer and learning-rate scheduler state. The patch
draws depend only on the seed and step. Match the validation intervals across
runs when comparing checkpoint selection.

The output folder contains a resolved config, checkpoints, a JSONL step log,
and a final summary. The local MLflow store in `runs/mlflow/` records loss,
gradient norm, learning rate, validation PSNR and run parameters. Training
stops on nonfinite loss or gradient norms.

## Evaluation

Use the LPIPS weights from the README setup. Run the chosen checkpoint on each
fixed track. GPU evaluation places EDSR and LPIPS on CUDA when available.

```bash
image-lab run --manifest "$VALID" --case controlled-x4 --edsr models/edsr-l1/best.pt
image-lab run --manifest "$VALID" --case official-x4 --edsr models/edsr-l1/best.pt
image-lab run --manifest "$VALID" --case realistic-x4 --edsr models/edsr-l1/best.pt
```

Each report contains full-image crops, per-image scores, RGB PSNR/SSIM/LPIPS
means, runtime, and metric-by-metric improvements and failures. Evaluation
rejects an HR image whose decoded pixel fingerprint appears in the checkpoint’s
training set. Local generated and official MATLAB-generated LR remain separate.

For external paired tests, use the ×4 RealSR V3 test split or a curated
illustration set with aligned references. Arrange HR and LR sources with
identical relative stems and exact fourfold dimensions. Ingest both with
`--split test`. Use dataset names `realsr` and `realsr_lr`, or
`illustration_holdout` and `illustration_holdout_lr`.

```bash
image-lab run --case external-x4 --manifest "$EXTERNAL_HR" \
  --paired-lr-manifest "$EXTERNAL_LR" --edsr models/edsr-l1/best.pt
```

Retain the source release and usage terms in both manifests. Only use pairs
already registered to each other. The project reports RGB metrics and the
RealSR release also publishes Y-channel numbers. [RealSR official release](https://github.com/csjcai/RealSR)

## Completion report

The CPU suite passed 22 tests with LPIPS enabled. It covered forward and backward
passes for all losses, tiled inference, learning on a synthetic fixture,
checkpoint replay, split exclusion, and external pair alignment. On the resume
fixture, a 20-step run resumed to 40 steps matched the uninterrupted 40-step
weights and decoded inference bytes exactly.

The DIV2K audit passed for 800 training and 100 official validation images. All
three 400-step CPU pilots used the same seed, patch sampler, architecture and
validation subset. Loss means compare the first and last 50 optimizer steps
within each run. Compare loss variants using the shared validation PSNR because
the objectives have different units.

| Objective | First 50 mean loss | Last 50 mean loss | Best patch PSNR |
|---|---:|---:|---:|
| L1 | 0.13924 | 0.04261 | 25.0690 dB |
| MSE | 0.03435 | 0.00483 | 24.7547 dB |
| L1 + edge | 0.14584 | 0.04602 | 25.1321 dB |
| Bicubic | | | 26.3719 dB |

The reports and recordings are local under `reports/edsr-pilot/` and the
corresponding checkpoint directories under `models/`. Training uses
manifest `ad48a92247110d711fa8792399fcf57d132ff07b950f9c053655f26c58ee080c`.
Validation uses manifest
`6af776781d0a3369e915e82ad9df7bf7805d6acef15b79b2d0444d6804ac6563`.

A full-frame diagnostic of the 400-step L1 + edge checkpoint on the 50
local controlled validation pairs measured 25.7896 dB PSNR and 0.73239 SSIM.
Bicubic measured 26.7196 dB and 0.77468 on the same inputs. Bicubic led on
both metrics for all 50 pairs. This diagnostic omitted LPIPS. It motivated
the longer run with the same compact model, data, and patch size.

The 6,000-step CUDA follow-up used L1 + edge on an RTX 4060 Laptop GPU
with PyTorch 2.7.1+cu128. Fixed-patch validation PSNR reached 26.4097 dB
at step 2,000, 26.5352 dB at step 4,000, and 26.8216 dB at step 6,000.
The last checkpoint had the highest validation PSNR. Its SHA-256 is
`6031c2261f87902fbfc740208ddc0577b6127e16ef3d105d39053102b2d9034f`.
The default 50,000-step budget remains available in `configs/edsr.json`.

On the local controlled track, EDSR improved PSNR and LPIPS on all 50
images, while bicubic scored higher on SSIM for 0802 and 0843. The crop for
0802 shows more visible fruit texture in EDSR and illustrates how a crop
can look sharper even when whole-image SSIM falls. On the realistic track,
EDSR improved PSNR on 48 images and LPIPS on 49. SSIM split evenly
between the two methods. The two PSNR regressions were 0802 and 0838,
with the larger regression on 0838 at 0.27 dB.

The internal test subset stays reserved. The public RealSR V3 download
returned a quota error, and a paired illustration holdout was unavailable.
External pair ingestion and geometry checks were exercised on a fixture.
[RealSR release](https://github.com/csjcai/RealSR)

### Full-frame validation scores

Each track used DIV2K IDs 0801–0850. The saved LR, HR and bicubic pixels
matched the frozen Milestone 1 runs. PSNR and SSIM use four-pixel shave
and RGB scores. LPIPS used the same CUDA scorer for both methods.
Adapter times were measured on the local machine while evaluations were
running and describe this execution.

| Track | Method | PSNR | SSIM | LPIPS | Upscale time per image |
|---|---|---:|---:|---:|---:|
| controlled-x4 | bicubic | 26.7196 dB | 0.77468 | 0.32005 | 40.7 ms |
| controlled-x4 | edsr | 27.3407 dB | 0.79619 | 0.24882 | 398.0 ms |
| official-x4 | bicubic | 26.7182 dB | 0.77460 | 0.31995 | 34.0 ms |
| official-x4 | edsr | 27.3390 dB | 0.79611 | 0.24860 | 380.2 ms |
| realistic-x4 | bicubic | 24.9302 dB | 0.68574 | 0.46425 | 35.6 ms |
| realistic-x4 | edsr | 25.1194 dB | 0.68676 | 0.40908 | 404.6 ms |

Local comparison reports

- [controlled-x4](../runs/25e3641751124c7a8e90cf76caaf0e8d/comparisons.html)
- [official-x4](../runs/d2516546f56c40e387770d449981061d/comparisons.html)
- [realistic-x4](../runs/39a53dc6757c4aa8b8a4baacaf0be068/comparisons.html)

The run verifier checked all 150 paired outputs, saved artifact hashes, and report links.
