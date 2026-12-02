# Restore It · Image Lab

CPU-first foundations for image restoration and single-image super-resolution.
Super-resolution enlarges the existing frame for display/print. It does not expand the scene.
Preserve identity, geometry and readable text.

[Milestone 2 adds EDSR training and evaluation](docs/milestone-2.md), including
checkpoint resume, three loss variants, and comparisons with bicubic.
[Milestone 3 evaluates Real-ESRGAN](docs/milestone-3.md) with official pretrained
weights, aligned comparisons and source consistency checks.
[Milestone 4 evaluates seeded diffusion](docs/milestone-4.md) against all three
earlier layers on the same image crops.

## Scope

Milestone 1 compares bicubic, bilinear and Lanczos interpolation at ×4 on fixed
locally generated controlled and realistic degradation tracks, plus the official
DIV2K bicubic LR track. Each run uses a frozen source
manifest and saves aligned images, reference metrics, runtime, crop comparisons,
and provenance. See [section 9 of the implementation roadmap](docs/implementation.md#9-milestone-1--bicubic-baseline).

## Quick start

Python 3.11 or newer; no GPU, API keys, database or cloud account required.
Run from this directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
image-lab init
image-lab doctor
```

On Windows use `.venv\Scripts\activate`. For stricter reproduction, install
`requirements-verified.txt` first; it pins the versions used for local verification.
The package metadata allows compatible Pillow versions, but canonical pixel decoding
can differ across versions. Every manifest records its decoder version.

## Acquire the first real dataset

Use the official DIV2K source: https://data.vision.ee.ethz.ch/cvl/DIV2K/
Download and extract the training HR and validation HR archives outside the experiment
workspace. Exact source URLs and expected counts are in `configs/datasets.json`.
The official dataset is for academic research; image copyright stays with its owners.
Setup leaves data acquisition to the user. Before unpacking, compare the archive
SHA-256 values with the TensorFlow Datasets registry values in `configs/datasets.json`.
Ingestion separately hashes each original image.

```bash
image-lab ingest /absolute/downloads/DIV2K_train_HR \
  --dataset div2k --split train \
  --source-url https://data.vision.ee.ethz.ch/cvl/DIV2K/ \
  --license-note 'Academic research only; original owners retain copyrights'
image-lab ingest /absolute/downloads/DIV2K_valid_HR \
  --dataset div2k --split validation \
  --source-url https://data.vision.ee.ethz.ch/cvl/DIV2K/ \
  --license-note 'Academic research only; original owners retain copyrights'
image-lab audit --require-ready
```

Use `image-lab --root /absolute/experiment ...` to select a separate workspace.
Preserve official train/validation membership. Do not divide patches randomly across
splits. Future crops, degradations and augmentations inherit their parent's split.
A user-owned real-world holdout belongs in `test`; its source URL can be a local
provenance identifier. Do not tune on it. No public DIV2K test HR is assumed available.

`audit --require-ready` requires at least one training and validation image plus
valid checksums; it is a minimum infrastructure gate, not a dataset-size or scientific
quality certification. Verify 800 train names (`0001.png` through `0800.png`) and 100 validation
names (`0801.png` through `0900.png`) in the respective manifests before reporting DIV2K results.
The seed is recorded for downstream use; ingestion performs no randomized splitting.

## Run the ×4 benchmark

Use the manifest hash from the validation ingest command (the filename without
`.json`). Run one case per invocation. For experiments in a separate workspace,
put `--root /absolute/experiment` before `run`. The config path resolves relative
to the shell's working directory.

Install the LPIPS metric and cache the official SqueezeNet weights once.
The benchmark checks the hashes of the backbone and the LPIPS calibration weights.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.7.1' 'torchvision==0.22.1'
python -m pip install -e '.[lpips]'
export TORCH_HOME="$(pwd)/models/torch-cache"
mkdir -p "$TORCH_HOME/hub/checkpoints"
curl --fail --location https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth \
  --output "$TORCH_HOME/hub/checkpoints/squeezenet1_1-b8a52dc0.pth"

MANIFEST_ID=replace_with_validation_manifest_hash
image-lab run --manifest "$MANIFEST_ID" --case controlled-x4
image-lab run --manifest "$MANIFEST_ID" --case realistic-x4
```

The official validation manifest retains all 100 original members. By default the
runner selects IDs 0801–0850 from it. After freezing choices, pass
`--div2k-subset internal-test` to evaluate IDs 0851–0900 from the same manifest.
Each derived asset retains the source split. Reserve unpaired user images for
independent visual review.

The controlled track uses a local antialiased bicubic implementation. The realistic
track adds blur, seeded Gaussian noise and JPEG compression. Run the official LR
track separately by placing the official `DIV2K_valid_LR_bicubic_X4.zip` archive in
`data/raw/` or passing `--official-lr-archive /path/to/archive.zip`.

```bash
image-lab run --manifest "$MANIFEST_ID" --case official-x4
```

This case verifies the archive checksum and uses its exact decoded RGB inputs.
The project applies the same RGB metrics to all tracks. Edit a copy of
`configs/experiment.json` and pass it with `--config` to change track parameters
for a new experiment. `--skip-lpips` leaves LPIPS unmeasured.

The CLI prints the completed run directory. Open `comparisons.html` there and
click panels to inspect the saved images at full resolution. Use `per-image.json`
for image-level measurements, `aggregate.json` for method means, and
`provenance.json` to verify the run inputs and artifact hashes.

## Storage and implementation

| Path | Purpose |
|---|---|
| `configs/` | Dataset registry and runnable experiment cases |
| `src/image_lab/` | Ingestion, preprocessing, CPU baselines, metrics and CLI |
| `data/raw/` | Optional source archives |
| `data/objects/` | Original image bytes keyed by SHA-256 |
| `data/manifests/` | Immutable manifests named by canonical SHA-256 |
| `runs/` | Derived PNGs, metrics, comparisons and run provenance |
| `reports/` | Environment snapshot from `image-lab doctor` |
| `data/features/`, `models/` | Rebuildable training pairs and local EDSR checkpoints |

Pillow identifies stored images by their headers. Ingestion preserves original
bytes and checks leakage using exact EXIF-oriented RGB pixel hashes. Near-duplicates,
crops, recompressed images and related captures can evade exact hashing. Run
ingestion serially.

See [Milestone 1 experiment details](docs/milestone-1.md) for color handling,
alignment, metric definitions and reproducibility.
