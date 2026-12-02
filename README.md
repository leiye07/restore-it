# Image Lab — Milestone 0

CPU-first foundations for image restoration and single-image super-resolution.
Super-resolution enlarges the existing frame for display/print. It does not expand the scene.
Preserve identity, geometry and readable text; improved texture must not become invented content.

## Scope

Milestone 0 includes environment setup, content-addressed original images, immutable
versioned manifests, provenance, explicit dataset splits, integrity audits, CI, and a
Stage 1 handoff. There are no model implementations, training loops, degradation
pipelines, metric implementations or inference results in this release.
The previous roadmap text was unavailable; this boundary was confirmed by the user.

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
`requirements-verified.txt` first; it records the dependency used for this delivery.
The package metadata allows compatible Pillow versions, but canonical pixel decoding
can differ across versions. Every manifest records its decoder version.

## Acquire the first real dataset

Use the official DIV2K source: https://data.vision.ee.ethz.ch/cvl/DIV2K/
Download and extract the training HR and validation HR archives outside the experiment
workspace. Exact source URLs and expected counts are in `configs/datasets.json`.
The official dataset is for academic research; image copyright stays with its owners.
No real dataset is bundled or downloaded by setup. Archive checksums are unknown,
so no upstream checksum verification is claimed. Ingestion computes local SHA-256.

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
quality certification. Check the full 800/100 DIV2K counts before meaningful experiments.
The seed is recorded for downstream use; ingestion performs no randomized splitting.

## Structure

```text
configs/                 dataset registry and experiment policy
src/image_lab/core.py    ingestion, hashing, immutable manifests, audits
src/image_lab/cli.py     command-line interface
tests/                   integrity, reproducibility and split leakage tests
docs/                    storage decisions and Stage 1 entry checklist
.github/workflows/       CPU CI
```

Generated directories, excluded from Git:

| Directory | Purpose |
|---|---|
| data/raw | Optional locally acquired source archives; never rewritten |
| data/objects | Original image bytes keyed by SHA-256, without extension |
| data/manifests | JSON files named by canonical manifest hash |
| data/features | Future deterministic derived arrays; empty in Milestone 0 |
| runs | Resolved experiment configuration, provenance and logs |
| models | Future checkpoints with source and weight hashes |
| reports | Environment snapshot, future measurements and visual reviews |

Pillow identifies stored images by their headers; extensions are unnecessary.
The source files are never modified. Content deduplication is based on original-byte
hashes; leakage checking also compares EXIF-oriented RGB pixel hashes.
Near-duplicates, crops, recompressed JPEGs and photographs of the same scene can evade
exact hashing and require a later group/near-duplicate review before a large study.
Run ingestion serially: concurrent writers to different splits are not supported.

## Next

Read `docs/milestone-0.md` and `docs/stage-1-handoff.md` before implementing Stage 1.
Configurations specify future behavior; the Milestone 0 CLI does not execute those
experiment settings. Dataset registration is explicit through CLI provenance fields.
