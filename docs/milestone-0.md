# Milestone 0 decisions and contracts

## Data and feature storage

Keep image tensors out of a tabular online feature store. This experiment uses local
files and JSON manifests: fewer services to operate and sufficient reproducibility
for offline image experiments. A blob store can later mirror the same relative keys.
No Feast, vector database, MLflow server or mandatory Docker dependency is needed.
Back up objects and manifests together; a manifest alone cannot reconstruct pixels.

Original objects retain all source bytes, including color profiles and metadata.
The duplicate detector converts to EXIF-oriented RGB only for comparison. It does
not color-manage, normalize, resize, crop or alter the stored source. Stage 1 must
make its color conversion explicit, especially for alpha, grayscale and high-bit-depth
images. Image dimensions in manifests describe the oriented image.

## Derived data contract for Stage 1

A future derived asset key must be SHA-256 of canonical JSON containing:

- Parent image SHA-256 and parent sample/group identifier.
- Operation name, version, parameters, random seed and library versions.
- Color conversion, numeric dtype/range and crop coordinates.

Store arrays under `data/features/<key>/` with metadata alongside them. Use `.npy`
without pickle for individual arrays or a documented chunked format if needed.
Do not cache neural embeddings until an experiment actually consumes them.
Every LR/HR pair records both object hashes, scale, degradation recipe and inherited
split. Restoration pairs keep frame dimensions; SR pairs keep scene extent and
use exact integer dimensions after a documented divisible-by-scale crop.
The cache contract is specified here; feature generation is deliberately deferred.

## Experiment and evaluation contract

Every future run records a resolved config, config hash, manifest hashes, code commit
(or source snapshot hash), dependency versions, seed, device, checkpoint SHA-256,
wall time and output hashes. CPU and GPU numerical results need not be bit-identical.
No final quality thresholds are claimed before a baseline exists.

PSNR/SSIM require paired, registered reference images and explicit channel/range,
border policy and implementation version. Never treat an unpaired real photo as
having a reference score. Human comparison checks source identity, geometry, text,
faces and invented detail at matched output size. Future perceptual metrics supplement
these checks; they do not prove fidelity.

## Dataset policy

Start with official DIV2K HR train/validation. Generate controlled restoration and
SR degradations only in Stage 1. Keep official bicubic LR separate from locally
created LR; Pillow bicubic is not a claim of MATLAB benchmark equivalence.
Add Flickr2K or real paired restoration datasets only when a later milestone needs
them, with their own provenance, permissions and split checks. The two task types
must have separate evaluation cases even if they share clean source images.

## Operational limits

Whole-image RGB decoding is required for exact pixel comparison; ingestion is
serial and not designed for untrusted or extremely large images. Pillow's default
image-size protections remain enabled. Unsupported file types are skipped; invalid
supported images fail ingestion before manifest creation. Interrupted writes can
leave unreferenced objects, which are harmless; no automatic garbage collection runs.
Existing objects are not overwritten if their checksum is wrong. A readiness failure
returns a nonzero CLI exit code. No real dataset or GPU validation has run in delivery.
