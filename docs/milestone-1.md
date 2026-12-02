# Milestone 1 ×4 super-resolution baseline

Each run selects one track and one immutable source manifest. All adapters in a
run see the same saved LR input and aligned HR reference. The selected objects
are checked against their SHA-256 hashes. Use `image-lab audit --require-ready`
to verify the workspace across splits before running on DIV2K.

## Pair generation and color

Apply EXIF orientation and verify the oriented size against the manifest.
Convert embedded ICC profiles to sRGB with relative colorimetric intent. Treat
untagged RGB, grayscale and palette values as sRGB. Composite alpha over white
in encoded sRGB. Save derived images as RGB8 and drop source metadata. High-bit-depth
grayscale, untagged CMYK and invalid or incompatible ICC profiles fail the run.

Anchor the HR crop at the top left and trim only the right and bottom to reach
dimensions divisible by four. The controlled x4 implementation uses a separable
antialiased Keys cubic kernel (a = -0.5), pixel-center alignment, symmetric
extension, and final RGB8 quantization. Comparing this implementation with the
official MATLAB-generated LR across all 100 validation pairs yielded matching
dimensions for every image. Across 53,156,790 RGB
channel values, 10.14% differed and the maximum absolute difference was 10
in RGB8 code values. The `official-x4` case verifies the official LR archive's
SHA-256 and uses its exact decoded RGB values. Each pair record retains the
original LR archive member and its SHA-256.

The realistic track first blurs the reference with Pillow GaussianBlur. After the
same bicubic reduction, add independent Gaussian noise in 8-bit code values, round
and clip, then JPEG encode and decode with 4:2:0 chroma subsampling. The first 64 bits
of SHA-256 over canonical JSON `[run_seed, sample_id]` seed NumPy PCG64. Pair assets
inherit their source split. They are persisted with hashes in each run.

## Evaluation

All three Pillow adapters enlarge exactly ×4 and must produce the reference grid.
Shave four pixels on each side before each metric. PSNR uses joint RGB MSE in
[0, 1] with peak 1. SSIM uses float64 population moments over valid 7×7 uniform
windows, K1 = 0.01 and K2 = 0.03, and averages across windows and channels.
LPIPS uses the official v0.1 SqueezeNet implementation with aligned RGB in
[-1, 1] and requires at least 32 pixels per axis after shaving. The package pins
the LPIPS implementation and records both weight digests and the scoring environment.
[Official LPIPS implementation](https://github.com/richzhang/PerceptualSimilarity)

Per-image wall time covers only the adapter call. Run provenance records overall
wall time, including metrics and artifact writes. Aggregation gives each image equal
weight. The JSON string `"inf"` represents perfect PSNR, including an arithmetic mean
with a perfect match. The report uses an aligned center crop up to 192×192, with
links to the full-size images. The LR display uses nearest-neighbor enlargement.

Image bytes and scores are expected to reproduce with the same config, manifest,
package source and dependency versions. Run IDs and timings vary. Run outputs
publish together after all samples complete. The manifest and its original objects
remain necessary for reproduction.

Synthetic fixtures verify execution and measurement plumbing. Real-data reports
serve as the basis for judging reconstruction quality and visual fidelity.
