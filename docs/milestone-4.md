# Milestone 4 · Diffusion ×4

The adapter uses Stability AI's native Stable Diffusion ×4 Upscaler with
checkpoint revision `572c99286543a273bfd17fac263db5a77be12c4c`. Its model card
specifies CreativeML Open RAIL++-M. The loader verifies the three official
FP16 safetensors SHA-256 values and the pinned Git blobs for scheduler,
tokenizer, and model configuration. The exact hashes and package versions
appear in run provenance. [Model card and license](https://huggingface.co/stabilityai/stable-diffusion-x4-upscaler/tree/572c99286543a273bfd17fac263db5a77be12c4c)

StableSR documents PyTorch 1.12.1 and CUDA 11.7, while the project uses
PyTorch 2.7.1 and CUDA 12.8 on the RTX 4060 Laptop GPU. SUPIR's published
pipeline uses SDXL and a default minimum output resolution of 1024. The
native ×4 checkpoint ran successfully with the existing PyTorch build and
supported the smaller aligned validation crops. [StableSR setup](https://github.com/IceClear/StableSR#dependencies-and-installation) · [SUPIR inference settings](https://github.com/Fanghua-Yu/SUPIR#usage-of-supir)

## Reproduce

Use the existing CUDA PyTorch environment and the Milestone 2 LPIPS weights.

```bash
python -m pip install -e '.[diffusion,gan,lpips]'
hf download stabilityai/stable-diffusion-x4-upscaler \
  --revision 572c99286543a273bfd17fac263db5a77be12c4c \
  --include 'model_index.json' '*/*.json' 'tokenizer/merges.txt' '*/*.fp16.safetensors' \
  --local-dir models/pretrained/stability-x4

image-lab run --device cuda --case official-x4 --manifest "$VALID" \
  --edsr models/edsr-div2k-gpu/best.pt \
  --realesrgan models/pretrained/RealESRGAN_x4plus.pth \
  --diffusion models/pretrained/stability-x4 \
  --lr-crop 128 --diffusion-seed 42 --diffusion-seed 43 --diffusion-steps 12 \
  --sample 0801.png --sample 0831.png --sample 0838.png --sample 0845.png
```

The pipeline runs DDIM with an empty prompt, configurable input noise and
guidance, an explicit generator seed, FP16 model CPU offload, and tiled VAE
decoding. Use `--diffusion-source-blend` to preserve more of the bicubic preview.
The default source blend is zero. The adapter caps input at 128 LR pixels
per axis, pads the right and bottom to a multiple of eight, and crops the
output back to exact ×4 dimensions. Reported crops use LR coordinates
mapped to the same HR grid. All compared methods receive the same crop.

The per-image report includes PSNR, SSIM, LPIPS and LR reprojection
consistency. Between-seed comparisons also report RGB SSIM, LPIPS and the
fraction of pixels changing by at least 16 in any channel. These numeric
checks support visual inspection of object count, patterns, facial details,
geometry, and lettering.

## Completion report

The compatibility smoke test used an RTX 4060 Laptop GPU with 8 GiB of VRAM,
PyTorch 2.7.1+cu128, Diffusers 0.35.2, Transformers 4.49.0, and Accelerate
1.10.1. It verified 32→128, 64→256, and 128→512 square outputs.
A 128×128 LR crop with 12 steps reserved 1.14 GiB in the PyTorch allocator
during the standalone diffusion test. The threshold on smaller GPUs
remains unverified. Repeating seed 42 on the same market image crop
produced identical decoded RGB bytes. Seed 43 changed the decoded hash.
The standalone run also completed at a 1.25 GiB PyTorch allocator cap on
the same GPU. That cap excludes the CUDA context and display allocations.

The local controlled crops show why the seed comparison matters:

- **0801, penguin and rock.** Both seeds preserved the penguin's outline and
  flipper placement. The edges within the rock and a bright patch on the
  feathers changed across seeds.
- **0831, market lettering.** The large sign shapes remained in place.
  Smaller Korean characters on the green and yellow marks changed shape or
  became harder to read, and the texture on the sign and wrapping varied by seed.
- **0838, face detail.** The visible nasal contour stayed in place. The
  dark mark and nearby skin texture differed across outputs. This crop
  covers part of a face, so a full facial-identity assessment remains open.
- **0845, building geometry.** The two building silhouettes and perspective
  remained recognizable in the full 512-pixel result. The window grid
  softened and some of its fine subdivisions merged.

The visual evidence covers the listed crops, seeds, and checkpoint.

All 28 tests passed with the GAN, LPIPS, and CUDA diffusion weights enabled.
The benchmark contains four aligned 128→512 crops per track. The verification
pass matched the saved LR and HR pixels to the corresponding Milestone 2
frames at the recorded coordinates. It checked output dimensions, artifact
hashes, and comparison links for all twelve input pairs.

### Four-layer results

| Track | Model | PSNR | SSIM | LPIPS | LR PSNR | Seconds/crop |
|---|---|---:|---:|---:|---:|---:|
| controlled-x4 | bicubic | 29.74 | 0.8204 | 0.3120 | 41.77 | 0.003 |
| controlled-x4 | edsr | 30.26 | 0.8359 | 0.2483 | 47.04 | 0.028 |
| controlled-x4 | realesrgan | 26.96 | 0.7881 | 0.1882 | 32.90 | 0.321 |
| controlled-x4 | diffusion-s42 | 26.61 | 0.7256 | 0.1894 | 31.45 | 8.773 |
| controlled-x4 | diffusion-s43 | 26.74 | 0.7374 | 0.1753 | 31.55 | 8.390 |
| official-x4 | bicubic | 29.74 | 0.8203 | 0.3117 | 41.76 | 0.008 |
| official-x4 | edsr | 30.26 | 0.8358 | 0.2483 | 47.03 | 0.045 |
| official-x4 | realesrgan | 26.96 | 0.7883 | 0.1871 | 32.90 | 0.324 |
| official-x4 | diffusion-s42 | 26.61 | 0.7257 | 0.1893 | 31.46 | 9.027 |
| official-x4 | diffusion-s43 | 26.74 | 0.7374 | 0.1755 | 31.54 | 8.542 |
| realistic-x4 | bicubic | 27.64 | 0.7529 | 0.4684 | 44.00 | 0.005 |
| realistic-x4 | edsr | 27.71 | 0.7497 | 0.4208 | 48.29 | 0.030 |
| realistic-x4 | realesrgan | 26.44 | 0.7454 | 0.2266 | 31.26 | 0.322 |
| realistic-x4 | diffusion-s42 | 25.89 | 0.6773 | 0.2582 | 30.96 | 8.810 |
| realistic-x4 | diffusion-s43 | 26.17 | 0.7018 | 0.2779 | 31.43 | 8.603 |

### Seed stability

| Track | Between-seed SSIM | Between-seed LPIPS | Pixels changed by ≥16 | Peak reserved GiB |
|---|---:|---:|---:|---:|
| controlled-x4 | 0.7792 | 0.0992 | 10.94% | 1.18 |
| official-x4 | 0.7790 | 0.0990 | 10.98% | 1.18 |
| realistic-x4 | 0.7628 | 0.1112 | 10.92% | 1.18 |

Peak reserved memory includes the other models resident in the evaluation process.
EDSR led PSNR on all three tracks and SSIM on the two controlled tracks.
Bicubic led SSIM on the realistic track. Seed 43 gave diffusion the lowest
mean LPIPS on the two controlled tracks. Real-ESRGAN
had the lowest mean LPIPS on the realistic track. Fine-tuning was outside
this pretrained comparison. The internal test split remains reserved.

- [controlled-x4](../runs/04486cc155cc4614858bbc7f6e73143a/comparisons.html)
- [official-x4](../runs/9984c7d2abe0484d8c3b74d5ba81c28e/comparisons.html)
- [realistic-x4](../runs/f1db269823a74bb8869aa475c35e7fdc/comparisons.html)
