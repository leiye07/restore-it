# Milestone 3 · Real-ESRGAN ×4

The adapter runs the official RealESRGAN_x4plus RRDBNet EMA weights with
Spandrel 0.4.1 and PyTorch 2.7.1. It performs RGB ×4 reconstruction on
128-pixel LR tiles with 32 pixels of context per side. CUDA uses FP16.
The adapter crops each tile to its original footprint. Face enhancement
is disabled. [Official project and BSD-3-Clause license](https://github.com/xinntao/Real-ESRGAN/blob/fa4c8a03ae3dbc9ea6ed471a6ab5da94ac15c2ea/LICENSE)

The checkpoint comes from release v0.1.0, tag revision
`4c05b20cb30aded73ed3731848a9fbbf70c7c0ac`. The registered upstream
architecture revision is `fa4c8a03ae3dbc9ea6ed471a6ab5da94ac15c2ea`.
Checkpoint SHA-256 is
`4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1`.
[Official checkpoint](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth)

```bash
python -m pip install -e '.[gan,lpips]'
curl -fL https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth \
  -o models/RealESRGAN_x4plus.pth
image-lab run --case official-x4 --manifest "$VALID" --device cuda \
  --edsr models/edsr-div2k-gpu/best.pt --realesrgan models/RealESRGAN_x4plus.pth
```

The comparison reports aligned RGB PSNR, SSIM, LPIPS, inference time, and
source consistency after applying the project's antialiased ×4 downsampler
to the output. Reprojection measures agreement with the LR input under
this common operator. On the realistic track the actual LR degradation
also includes blur, noise, and JPEG. Review the saved image crops for changes
to object placement and detail, then inspect full frames where necessary.

## Completion report

All 24 local tests passed with the official GAN and LPIPS weights enabled.
A GPU smoke test enlarged a 24×32 RGB input to 96×128. Exact output sizing,
routing, checksum rejection, tile boundaries, and model checkpoint load
were exercised by tests and real runs.

The benchmark used full frames 0801, 0802, 0811, 0825, 0838, and 0844 from the
frozen DIV2K validation manifest on each track. The EDSR reference used the
Milestone 2 checkpoint selected at step 6,000. No domain fine-tuning was
performed.

On the local controlled track, the center crop of 0801 preserved the
penguin's outline and produced stronger rock granularity than the reference
in some areas. In 0838 the GAN made the small dark skin marks more
pronounced. In 0844 the helmet geometry remained recognizable and the
helmet edges became darker and more contrasty. These are qualitative
spot checks of the specific crops.

| Track | Model | PSNR | SSIM | LPIPS | LR PSNR | Seconds/image |
|---|---|---:|---:|---:|---:|---:|
| controlled-x4 | bicubic | 31.39 | 0.8443 | 0.2710 | 42.17 | 0.04 |
| controlled-x4 | edsr | 32.00 | 0.8605 | 0.1983 | 46.34 | 0.38 |
| controlled-x4 | realesrgan | 28.20 | 0.7650 | 0.1446 | 32.38 | 5.99 |
| official-x4 | bicubic | 31.39 | 0.8442 | 0.2709 | 42.17 | 0.07 |
| official-x4 | edsr | 32.00 | 0.8604 | 0.1981 | 46.34 | 0.42 |
| official-x4 | realesrgan | 28.20 | 0.7650 | 0.1445 | 32.38 | 6.91 |
| realistic-x4 | bicubic | 28.44 | 0.7492 | 0.4247 | 44.72 | 0.08 |
| realistic-x4 | edsr | 28.48 | 0.7457 | 0.3698 | 47.67 | 0.43 |
| realistic-x4 | realesrgan | 27.03 | 0.7046 | 0.1745 | 30.42 | 6.43 |

The verification pass matched all 18 saved LR, HR, bicubic, and EDSR
assets to their Milestone 2 counterparts. It also checked generated
asset hashes, report links, and GAN output dimensions.

- [controlled-x4](../runs/e1c1783e145a473f8c1c60337817038b/comparisons.html)
- [official-x4](../runs/cab8930bfbca40bdb800a03b3c21842c/comparisons.html)
- [realistic-x4](../runs/1a56b49d150f47d39ca11fe931d27ac2/comparisons.html)
