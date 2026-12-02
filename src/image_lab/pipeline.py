"""Deterministic, whole-frame CPU preprocessing and paired baselines."""

from io import BytesIO
import numpy as np

from PIL import Image, ImageCms, ImageFilter, ImageOps

def preprocess(raw):
    """Apply EXIF orientation and convert supported inputs to sRGB RGB8."""
    with Image.open(BytesIO(raw)) as source:
        if getattr(source, "n_frames", 1) != 1:
            raise ValueError("preprocessing requires a single frame")
        image = ImageOps.exif_transpose(source)
        mode = image.mode
        if mode not in {"1", "L", "LA", "P", "RGB", "RGBA", "CMYK"}:
            raise ValueError(f"unsupported preprocessing mode: {mode}")
        alpha = image.convert("RGBA").getchannel("A")
        profile = image.info.get("icc_profile")
        color = image.convert({"LA": "L", "RGBA": "RGB", "P": "RGB", "1": "L"}.get(mode, mode))
        if profile:
            try:
                color = ImageCms.profileToProfile(
                    color, BytesIO(profile), ImageCms.createProfile("sRGB"),
                    outputMode="RGB", renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                )
            except (OSError, ImageCms.PyCMSError) as error:
                raise ValueError("invalid or incompatible embedded ICC profile") from error
        elif mode == "CMYK":
            raise ValueError("CMYK preprocessing requires an embedded ICC profile")
        rgb = color.convert("RGB")
        if alpha.getextrema() != (255, 255):
            rgb = Image.composite(rgb, Image.new("RGB", rgb.size, "white"), alpha)
        rgb.info.clear()
        return rgb, {"source_mode": mode, "embedded_icc": bool(profile)}


def _downsample_axis(pixels, scale):
    """Antialiased Keys bicubic (a=-0.5), pixel centers and symmetric edges."""
    size = pixels.shape[0]
    centers = (np.arange(size // scale) + 0.5) * scale - 0.5
    indices = np.floor(centers).astype(int)[:, None] + np.arange(1 - 2 * scale, 1 + 2 * scale)
    distance = np.abs(indices - centers[:, None]) / scale
    weights = np.where(
        distance <= 1, (1.5 * distance - 2.5) * distance**2 + 1,
        np.where(distance < 2, ((-0.5 * distance + 2.5) * distance - 4) * distance + 2, 0),
    )
    weights /= weights.sum(axis=1, keepdims=True)
    indices %= 2 * size
    indices = np.minimum(indices, 2 * size - 1 - indices)
    result = np.zeros((len(centers), *pixels.shape[1:]), dtype=np.float64)
    for tap_indices, tap_weights in zip(indices.T, weights.T):
        result += pixels[tap_indices] * tap_weights[:, None, None]
    return result


def aligned_reference(source, scale, border):
    width, height = source.size
    crop = (0, 0, width - width % scale, height - height % scale)
    if min(crop[2:]) < 2 * border + 7:
        raise ValueError("image is too small for scale, border and 7×7 SSIM window")
    return source.crop(crop), crop


def make_pair(source, case, seed):
    """Return aligned reference, generated x4 input, and oriented crop coordinates."""
    reference, crop = aligned_reference(source, case["scale"], case["border"])
    scale = case["scale"]
    working = reference
    if case["track"] == "realistic":
        working = working.filter(ImageFilter.GaussianBlur(case["blur_radius"]))
    pixels = np.asarray(working, dtype=np.float64)
    reduced = _downsample_axis(_downsample_axis(pixels, scale).swapaxes(0, 1), scale).swapaxes(0, 1)
    if case["track"] == "realistic":
        rng = np.random.Generator(np.random.PCG64(seed))
        reduced += rng.normal(0, case["noise_sigma"], reduced.shape)
    degraded = Image.fromarray(np.floor(reduced + 0.5).clip(0, 255).astype(np.uint8))
    if case["track"] == "realistic":
        buffer = BytesIO()
        degraded.save(buffer, format="JPEG", quality=case["jpeg_quality"], subsampling=2)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            degraded = decoded.convert("RGB")
    return reference, degraded, crop
