"""Paired RGB metrics on aligned, quantized output images."""

import math

import numpy as np


def _box_mean(channel):
    """Compute valid 7×7 window means with float64 cumulative sums."""
    vertical = np.pad(channel, ((1, 0), (0, 0))).cumsum(axis=0)
    vertical = vertical[7:] - vertical[:-7]
    horizontal = np.pad(vertical, ((0, 0), (1, 0))).cumsum(axis=1)
    return (horizontal[:, 7:] - horizontal[:, :-7]) / 49


def score(reference, output, border):
    if reference.mode != "RGB" or output.mode != "RGB" or reference.size != output.size:
        raise ValueError("metrics require aligned RGB images of identical dimensions")
    if border < 0 or min(reference.size) - 2 * border < 7:
        raise ValueError("metric border leaves fewer than 7 pixels on an axis")
    width, height = reference.size
    box = (border, border, width - border, height - border)
    left = np.asarray(reference.crop(box), dtype=np.float64) / 255
    right = np.asarray(output.crop(box), dtype=np.float64) / 255
    mse = float(np.mean((left - right) ** 2))
    per_channel = []
    for x, y in zip(left.transpose(2, 0, 1), right.transpose(2, 0, 1)):
        mx, my = _box_mean(x), _box_mean(y)
        vx = np.maximum(_box_mean(x * x) - mx * mx, 0)
        vy = np.maximum(_box_mean(y * y) - my * my, 0)
        cov = _box_mean(x * y) - mx * my
        c1, c2 = 0.01**2, 0.03**2
        ssim = ((2 * mx * my + c1) * (2 * cov + c2)) / (
            (mx * mx + my * my + c1) * (vx + vy + c2)
        )
        per_channel.append(float(np.clip(ssim, -1, 1).mean()))
    return {"psnr_db": -10 * math.log10(mse) if mse else "inf",
            "ssim": math.fsum(per_channel) / 3}
