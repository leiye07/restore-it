"""Compact ×4 EDSR network and Pillow adapter."""

import numpy as np
from PIL import Image
import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, channels, scale):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1),
                                  nn.ReLU(inplace=True),
                                  nn.Conv2d(channels, channels, 3, padding=1))
        self.scale = scale

    def forward(self, image):
        return image + self.body(image) * self.scale


class EDSR(nn.Module):
    def __init__(self, channels=32, blocks=8, residual_scale=1.0):
        super().__init__()
        self.head = nn.Conv2d(3, channels, 3, padding=1)
        self.body = nn.Sequential(*(ResidualBlock(channels, residual_scale) for _ in range(blocks)),
                                  nn.Conv2d(channels, channels, 3, padding=1))
        self.tail = nn.Sequential(
            nn.Conv2d(channels, channels * 4, 3, padding=1), nn.PixelShuffle(2),
            nn.Conv2d(channels, channels * 4, 3, padding=1), nn.PixelShuffle(2),
            nn.Conv2d(channels, 3, 3, padding=1),
        )
        self.register_buffer("mean", torch.tensor([0.4488, 0.4371, 0.4040])[None, :, None, None])

    def forward(self, image):
        features = self.head(image - self.mean)
        return self.tail(self.body(features) + features) + self.mean


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return torch.device(name)


class EDSRAdapter:
    def __init__(self, model, device, tile=128):
        self.model = model.to(device).eval()
        self.device = device
        self.tile = tile
        # Input-space halo covers the longest path through the convolutional stack.
        self.halo = 2 * (len(model.body) - 1) + 5

    @torch.inference_mode()
    def upscale(self, image, scale):
        if image.mode != "RGB" or scale != 4:
            raise ValueError("EDSR requires RGB input and scale 4")
        width, height = image.size
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None]
        output = Image.new("RGB", (width * 4, height * 4))
        for top in range(0, height, self.tile):
            for left in range(0, width, self.tile):
                bottom, right = min(height, top + self.tile), min(width, left + self.tile)
                y, x = max(0, top - self.halo), max(0, left - self.halo)
                patch = pixels[:, :, y:bottom + self.halo, x:right + self.halo]
                result = self.model(patch.to(self.device, dtype=torch.float32) / 255)
                result = result[0, :, (top-y)*4:(bottom-y)*4, (left-x)*4:(right-x)*4]
                rgb = result.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
                output.paste(Image.fromarray(rgb), (left * 4, top * 4))
        return output


def load_adapter(path, device):
    from hashlib import file_digest

    resolved = device_for(device)
    with path.open("rb") as stream:
        sha = file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if state.get("schema_version") != 1 or state.get("model") != "edsr-x4":
        raise ValueError("expected an EDSR ×4 checkpoint")
    model = EDSR(**state["config"]["architecture"])
    model.load_state_dict(state["weights"])
    return EDSRAdapter(model, resolved), {
        "model": "edsr-x4", "sha256": sha, "step": state["step"],
        "loss": state["config"]["loss"], "device": str(resolved),
        "torch": str(torch.__version__), "training_manifest": state["training_manifest"],
        "validation_manifest": state["validation_manifest"],
        "training_pixels": set(state["training_pixels"]),
    }
