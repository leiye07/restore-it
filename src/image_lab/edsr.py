"""Compact ×4 EDSR network and Pillow adapter."""

import torch
from torch import nn

from .tiling import TiledRGBAdapter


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


class EDSRAdapter(TiledRGBAdapter):
    def __init__(self, model, device, tile=128):
        # Input-space halo covers the longest path through the convolutional stack.
        super().__init__(model.to(device).eval(), device, tile=tile,
                         halo=2 * (len(model.body) - 1) + 5)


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
