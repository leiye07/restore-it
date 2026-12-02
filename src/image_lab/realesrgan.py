"""Pinned upstream Real-ESRGAN x4plus, loaded as RGB RRDBNet."""

from hashlib import file_digest
from importlib.metadata import version

from .edsr import device_for
from .tiling import TiledRGBAdapter

URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
SHA256 = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"
ARCHITECTURE_REVISION = "fa4c8a03ae3dbc9ea6ed471a6ab5da94ac15c2ea"


def load_realesrgan(path, device):
    import torch
    from spandrel import ModelLoader

    resolved = device_for(device)
    with path.open("rb") as stream:
        sha = file_digest(stream, "sha256").hexdigest()
        if sha != SHA256:
            raise ValueError("RealESRGAN_x4plus checkpoint SHA-256 mismatch")
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    descriptor = ModelLoader().load_from_state_dict(checkpoint["params_ema"])
    if (descriptor.architecture.id != "ESRGAN" or descriptor.scale != 4
            or descriptor.input_channels != 3 or descriptor.output_channels != 3):
        raise ValueError("expected the official ×4 RGB RRDBNet")
    dtype = torch.float16 if resolved.type == "cuda" else torch.float32
    descriptor = descriptor.to(device=resolved, dtype=dtype).eval()
    return TiledRGBAdapter(descriptor, resolved, tile=128, halo=32, dtype=dtype), {
        "model": "RealESRGAN_x4plus", "architecture": "RRDBNet 64 features, 23 blocks, growth 32",
        "upstream_revision": ARCHITECTURE_REVISION, "checkpoint_url": URL, "sha256": sha,
        "license": "BSD-3-Clause (upstream project release)", "spandrel": version("spandrel"),
        "torch": str(torch.__version__), "device": str(resolved), "dtype": str(dtype),
        "tile": 128, "halo": 32, "face_enhancement": False,
    }
