"""Official LPIPS v0.1 SqueezeNet evaluation with offline weight provenance."""

import hashlib
from importlib.metadata import version
import math
from pathlib import Path

import numpy as np


class LPIPS:
    def __init__(self, device="cpu"):
        try:
            import lpips
            import torch
            from torchvision.models import SqueezeNet1_1_Weights
        except ImportError as error:
            raise ValueError("LPIPS requires installation of image-lab[lpips]") from error
        weights = SqueezeNet1_1_Weights.IMAGENET1K_V1
        filename = weights.url.rsplit("/", 1)[-1]
        trunk = Path(torch.hub.get_dir()) / "checkpoints" / filename
        if not trunk.is_file():
            raise ValueError(f"cache the official LPIPS backbone from {weights.url} at {trunk}")
        calibration = Path(lpips.__file__).parent / "weights/v0.1/squeeze.pth"
        trunk_sha = hashlib.sha256(trunk.read_bytes()).hexdigest()
        if trunk_sha != "b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b":
            raise ValueError("LPIPS backbone fails the SHA-256 check")
        calibration_sha = hashlib.sha256(calibration.read_bytes()).hexdigest()
        if calibration_sha != "4a5350f23600cb79923ce65bb07cbf57dca461329894153e05a1346bd531cf76":
            raise ValueError("LPIPS calibration weights fail the SHA-256 check")
        self.torch = torch
        self.device = torch.device(device)
        self.model = lpips.LPIPS(net="squeeze", version="0.1", model_path=str(calibration), verbose=False)
        self.model.to(self.device).eval()
        self.provenance = {
            "network": "squeeze", "protocol": "0.1", "lpips": version("lpips"),
            "torch": torch.__version__, "torchvision": version("torchvision"),
            "threads": torch.get_num_threads(), "device": str(self.device),
            "backbone_url": weights.url, "backbone_sha256": trunk_sha,
            "calibration_sha256": calibration_sha,
        }

    def _tensor(self, image, box):
        pixels = np.asarray(image.crop(box), dtype=np.float32)
        return self.torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(self.device) / 127.5 - 1

    def __call__(self, reference, output, border):
        width, height = reference.size
        if min(width, height) - 2 * border < 32:
            raise ValueError("LPIPS requires at least 32 pixels on each axis after border shave")
        box = (border, border, width - border, height - border)
        with self.torch.inference_mode():
            value = self.model(self._tensor(reference, box), self._tensor(output, box)).item()
        if not math.isfinite(value):
            raise ValueError("LPIPS produced a non-finite score")
        return value
