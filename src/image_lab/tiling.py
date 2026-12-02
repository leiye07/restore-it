"""Apply an RGB tensor model with overlapping input context."""

import numpy as np
from PIL import Image
import torch


class TiledRGBAdapter:
    def __init__(self, model, device, *, tile, halo, dtype=torch.float32):
        self.model = model
        self.dtype = dtype
        self.device = device
        self.tile = tile
        self.halo = halo

    @torch.inference_mode()
    def upscale(self, image, scale):
        if image.mode != "RGB" or scale != 4:
            raise ValueError("tiled inference requires RGB input and scale 4")
        width, height = image.size
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None]
        output = Image.new("RGB", (width * 4, height * 4))
        for top in range(0, height, self.tile):
            for left in range(0, width, self.tile):
                bottom, right = min(height, top + self.tile), min(width, left + self.tile)
                y, x = max(0, top - self.halo), max(0, left - self.halo)
                patch = pixels[:, :, y:bottom + self.halo, x:right + self.halo]
                result = self.model(patch.to(self.device, dtype=self.dtype) / 255)
                if result.shape != (1, 3, patch.shape[2] * 4, patch.shape[3] * 4):
                    raise ValueError("tiled model returned unexpected dimensions")
                result = result[0, :, (top-y)*4:(bottom-y)*4, (left-x)*4:(right-x)*4]
                rgb = result.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
                output.paste(Image.fromarray(rgb), (left * 4, top * 4))
        return output
