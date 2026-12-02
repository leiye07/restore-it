"""Non-learned ×4 interpolation adapters."""

from dataclasses import dataclass

from PIL import Image

from .contracts import ImageInput, ImageOutput, SuperResolutionModel


@dataclass(frozen=True)
class Interpolation:
    resampling: Image.Resampling

    def upscale(self, image: ImageInput, scale: int) -> ImageOutput:
        if image.mode != "RGB" or type(scale) is not int or scale != 4:
            raise ValueError("interpolation requires RGB8 input and scale 4")
        return image.resize((image.width * scale, image.height * scale), self.resampling)


MODELS: dict[str, SuperResolutionModel] = {
    "bilinear": Interpolation(Image.Resampling.BILINEAR),
    "bicubic": Interpolation(Image.Resampling.BICUBIC),
    "lanczos": Interpolation(Image.Resampling.LANCZOS),
}
