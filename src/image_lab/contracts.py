"""The CPU adapter receives and returns oriented, sRGB RGB8 Pillow images."""

from typing import Protocol, TypeAlias

from PIL import Image

ImageInput: TypeAlias = Image.Image
ImageOutput: TypeAlias = Image.Image


class SuperResolutionModel(Protocol):
    def upscale(self, image: ImageInput, scale: int) -> ImageOutput:
        """Enlarge the existing image by an exact integer factor."""
        ...
