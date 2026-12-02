"""Shared tile geometry and optional official-weight smoke checks."""

from pathlib import Path
import os
import tempfile
import unittest

from PIL import Image

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "install PyTorch")
class TiledTests(unittest.TestCase):
    def test_exact_edges_and_invalid_geometry(self):
        from image_lab.tiling import TiledRGBAdapter

        source = Image.new("RGB", (19, 13), (43, 105, 211))
        source.putpixel((18, 12), (0, 0, 0))
        model = torch.nn.Upsample(scale_factor=4, mode="nearest")
        adapter = TiledRGBAdapter(model, torch.device("cpu"), tile=8, halo=3)
        expected = source.resize((76, 52), Image.Resampling.NEAREST)
        self.assertEqual(adapter.upscale(source, 4).tobytes(), expected.tobytes())
        with self.assertRaisesRegex(ValueError, "RGB input"):
            adapter.upscale(source.convert("L"), 4)
        wrong = TiledRGBAdapter(torch.nn.Identity(), torch.device("cpu"), tile=8, halo=3)
        with self.assertRaisesRegex(ValueError, "unexpected dimensions"):
            wrong.upscale(source, 4)


@unittest.skipUnless(os.environ.get("IMAGE_LAB_TEST_GAN"), "requires official local GAN weights")
class RealESRGANTests(unittest.TestCase):
    def test_verified_checkpoint_and_exact_output(self):
        from image_lab.realesrgan import SHA256, load_realesrgan

        with tempfile.TemporaryDirectory() as directory:
            invalid = Path(directory) / "bad.pth"
            invalid.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_realesrgan(invalid, "cpu")
        model, metadata = load_realesrgan(Path(os.environ["IMAGE_LAB_TEST_GAN"]), "cpu")
        self.assertEqual(metadata["sha256"], SHA256)
        self.assertEqual(model.upscale(Image.new("RGB", (13, 9), (32, 70, 100)), 4).size, (52, 36))
