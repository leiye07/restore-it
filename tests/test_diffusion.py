"""Geometry and seed policy tests independent of heavyweight weights."""

from pathlib import Path
from types import SimpleNamespace
import os
import unittest

from PIL import Image

from image_lab.experiment import _crop_pair, _seed_stability

try:
    import torch
except ImportError:
    torch = None


class DiffusionEvaluationTests(unittest.TestCase):
    def test_center_crop_keeps_exact_alignment(self):
        low = Image.new("RGB", (36, 26))
        low.putpixel((10, 5), (255, 50, 25))
        high = low.resize((144, 104), Image.Resampling.NEAREST)
        reference, degraded, box = _crop_pair(high, low, (0, 0, 144, 104), 16, 4)
        self.assertEqual(box, (40, 20, 104, 84))
        self.assertEqual(degraded.getpixel((0, 0)), (255, 50, 25))
        self.assertEqual(reference.tobytes(),
                         degraded.resize((64, 64), Image.Resampling.NEAREST).tobytes())

    def test_seed_pairs_report_structure_and_pixel_changes(self):
        base = Image.new("RGB", (24, 24), (60, 60, 60))
        other = base.copy()
        other.putpixel((12, 12), (100, 60, 60))
        scores = _seed_stability({"a": base, "b": base, "c": other}, None, 4)
        self.assertEqual(len(scores), 3)
        self.assertAlmostEqual(scores[0]["ssim"], 1, places=12)
        self.assertLess(scores[1]["ssim"], 1)
        self.assertEqual(scores[1]["fraction_pixels_changed_at_least_16"], 1 / 576)


@unittest.skipIf(torch is None, "install PyTorch")
class DiffusionAdapterTests(unittest.TestCase):
    def test_padding_seed_shape_and_source_blend(self):
        from image_lab.diffusion import DiffusionAdapter, DiffusionSettings

        def pipeline(*, image, generator, **kwargs):
            self.assertEqual(image.size, (24, 24))
            pixels = torch.randint(256, (96, 96, 3), generator=generator, dtype=torch.uint8)
            return SimpleNamespace(images=[Image.fromarray(pixels.numpy())])

        source = Image.new("RGB", (19, 21), (47, 53, 59))
        adapter = DiffusionAdapter(pipeline, 3, DiffusionSettings(), "cpu")
        output = adapter.upscale(source, 4)
        self.assertEqual(output.size, (76, 84))
        self.assertEqual(output.tobytes(), adapter.upscale(source, 4).tobytes())
        other = DiffusionAdapter(pipeline, 4, DiffusionSettings(), "cpu")
        self.assertNotEqual(output.tobytes(), other.upscale(source, 4).tobytes())
        blended = DiffusionAdapter(pipeline, 3, DiffusionSettings(source_blend=1), "cpu")
        self.assertEqual(blended.upscale(source, 4).tobytes(),
                         source.resize(output.size, Image.Resampling.BICUBIC).tobytes())
        with self.assertRaisesRegex(ValueError, "128 pixels"):
            adapter.upscale(Image.new("RGB", (129, 1)), 4)
        with self.assertRaisesRegex(ValueError, "noise"):
            DiffusionSettings(noise=351)


@unittest.skipUnless(os.environ.get("IMAGE_LAB_TEST_DIFFUSION"), "requires official local diffusion weights")
class DiffusionWeightsTests(unittest.TestCase):
    def test_verified_cuda_shape(self):
        from image_lab.diffusion import DiffusionSettings, load_diffusion

        adapters, metadata = load_diffusion(Path(os.environ["IMAGE_LAB_TEST_DIFFUSION"]),
                                            [23], DiffusionSettings(steps=2), "cuda")
        output = adapters["diffusion-s23"].upscale(Image.new("RGB", (17, 23), (57, 71, 99)), 4)
        self.assertEqual(output.size, (68, 92))
        self.assertEqual(metadata["scheduler"], "DDIMScheduler")
