import contextlib
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageCms

from image_lab.cli import main
from image_lab.core import digest, ingest
from image_lab.experiment import _evaluation_records, resolve_config, run
from image_lab.metrics import score
from image_lab.official import open_official_lr
from image_lab.baselines import MODELS
from image_lab.pipeline import make_pair, preprocess

CONFIG = Path(__file__).resolve().parents[1] / "configs/experiment.json"


class PreprocessingAndMetrics(unittest.TestCase):
    def test_exif_icc_and_alpha(self):
        source = Image.new("RGBA", (12, 8), (255, 0, 0, 0))
        source.putpixel((0, 0), (0, 0, 255, 255))
        exif = source.getexif()
        exif[274] = 6
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        stream = BytesIO()
        source.save(stream, format="PNG", icc_profile=profile, exif=exif)
        output, metadata = preprocess(stream.getvalue())
        self.assertEqual(output.size, (8, 12))
        self.assertEqual(output.getpixel((7, 0)), (0, 0, 255))
        self.assertEqual(output.getpixel((0, 0)), (255, 255, 255))
        self.assertTrue(metadata["embedded_icc"])
        self.assertEqual(output.info, {})

    def test_metrics_known_values_and_border(self):
        black = Image.new("RGB", (11, 11), "black")
        white = Image.new("RGB", black.size, "white")
        result = score(black, white, 0)
        self.assertEqual(result["psnr_db"], 0)
        self.assertAlmostEqual(result["ssim"], 0.0001 / 1.0001)
        changed = black.copy()
        changed.putpixel((0, 0), (255, 255, 255))
        self.assertLess(score(black, changed, 0)["ssim"], 1)
        self.assertEqual(score(black, changed, 2), {"psnr_db": "inf", "ssim": 1.0})
        with self.assertRaisesRegex(ValueError, "aligned"):
            score(black, white.crop((0, 0, 10, 11)), 0)
        with self.assertRaisesRegex(ValueError, "7 pixels"):
            score(black, white, 3)

    def test_ssim_matches_direct_window_calculation(self):
        rng = np.random.default_rng(1)
        left, right = (rng.integers(0, 256, (8, 9, 3), dtype=np.uint8) for _ in range(2))
        values = []
        for row in range(2):
            for col in range(3):
                x = left[row:row + 7, col:col + 7] / 255
                y = right[row:row + 7, col:col + 7] / 255
                mx, my = x.mean(axis=(0, 1)), y.mean(axis=(0, 1))
                cov = ((x - mx) * (y - my)).mean(axis=(0, 1))
                values.extend(((2 * mx * my + .01**2) * (2 * cov + .03**2)) /
                              ((mx**2 + my**2 + .01**2) *
                               (x.var(axis=(0, 1)) + y.var(axis=(0, 1)) + .03**2)))
        observed = score(Image.fromarray(left), Image.fromarray(right), 0)
        self.assertAlmostEqual(observed["ssim"], np.mean(values), places=12)

    def test_alignment_and_config_are_validated(self):
        with self.assertRaisesRegex(ValueError, "scale"):
            MODELS["bicubic"].upscale(Image.new("RGB", (5, 5)), 2)
        config = json.loads(CONFIG.read_text())
        config["cases"]["realistic-x4"]["jpeg_quality"] = 2.5
        with self.assertRaisesRegex(ValueError, "integer"):
            resolve_config(config, "realistic-x4")

    def test_controlled_bicubic_preserves_constant_at_edges(self):
        config = resolve_config(json.loads(CONFIG.read_text()), "controlled-x4")
        source = Image.new("RGB", (17, 19), (17, 128, 237))
        reference, reduced, box = make_pair(source, config, 42)
        self.assertEqual((reference.size, reduced.size, box), ((16, 16), (4, 4), (0, 0, 16, 16)))
        self.assertEqual(reduced.getextrema(), ((17, 17), (128, 128), (237, 237)))

    def test_div2k_evaluation_roles_preserve_official_split(self):
        records = [{"original_path": f"{sample:04d}.png", "split": "validation"}
                   for sample in range(801, 901)]
        manifest = {"dataset": "div2k", "split": "validation", "records": records}
        dev, dev_role = _evaluation_records(manifest, None)
        test, test_role = _evaluation_records(manifest, "internal-test")
        self.assertEqual((dev_role, test_role), ("validation", "internal-test"))
        self.assertEqual(dev, records[:50])
        self.assertEqual(test, records[50:])
        with self.assertRaisesRegex(ValueError, "official"):
            _evaluation_records({**manifest, "records": records[:-1]}, None)

    def test_official_lr_verifies_archive_and_preserves_pixels(self):
        stream = BytesIO()
        Image.new("RGB", (6, 5), (17, 27, 40)).save(stream, format="PNG")
        data = stream.getvalue()
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "lr.zip"
            with ZipFile(archive, "w") as zipped:
                for sample in range(801, 901):
                    zipped.writestr(f"DIV2K_valid_LR_bicubic/X4/{sample:04d}x4.png", data)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"), open_official_lr(archive):
                self.fail("unexpected acceptance of a synthetic benchmark archive")
            with patch("image_lab.official.SHA256", digest(archive.read_bytes())):
                with open_official_lr(archive) as source:
                    output, provenance = source.load("0801.png", (24, 20), 4)
                    self.assertEqual(output.getextrema(), ((17, 17), (27, 27), (40, 40)))
                    self.assertEqual(provenance["sha256"], digest(data))
                    with self.assertRaisesRegex(ValueError, "align"):
                        source.load("0801.png", (28, 20), 4)

    @unittest.skipUnless(os.environ.get("IMAGE_LAB_TEST_LPIPS"), "optional dependencies and weights")
    def test_lpips_identity_and_difference(self):
        from image_lab.perceptual import LPIPS

        score_lpips = LPIPS()
        black = Image.new("RGB", (48, 48), "black")
        white = Image.new("RGB", black.size, "white")
        self.assertEqual(score_lpips(black, black, 4), 0)
        self.assertGreater(score_lpips(black, white, 4), 0)
        self.assertEqual(len(score_lpips.provenance["backbone_sha256"]), 64)


class Experiment(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        self.root, self.source = base / "workspace", base / "source"
        self.source.mkdir()
        y, x = np.indices((31, 29))
        Image.fromarray(np.stack((x * 5, y * 7, (x + y) * 4), axis=2).astype(np.uint8)).save(
            self.source / "fixture.png"
        )
        self.manifest = ingest(self.root, self.source, "fixture", "validation", "local:test", "synthetic")

    def test_cli_sr_outputs_and_provenance(self):
        expected = [28, 28]
        for case in ("controlled-x4", "realistic-x4"):
            with self.subTest(case=case), contextlib.redirect_stdout(StringIO()) as stdout:
                self.assertEqual(main(["--root", str(self.root), "run", "--manifest",
                                       self.manifest.stem, "--config", str(CONFIG),
                                       "--case", case, "--skip-lpips"]), 0)
                result = json.loads(stdout.getvalue())
                directory = Path(result["run"])
                provenance = json.loads((directory / "provenance.json").read_text())
                row, = json.loads((directory / "per-image.json").read_text())
                self.assertEqual(row["split"], "validation")
                self.assertEqual(row["crop_xyxy"], [0, 0, *expected])
                self.assertEqual(row["assets"]["reference"]["size"], expected)
                self.assertEqual(row["assets"]["input"]["size"], [7, 7])
                self.assertEqual(set(row["metrics"]), set(MODELS))
                for method, metric in row["metrics"].items():
                    self.assertEqual(row["assets"][method]["size"], expected)
                    self.assertGreaterEqual(metric["upscale_seconds"], 0)
                    self.assertIsNone(metric["lpips"])
                self.assertEqual(provenance["manifest_sha256"], self.manifest.stem)
                for asset in (*row["assets"].values(), *row["comparison_crops"].values()):
                    self.assertEqual(digest((directory / asset["path"]).read_bytes()), asset["sha256"])
                for name, sha in provenance["files"].items():
                    self.assertEqual(digest((directory / name).read_bytes()), sha)
                self.assertIn("LR input", (directory / "comparisons.html").read_text())

    def test_realistic_noise_reproduces_without_changing_sources(self):
        original = self.manifest.read_bytes()
        record, = json.loads(original)["records"]
        object_path = self.root / record["object_path"]
        first, second = [Path(run(self.root, CONFIG, "realistic-x4", self.manifest.stem,
                                  skip_lpips=True)["run"]) for _ in range(2)]
        first_row, second_row = [json.loads((path / "per-image.json").read_text())[0]
                                 for path in (first, second)]
        for row in (first_row, second_row):
            for metric in row["metrics"].values():
                del metric["upscale_seconds"]
        self.assertEqual(first_row, second_row)
        self.assertEqual((first / "comparisons.html").read_bytes(), (second / "comparisons.html").read_bytes())
        config = json.loads(CONFIG.read_text())
        config["seed"] += 1
        changed_config = self.root / "config.json"
        changed_config.write_text(json.dumps(config))
        third = Path(run(self.root, changed_config, "realistic-x4", self.manifest.stem, skip_lpips=True)["run"])
        third_row, = json.loads((third / "per-image.json").read_text())
        self.assertNotEqual(first_row["assets"]["input"]["sha256"], third_row["assets"]["input"]["sha256"])
        self.assertEqual(first_row["assets"]["reference"], third_row["assets"]["reference"])
        self.assertEqual(self.manifest.read_bytes(), original)
        self.assertEqual(digest(object_path.read_bytes()), record["sha256"])

    def test_corrupt_source_leaves_no_published_run(self):
        record, = json.loads(self.manifest.read_bytes())["records"]
        (self.root / record["object_path"]).write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "corrupt source"):
            run(self.root, CONFIG, "controlled-x4", self.manifest.stem, skip_lpips=True)
        self.assertEqual(list((self.root / "runs").iterdir()), [])

    def test_test_holdout_rejected_by_paired_runner(self):
        root = self.root / "holdout"
        manifest = ingest(root, self.source, "user_holdout", "test", "local:test", "synthetic")
        with self.assertRaisesRegex(ValueError, "clean train or validation"):
            run(root, CONFIG, "controlled-x4", manifest.stem, skip_lpips=True)
