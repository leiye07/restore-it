"""Acceptance tests for the optional EDSR training stack."""

import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from image_lab.core import ingest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "install training extras")
class EDSRTests(unittest.TestCase):
    def setUp(self):
        from image_lab.train_data import patch_sets

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "workspace"
        self.ids = []
        for split, color in (("train", (16, 110, 201)), ("validation", (22, 104, 195))):
            source = Path(temporary.name) / split
            source.mkdir()
            Image.new("RGB", (32, 36), color).save(source / "one.png")
            self.ids.append(ingest(self.root, source, "fixture", split, "local:fixture", "test").stem)
        self.train_patches, self.validation_patches = patch_sets(self.root, *self.ids, 24)

    def test_shapes_gradients_losses_and_tiles(self):
        import numpy as np
        from image_lab.edsr import EDSR, EDSRAdapter
        from image_lab.training import loss_function

        model = EDSR(channels=4, blocks=1, residual_scale=0.1)
        image = torch.rand(1, 3, 11, 13)
        target = torch.rand(1, 3, 44, 52)
        for name in ("l1", "mse", "l1-edge"):
            output = model(image)
            self.assertEqual(output.shape, target.shape)
            loss = loss_function(output, target, name, 0.1)
            loss.backward()
            self.assertTrue(all(parameter.grad is not None and parameter.grad.isfinite().all()
                                for parameter in model.parameters()))
        source = Image.fromarray(np.random.default_rng(17).integers(0, 256, (19, 21, 3), dtype=np.uint8))
        whole = EDSRAdapter(model, torch.device("cpu"), tile=32).upscale(source, 4)
        tiles = EDSRAdapter(model, torch.device("cpu"), tile=8).upscale(source, 4)
        self.assertLessEqual(np.max(np.abs(np.asarray(whole, dtype=int) - np.asarray(tiles, dtype=int))), 1)
        self.assertEqual(self.train_patches.sample(0)[0].shape, (6, 6, 3))
        self.assertEqual(self.validation_patches.sample(0)[1].shape, (24, 24, 3))

    def test_resume_matches_uninterrupted_and_loss_falls(self):
        from image_lab.edsr import load_adapter
        from image_lab.training import train

        config = self.root / "config.json"
        settings = {
            "architecture": {"channels": 4, "blocks": 1}, "hr_patch": 24, "batch_size": 1,
            "validation_every": 20, "checkpoint_every": 20, "learning_rate": 0.003,
            "lr_milestones": [30], "steps": 20,
        }
        resumed = self.root / "resumed"
        full = self.root / "full"
        config.write_text(json.dumps(settings))
        train(self.root, config, *self.ids, resumed, device="cpu")
        settings["steps"] = 40
        config.write_text(json.dumps(settings))
        train(self.root, config, *self.ids, resumed, device="cpu", resume=True)
        train(self.root, config, *self.ids, full, device="cpu")
        a, b = [torch.load(out / "latest.pt", weights_only=True) for out in (resumed, full)]
        for key in a["weights"]:
            self.assertTrue(torch.equal(a["weights"][key], b["weights"][key]), key)
        adapter, provenance = load_adapter(resumed / "latest.pt", "cpu")
        restored, _ = load_adapter(full / "latest.pt", "cpu")
        source = Image.new("RGB", (24, 24), (16, 110, 201))
        self.assertEqual(adapter.upscale(source, 4).tobytes(), restored.upscale(source, 4).tobytes())
        self.assertEqual(provenance["step"], 40)
        rows = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual([row["step"] for row in rows], list(range(1, 41)))
        self.assertLess(rows[-1]["loss"], rows[0]["loss"] * 0.5)
        from image_lab.experiment import run
        experiment = Path(__file__).resolve().parents[1] / "configs/experiment.json"
        output = run(self.root, experiment, "controlled-x4", self.ids[1], edsr=resumed / "best.pt",
                     device="cpu", skip_lpips=True)
        report = json.loads((Path(output["run"]) / "aggregate.json").read_text())
        self.assertEqual(set(report["methods"]), {"bicubic", "edsr"})
        with self.assertRaisesRegex(ValueError, "training pixels"):
            run(self.root, experiment, "controlled-x4", self.ids[0], edsr=resumed / "best.pt",
                device="cpu", skip_lpips=True)

    def test_training_rejects_validation_as_training(self):
        from image_lab.train_data import patch_sets

        with self.assertRaisesRegex(ValueError, "train manifest"):
            patch_sets(self.root, self.ids[1], self.ids[1], 24)

    def test_external_pair_joins_by_relative_stem_and_checks_geometry(self):
        from image_lab.external import ExternalPairs

        sources = self.root.parent / "external"
        hr, lr = sources / "hr", sources / "lr"
        hr.mkdir(parents=True)
        lr.mkdir()
        Image.new("RGB", (32, 36), (15, 29, 51)).save(hr / "pair.png")
        Image.new("RGB", (8, 9), (15, 29, 51)).save(lr / "pair.bmp")
        hr_manifest = ingest(self.root, hr, "realsr", "test", "local:fixture", "test")
        lr_manifest = ingest(self.root, lr, "realsr_lr", "test", "local:fixture", "test")
        pairs = ExternalPairs(self.root, json.loads(hr_manifest.read_bytes()), lr_manifest.stem)
        image, provenance = pairs.load("pair.png", (32, 36), 4)
        self.assertEqual(image.size, (8, 9))
        self.assertEqual(provenance["member"], "pair.bmp")
        with self.assertRaisesRegex(ValueError, "aligned"):
            pairs.load("pair.png", (36, 36), 4)
