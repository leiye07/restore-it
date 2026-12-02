import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from image_lab.core import ingest, audit

class Foundations(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / "workspace"
        self.source = self.base / "source"
        self.source.mkdir()
        Image.new("RGB", (16, 12), (12, 34, 56)).save(self.source / "one.png")

    def register(self, split="train"):
        return ingest(self.root, self.source, "fixture", split, "local:test", "synthetic")

    def test_manifest_reproducible(self):
        first = self.register()
        self.assertEqual(first, self.register())
        self.assertTrue(audit(self.root)["ok"])
        self.assertEqual(audit(self.root)["counts"]["train"], 1)

    def test_pixel_duplicate_different_encoding_blocked(self):
        self.register()
        image = Image.open(self.source / "one.png")
        image.save(self.source / "one.bmp")
        (self.source / "one.png").unlink()
        with self.assertRaisesRegex(ValueError, "cross-split"):
            self.register("validation")

    def test_corrupt_object_detected(self):
        path = self.register()
        row = json.loads(path.read_text())["records"][0]
        (self.root / row["object_path"]).write_bytes(b"corrupt")
        self.assertFalse(audit(self.root)["ok"])

    def test_invalid_source_no_manifest(self):
        (self.source / "bad.png").write_bytes(b"not an image")
        with self.assertRaises(OSError):
            self.register()
        self.assertFalse((self.root / "data/manifests").exists())

    def test_empty_not_ready(self):
        self.assertFalse(audit(self.root, True)["ok"])

    def test_valid_ready(self):
        self.register()
        Image.new("RGB", (16, 12), (90, 20, 10)).save(self.source / "one.png")
        self.register("validation")
        self.assertTrue(audit(self.root, True)["ok"])

if __name__ == "__main__":
    unittest.main()
