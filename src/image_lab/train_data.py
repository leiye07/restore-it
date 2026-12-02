"""Frozen manifests and deterministic paired EDSR patch sampling."""

import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import __version__ as pillow_version

from .core import canonical, digest
from .experiment import SHA256, _evaluation_records
from .pipeline import make_pair, preprocess


def load_records(root, identity, split):
    if not SHA256.fullmatch(identity):
        raise ValueError("expected a manifest SHA-256")
    manifest = json.loads((root / "data/manifests" / f"{identity}.json").read_bytes())
    if digest(canonical(manifest)) != identity or manifest.get("schema_version") != 1:
        raise ValueError("manifest identity or schema mismatch")
    if manifest.get("split") != split or manifest["dataset"] == "user_holdout":
        raise ValueError(f"expected a clean {split} manifest")
    records = manifest["records"]
    pixels = {row["pixel_sha256"] for row in records}
    if not records or len(pixels) != len(records) or any(
        row["split"] != split or row["dataset"] != manifest["dataset"]
        or row["sample_id"] != row["pixel_sha256"]
        or not SHA256.fullmatch(row["sample_id"]) or not SHA256.fullmatch(row["sha256"])
        or row["object_path"] != f'data/objects/{row["sha256"][:2]}/{row["sha256"]}'
        for row in records
    ):
        raise ValueError(f"invalid records in {split} manifest")
    if split == "train" and manifest["dataset"] == "div2k":
        if {Path(row["original_path"]).name for row in records} != {
            f"{number:04d}.png" for number in range(1, 801)
        } or len(records) != 800:
            raise ValueError("DIV2K training requires all 800 official training members")
    return manifest, pixels


class PairedPatches:
    def __init__(self, root, records, hr_patch):
        self.root = root
        self.records = records
        self.hr_patch = hr_patch
        self.patch = hr_patch // 4
        self.recipe = {"track": "controlled", "scale": 4, "border": 4}
        # Include the actual preprocessing source in the cache identity.
        implementation = Path(__file__).with_name("pipeline.py").read_bytes()
        self.cache = root / "data/features" / ("edsr-" + digest(canonical(
            [1, pillow_version, np.__version__, digest(implementation)])))
        self.cache.mkdir(parents=True, exist_ok=True)
        if any(min(row["width"], row["height"]) < hr_patch for row in records):
            raise ValueError("all source images must fit the configured HR patch")

    def _pair(self, index):
        row = self.records[index]
        target = self.cache / row["sha256"]
        if not target.exists():
            asset = (self.root / row["object_path"]).resolve()
            if not asset.is_relative_to(self.root / "data/objects"):
                raise ValueError("source object escapes the store")
            raw = asset.read_bytes()
            if digest(raw) != row["sha256"]:
                raise ValueError(f"corrupt source object: {asset}")
            source, _ = preprocess(raw)
            if source.size != (row["width"], row["height"]):
                raise ValueError("source dimensions disagree with manifest")
            hr, lr, _ = make_pair(source, self.recipe, 0)
            with tempfile.TemporaryDirectory(dir=self.cache) as temporary:
                stage = Path(temporary) / "pair"
                stage.mkdir()
                np.save(stage / "hr.npy", np.asarray(hr), allow_pickle=False)
                np.save(stage / "lr.npy", np.asarray(lr), allow_pickle=False)
                try:
                    stage.rename(target)
                except OSError:
                    if not (target / "lr.npy").is_file() or not (target / "hr.npy").is_file():
                        raise
        return tuple(np.load(target / name, mmap_mode="r", allow_pickle=False)
                     for name in ("lr.npy", "hr.npy"))

    def sample(self, index, rng=None):
        lr, hr = self._pair(index)
        height, width = lr.shape[:2]
        side = self.patch
        if rng is None:
            y, x = (height - side) // 2, (width - side) // 2
        else:
            y, x = int(rng.integers(height - side + 1)), int(rng.integers(width - side + 1))
        patches = (lr[y:y + side, x:x + side], hr[4*y:4*(y + side), 4*x:4*(x + side)])
        if rng is not None:
            horizontal, vertical, rotations = rng.integers((2, 2, 4))
            patches = tuple(np.rot90(patch[::(-1 if vertical else 1), ::(-1 if horizontal else 1)],
                                     rotations) for patch in patches)
        return patches


def patch_sets(root, train_id, validation_id, patch):
    training, train_pixels = load_records(root, train_id, "train")
    validation, valid_pixels = load_records(root, validation_id, "validation")
    if training["dataset"] != validation["dataset"] or train_pixels & valid_pixels:
        raise ValueError("training and validation datasets must match without overlapping pixels")
    records, _ = _evaluation_records(validation, None)
    return (PairedPatches(root, training["records"], patch), PairedPatches(root, records, patch))
