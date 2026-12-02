"""Join immutable external test manifests by normalized relative filename."""

from pathlib import PurePosixPath
import json

from .experiment import SHA256
from .core import canonical, digest
from .pipeline import preprocess


class ExternalPairs:
    def __init__(self, root, reference, manifest_id):
        if not SHA256.fullmatch(manifest_id):
            raise ValueError("expected an external LR manifest SHA-256")
        manifest = json.loads((root / "data/manifests" / f"{manifest_id}.json").read_bytes())
        dataset = reference["dataset"] + "_lr"
        if (digest(canonical(manifest)) != manifest_id or manifest.get("schema_version") != 1
                or manifest.get("dataset") != dataset or manifest.get("split") != "test"):
            raise ValueError(f"expected a frozen {dataset} test manifest")
        self.root = root
        self.rows = {}
        for row in manifest["records"]:
            sha = row["sha256"]
            key = PurePosixPath(row["original_path"]).with_suffix("")
            if (key in self.rows or not SHA256.fullmatch(sha) or row["split"] != "test"
                    or row["dataset"] != dataset
                    or row["object_path"] != f"data/objects/{sha[:2]}/{sha}"):
                raise ValueError("invalid or duplicate external LR record")
            self.rows[key] = row
        names = [PurePosixPath(row["original_path"]).with_suffix("") for row in reference["records"]]
        if len(names) != len(self.rows) or set(names) != self.rows.keys():
            raise ValueError("external LR and HR need identical relative stems")

    def load(self, hr_name, reference_size, scale):
        row = self.rows[PurePosixPath(hr_name).with_suffix("")]
        asset = (self.root / row["object_path"]).resolve()
        if not asset.is_relative_to(self.root / "data/objects"):
            raise ValueError("external LR escapes the object store")
        raw = asset.read_bytes()
        if digest(raw) != row["sha256"]:
            raise ValueError("external LR source integrity check failed")
        image, _ = preprocess(raw)
        if tuple(side * scale for side in image.size) != reference_size:
            raise ValueError("external LR dimensions are not aligned")
        return image, {"member": row["original_path"], "sha256": row["sha256"]}
