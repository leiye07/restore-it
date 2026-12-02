"""Immutable manifests, explicit dataset splits, and content-addressed assets."""
import hashlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path
from PIL import Image, ImageOps, __version__ as pillow_version

DIRECTORIES = ("data/raw", "data/objects", "data/manifests", "data/features", "runs", "models", "reports")
SPLITS = ("train", "validation", "test")

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)

def init(root):
    root = Path(root)
    for directory in DIRECTORIES:
        (root / directory).mkdir(parents=True, exist_ok=True)

def ingest(root, source, dataset, split, source_url, license_note, seed=42):
    """Explicit split assignment; never shuffle official benchmark partitions.

    Canonical pixel hash catches identical decoded images across file encodings.
    All validation completes before writing objects or a manifest.
    """
    if split not in SPLITS:
        raise ValueError("invalid split")
    if not dataset or not source_url or not license_note:
        raise ValueError("dataset, source URL and license provenance are required")
    root, source = Path(root).resolve(), Path(source).resolve()
    if not source.is_dir():
        raise ValueError("source must be an existing directory")
    if source == root or source in root.parents:
        raise ValueError("source must not contain the workspace")
    known = {}
    for manifest in sorted((root / "data/manifests").glob("*.json")):
        for record in json.loads(manifest.read_text())["records"]:
            known.setdefault(record["pixel_sha256"], set()).add(record["split"])
    records, objects, seen = [], {}, set()
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"):
            continue
        raw = path.read_bytes()
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"multi-frame image unsupported: {path.name}")
            image.load()
            # Preserve raw bytes; RGB conversion exists only for duplicate detection.
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            pixels = digest(canonical([rgb.width, rgb.height]) + rgb.tobytes())
            width, height, mode = rgb.width, rgb.height, image.mode
        if known.get(pixels, set()) - {split}:
            raise ValueError(f"cross-split duplicate: {path.name}")
        if pixels in seen:
            raise ValueError(f"duplicate image in source: {path.name}")
        seen.add(pixels)
        sha = digest(raw)
        objects[sha] = raw
        records.append(dict(sample_id=pixels, dataset=dataset, split=split,
                            original_path=path.relative_to(source).as_posix(),
                            object_path=f"data/objects/{sha[:2]}/{sha}",
                            sha256=sha, pixel_sha256=pixels, width=width, height=height,
                            source_mode=mode, bytes=len(raw)))
    if not records:
        raise ValueError("no supported images found")
    body = dict(schema_version=1, dataset=dataset, split=split, seed=seed,
                source_url=source_url, license_note=license_note,
                decoder=f"Pillow {pillow_version}", records=records)
    identity = digest(canonical(body))
    init(root)
    for sha, raw in objects.items():
        target = root / f"data/objects/{sha[:2]}/{sha}"
        if target.exists() and digest(target.read_bytes()) != sha:
            raise ValueError("existing object is corrupt")
        if not target.exists():
            atomic_write(target, raw)
    target = root / "data/manifests" / f"{identity}.json"
    atomic_write(target, canonical(body) + b"\n")
    return target

def audit(root, require_ready=False):
    root = Path(root).resolve()
    errors, counts, seen = [], dict.fromkeys(SPLITS, 0), {}
    manifests = sorted((root / "data/manifests").glob("*.json"))
    counted = set()
    for path in manifests:
        body = json.loads(path.read_text())
        if digest(canonical(body)) != path.stem:
            errors.append(f"manifest identity mismatch: {path.name}")
        for row in body["records"]:
            asset = (root / row["object_path"]).resolve()
            if not asset.is_relative_to(root / "data/objects"):
                errors.append("object path outside store")
                continue
            if not asset.is_file() or digest(asset.read_bytes()) != row["sha256"]:
                errors.append(f"missing/corrupt object: {row['sha256']}")
            key = row["pixel_sha256"]
            if key in seen and seen[key] != row["split"]:
                errors.append(f"split leakage: {key}")
            seen[key] = row["split"]
            if (key, row["split"]) not in counted:
                counts[row["split"]] += 1
                counted.add((key, row["split"]))
    if require_ready:
        for split in ("train", "validation"):
            if not counts[split]:
                errors.append(f"no {split} images registered")
    return dict(ok=not errors, scope="data_integrity_and_split_readiness", counts=counts,
                manifests=len(manifests), errors=errors)

def environment(root):
    init(root)
    return dict(python=sys.version, platform=platform.platform(), pillow=pillow_version,
                cpu_count=os.cpu_count(), gpu_required=False,
                stage1_implemented=False)
