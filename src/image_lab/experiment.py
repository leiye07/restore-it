"""Run one configured paired experiment against a frozen source manifest."""

from contextlib import nullcontext
from html import escape
from itertools import combinations
from io import BytesIO
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import tempfile
import time
from uuid import uuid4

import numpy as np
from PIL import Image, features, __version__ as pillow_version

from . import __version__
from .core import atomic_write, canonical, digest
from .metrics import score
from .baselines import MODELS
from .official import ARCHIVE, SHA256 as OFFICIAL_LR_SHA, SOURCE as OFFICIAL_LR_URL, open_official_lr
from .pipeline import aligned_reference, make_pair, preprocess

SHA256 = re.compile(r"[0-9a-f]{64}")


def resolve_config(config, name):
    if not isinstance(config, dict) or config.keys() != {"schema_version", "milestone", "seed", "cases"}:
        raise ValueError("expected schema_version, milestone, seed and cases")
    if config["schema_version"] != 1 or config["milestone"] != 1:
        raise ValueError("expected Milestone 1 config with schema version 1")
    seed = config["seed"]
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if not isinstance(config["cases"], dict) or name not in config["cases"]:
        raise ValueError(f"unknown experiment case: {name}")
    case = config["cases"][name]
    if not isinstance(case, dict):
        raise ValueError("case must be an object")
    track = case.get("track")
    common = {"track", "methods"}
    recipe = "Antialiased Keys bicubic x4, symmetric boundaries, local RGB8"
    if track == "controlled" and case.keys() == common:
        pass
    elif track == "paired" and case.keys() == common:
        recipe = "External paired LR with aligned HR and exact ×4 dimensions"
    elif track == "official" and case.keys() == common:
        recipe = "Published DIV2K validation LR bicubic x4; unchanged decoded RGB pixels"
    elif track == "realistic" and case.keys() == common | {"blur_radius", "noise_sigma", "jpeg_quality"}:
        for key in ("blur_radius", "noise_sigma"):
            value = case[key]
            if type(value) not in (int, float) or not 0 <= value <= 255:
                raise ValueError(f"{key} must be in [0, 255]")
        quality = case["jpeg_quality"]
        if type(quality) is not int or not 1 <= quality <= 100:
            raise ValueError("jpeg_quality must be an integer in [1, 100]")
        recipe = ("Pillow GaussianBlur, antialiased Keys bicubic x4 with symmetric boundaries, "
                  "PCG64 Gaussian noise, round and clip to RGB8, then JPEG 4:2:0")
    else:
        raise ValueError("expected a controlled, official, paired, or realistic x4 case with the associated parameters")
    methods = case["methods"]
    if (not isinstance(methods, list) or not methods
            or any(not isinstance(method, str) or method not in MODELS for method in methods)
            or len(methods) != len(set(methods))):
        raise ValueError(f"methods must be a nonempty list of distinct choices: {sorted(MODELS)}")
    return {
        **case, "name": name, "seed": seed, "scale": 4, "border": 4, "task": "super_resolution",
        "schema_version": 1, "milestone": 1, "degradation": recipe, "device": "cpu",
        "preprocessing": {
            "orientation": "EXIF transpose", "working_space": "sRGB RGB uint8 [0,255]",
            "icc": "embedded profile to sRGB, relative colorimetric; assume sRGB if untagged",
            "alpha": "composite over white in encoded sRGB",
            "crop": "top-left anchor; trim right/bottom to a multiple of scale",
        },
        "metrics": {
            "version": 1, "range": [0, 1], "channel": "RGB",
            "psnr": "joint RGB MSE, peak 1",
            "ssim": "valid 7x7 uniform windows, population covariance, K1=.01, K2=.03, RGB mean",
            "alignment": "same width, height and pixel grid; no registration",
            "border_pixels_per_side": 4,
        },
        "comparison": {"crop": "center", "max_width_height": 192},
    }


def _write_json(directory, name, value):
    atomic_write(directory / name, canonical(value) + b"\n")


def _write_png(directory, name, image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    data = stream.getvalue()
    atomic_write(directory / name, data)
    return {"path": name, "sha256": digest(data), "size": list(image.size)}


def _crop_pair(reference, degraded, source_box, side, scale):
    if side is None:
        return reference, degraded, source_box
    width, height = degraded.size
    size = min(width, height, side)
    x, y = (width - size) // 2, (height - size) // 2
    box = (x, y, x + size, y + size)
    hr_box = tuple(point * scale for point in box)
    source_box = tuple(point + source_box[axis % 2] for axis, point in enumerate(hr_box))
    return reference.crop(hr_box), degraded.crop(box), source_box


def _seed_stability(outputs, perceptual, border):
    stability = []
    for (name_a, a), (name_b, b) in combinations(outputs.items(), 2):
        distance = np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b, dtype=np.int16))
        stability.append({
            "methods": [name_a, name_b],
            **score(a, b, border),
            "lpips": perceptual(a, b, border) if perceptual else None,
            "fraction_pixels_changed_at_least_16": float((distance.max(axis=2) >= 16).mean()),
        })
    return stability


def _evaluate(root, directory, manifest, case, perceptual, paired_lr, models):
    rows, seen = [], set()
    for record in manifest["records"]:
        sample, source_hash = record["sample_id"], record["sha256"]
        if not all(isinstance(value, str) and SHA256.fullmatch(value) for value in (sample, source_hash)):
            raise ValueError("invalid sample or object hash")
        object_path = f"data/objects/{source_hash[:2]}/{source_hash}"
        if (sample in seen or record["object_path"] != object_path
                or record["dataset"] != manifest["dataset"] or record["split"] != manifest["split"]):
            raise ValueError("inconsistent source manifest record")
        seen.add(sample)
        asset = (root / object_path).resolve()
        if not asset.is_relative_to(root / "data/objects"):
            raise ValueError("object path outside store")
        raw = asset.read_bytes()
        if digest(raw) != source_hash:
            raise ValueError(f"corrupt source object: {source_hash}")
        try:
            source, color = preprocess(raw)
            if source.size != (record["width"], record["height"]):
                raise ValueError("oriented dimensions disagree with source manifest")
            seed = int(digest(canonical([case["seed"], sample]))[:16], 16)
            lr_source = None
            if paired_lr is None:
                reference, degraded, crop = make_pair(source, case, seed)
            else:
                reference, crop = aligned_reference(source, case["scale"], case["border"])
                degraded, lr_source = paired_lr.load(record["original_path"], reference.size, case["scale"])
        except ValueError as error:
            raise ValueError(f"{record['original_path']}: {error}") from error

        reference, degraded, crop = _crop_pair(reference, degraded, crop, case.get("lr_crop"), case["scale"])
        prefix = f"images/{sample}"
        assets = {
            "reference": _write_png(directory, f"{prefix}/reference.png", reference),
            "input": _write_png(directory, f"{prefix}/input.png", degraded),
        }
        display = degraded.resize(reference.size, Image.Resampling.NEAREST)
        assets["input_preview"] = _write_png(directory, f"{prefix}/input-preview.png", display)
        width, height = reference.size
        left, top = max(0, (width - 192) // 2), max(0, (height - 192) // 2)
        box = (left, top, min(left + 192, width), min(top + 192, height))
        crops = {}
        for key, image in (("reference", reference), ("input_preview", display)):
            crops[key] = _write_png(directory, f"{prefix}/{key}-crop.png", image.crop(box))
        scores, diffusion_outputs = {}, {}
        for method in case["methods"]:
            start = time.perf_counter()
            output = models[method].upscale(degraded, case["scale"])
            seconds = time.perf_counter() - start
            if output.size != reference.size:
                raise ValueError(f"{method} output dimensions do not align with the reference")
            assets[method] = _write_png(directory, f"{prefix}/{method}.png", output)
            crops[method] = _write_png(directory, f"{prefix}/{method}-crop.png", output.crop(box))
            scores[method] = {
                **score(reference, output, case["border"]),
                "lpips": perceptual(reference, output, case["border"]) if perceptual else None,
                "upscale_seconds": seconds,
            }
            if method.startswith("diffusion-s"):
                diffusion_outputs[method] = output
                scores[method].update(models[method].last_stats)
            if ("realesrgan" in models or "diffusion" in case) and min(degraded.size) >= 7:
                _, reprojected, _ = make_pair(output, {"track": "controlled", "scale": 4, "border": 0}, 0)
                scores[method]["lr_reprojection"] = score(degraded, reprojected, 0)
        rows.append({
            "sample_id": sample, "source_sha256": source_hash, "source_path": record["original_path"],
            "split": record["split"], "seed": seed, "crop_xyxy": crop,
            "preprocessing": color, "assets": assets, "metrics": scores,
            "comparison_crop_xyxy": box, "comparison_crops": crops,
            "official_lr_source": lr_source if case["track"] == "official" else None,
            "external_lr_source": lr_source if case["track"] == "paired" else None,
            **({"seed_stability": _seed_stability(diffusion_outputs, perceptual, case["border"])}
               if diffusion_outputs else {}),
        })
    return rows


def _aggregate(rows, methods):
    summary = {}
    for method in methods:
        scores = [row["metrics"][method] for row in rows]
        psnr = [item["psnr_db"] for item in scores]
        perfect = psnr.count("inf")
        perceptual = [item["lpips"] for item in scores if item["lpips"] is not None]
        summary[method] = {
            "images": len(scores), "perfect_psnr_images": perfect,
            "mean_psnr_db": "inf" if perfect else math.fsum(psnr) / len(scores),
            "mean_ssim": math.fsum(item["ssim"] for item in scores) / len(scores),
            "mean_lpips": math.fsum(perceptual) / len(perceptual) if perceptual else None,
            "mean_upscale_seconds": math.fsum(item["upscale_seconds"] for item in scores) / len(scores),
        }
    return summary


def _report(rows, case, dataset, split):
    title = f"{case['name']} | {dataset} | {split}"
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        f"<title>{escape(title)}</title>",
        "<style>body{font:16px system-ui;margin:2rem}section{border-top:1px solid #ccc}"
        ".panels{display:flex;gap:1rem;overflow:auto}figure{margin:0 0 1rem;min-width:220px}"
        "img{display:block;width:220px;height:auto}</style>",
        f"<h1>{escape(title)}</h1>",
        "<p>Open images at full size to review identity, text, geometry and invented detail. "
        "Reference scores use the quantized outputs.</p>",
    ]
    for row in rows:
        assets = row["assets"]
        crops = row["comparison_crops"]
        panels = [("HR reference", "reference", "reference"),
                  ("LR input (nearest preview)", "input_preview", "input_preview")]
        for method, scores in row["metrics"].items():
            psnr = scores["psnr_db"]
            db = psnr if isinstance(psnr, str) else f"{psnr:.2f}"
            perceptual = scores["lpips"]
            lpips_label = "unmeasured" if perceptual is None else f"{perceptual:.4f}"
            label = f"{method} | PSNR {db} dB | SSIM {scores['ssim']:.4f} | LPIPS {lpips_label}"
            panels.append((label, method, method))
        parts.append(f"<section><h2>{escape(row['source_path'])}</h2><div class='panels'>")
        for label, display, target in panels:
            parts.append(
                f'<figure><a href="{assets[target]["path"]}"><img loading="lazy" '
                f'src="{crops[display]["path"]}" alt="{escape(label)}"></a>'
                f"<figcaption>{escape(label)}</figcaption></figure>"
            )
        parts.append("</div>")
        if row.get("seed_stability"):
            for pair in row["seed_stability"]:
                methods = escape(" and ".join(pair["methods"]))
                lpips = pair["lpips"]
                perceptual = "unmeasured" if lpips is None else f"{lpips:.4f}"
                parts.append(f"<p>{methods} · SSIM {pair['ssim']:.4f} · LPIPS {perceptual} · "
                             f"{pair['fraction_pixels_changed_at_least_16']:.1%} changed RGB pixels</p>")
        parts.append("</section>")
    return ("\n".join(parts) + "\n</html>\n").encode()


def _git_commit(package):
    checkout = package.parent.parent
    if not (checkout / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=2,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _evaluation_records(manifest, subset):
    records = manifest["records"]
    if manifest["dataset"] != "div2k" or manifest["split"] != "validation":
        if subset is not None:
            raise ValueError("DIV2K evaluation subsets require the official validation manifest")
        return records, None
    by_name = {Path(record["original_path"]).name: record for record in records}
    expected = {f"{sample:04d}.png" for sample in range(801, 901)}
    if set(by_name) != expected or len(records) != 100:
        raise ValueError("DIV2K evaluation requires exactly the official 0801.png–0900.png members")
    subset = subset or "validation"
    if subset not in {"validation", "internal-test"}:
        raise ValueError("invalid DIV2K evaluation subset")
    start = 801 if subset == "validation" else 851
    return [by_name[f"{sample:04d}.png"] for sample in range(start, start + 50)], subset


def run(root, config_path, case_name, manifest_id, *, skip_lpips=False, div2k_subset=None,
        official_lr_archive=None, edsr=None, device="auto", paired_lr_manifest=None,
        realesrgan=None, samples=None, lr_crop=None, diffusion=None,
        diffusion_seeds=None, diffusion_options=None):
    started = time.perf_counter()
    if not SHA256.fullmatch(manifest_id):
        raise ValueError("manifest must be a 64-character lowercase SHA-256 identity")
    root = Path(root).resolve()
    config_bytes = Path(config_path).read_bytes()
    case = resolve_config(json.loads(config_bytes), case_name)
    manifest_path = root / "data/manifests" / f"{manifest_id}.json"
    manifest = json.loads(manifest_path.read_bytes())
    if digest(canonical(manifest)) != manifest_id or manifest.get("schema_version") != 1:
        raise ValueError("source manifest identity or schema mismatch")
    if case["track"] == "paired":
        if (manifest.get("split") != "test" or manifest.get("dataset") not in {"realsr", "illustration_holdout"}
                or not paired_lr_manifest or not edsr):
            raise ValueError("external evaluation requires EDSR and paired RealSR or illustration test manifests")
    elif manifest.get("split") not in {"train", "validation"} or manifest.get("dataset") == "user_holdout":
        raise ValueError("paired runs require clean train or validation HR references")
    if not manifest.get("records"):
        raise ValueError("manifest has no source records")

    records, evaluation_subset = _evaluation_records(manifest, div2k_subset)
    if samples is not None:
        requested = set(samples)
        records = [row for row in records if row["original_path"] in requested]
        if not records or len(requested) != len(samples) or len(records) != len(samples):
            raise ValueError("sample paths must be unique members of the selected subset")
        case["samples"] = [row["original_path"] for row in records]
    if lr_crop is not None:
        if type(lr_crop) is not int or not 16 <= lr_crop <= 128:
            raise ValueError("LR crop must be an integer from 16 to 128")
        case["lr_crop"] = lr_crop
    if diffusion and lr_crop is None and any(max(row["width"], row["height"]) // 4 > 128 for row in records):
        raise ValueError("select --lr-crop for diffusion inputs larger than 128 LR pixels")
    if not diffusion and (diffusion_seeds is not None or diffusion_options):
        raise ValueError("diffusion settings require --diffusion")
    case["div2k_subset"] = evaluation_subset
    lr_context = nullcontext()
    if case["track"] == "official":
        if evaluation_subset is None:
            raise ValueError("official LR requires the frozen DIV2K validation manifest")
        lr_path = Path(official_lr_archive) if official_lr_archive else root / "data/raw" / ARCHIVE
        lr_context = open_official_lr(lr_path)
        case["official_lr"] = {"archive_sha256": OFFICIAL_LR_SHA, "source_url": OFFICIAL_LR_URL}
    elif official_lr_archive is not None:
        raise ValueError("--official-lr-archive requires the official track")
    if case["track"] == "paired":
        from .external import ExternalPairs
        source = ExternalPairs(root, manifest, paired_lr_manifest)
        lr_context = nullcontext(source)
        case["external_lr_manifest"] = paired_lr_manifest
    elif paired_lr_manifest is not None:
        raise ValueError("--paired-lr-manifest requires the external paired case")
    models = dict(MODELS)
    if edsr:
        from .edsr import load_adapter
        models["edsr"], model_info = load_adapter(Path(edsr), device)
        training_pixels = model_info.pop("training_pixels")
        if any(row["pixel_sha256"] in training_pixels for row in records):
            raise ValueError("EDSR evaluation overlaps its training pixels")
        case["device"] = model_info["device"]
        case["edsr"] = model_info
        case["methods"] = ["bicubic", "edsr"]
    if realesrgan:
        from .realesrgan import load_realesrgan
        models["realesrgan"], case["realesrgan"] = load_realesrgan(Path(realesrgan), device)
        case["device"] = case["realesrgan"]["device"]
        if not edsr:
            case["methods"] = ["bicubic"]
        case["methods"].append("realesrgan")
    if diffusion:
        from .diffusion import DiffusionSettings, load_diffusion
        seeds = [case["seed"]] if diffusion_seeds is None else diffusion_seeds
        adapters, case["diffusion"] = load_diffusion(
            Path(diffusion), seeds, DiffusionSettings(**(diffusion_options or {})), device,
        )
        models.update(adapters)
        case["device"] = case["diffusion"]["device"]
        if not edsr and not realesrgan:
            case["methods"] = ["bicubic"]
        case["methods"].extend(adapters)
    perceptual = None
    if not skip_lpips:
        from .perceptual import LPIPS
        perceptual = LPIPS(case["device"]) if (edsr or realesrgan or diffusion) else LPIPS()
    case["metrics"]["lpips"] = (
        {"network": "squeeze", "version": "0.1", "range": [-1, 1], "border_pixels_per_side": 4}
        if perceptual else {"status": "skipped"}
    )

    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    destination = runs / uuid4().hex
    with lr_context as official_lr, tempfile.TemporaryDirectory(prefix=".staging-", dir=runs) as temporary:
        directory = Path(temporary)
        rows = _evaluate(root, directory, {**manifest, "records": records}, case, perceptual, official_lr, models)
        aggregates = _aggregate(rows, case["methods"])
        deltas = {}
        if edsr:
            for metric in ("psnr_db", "ssim", "lpips"):
                pairs = [(row["metrics"]["edsr"][metric], row["metrics"]["bicubic"][metric]) for row in rows]
                numeric = [(left, right) for left, right in pairs
                           if isinstance(left, (int, float)) and isinstance(right, (int, float))]
                direction = -1 if metric == "lpips" else 1
                if numeric:
                    deltas[metric] = {
                        "mean_edsr_minus_bicubic": math.fsum(left - right for left, right in numeric) / len(numeric),
                        "edsr_better": sum(direction * (left - right) > 0 for left, right in numeric),
                        "edsr_worse": sum(direction * (left - right) < 0 for left, right in numeric),
                        "scored_pairs": len(numeric),
                    }
        _write_json(directory, "resolved-config.json", case)
        _write_json(directory, "per-image.json", rows)
        _write_json(directory, "aggregate.json", {
            "case": case_name, "task": case["task"], "track": case["track"], "scale": case["scale"],
            "dataset": manifest["dataset"], "split": manifest["split"],
            "div2k_subset": evaluation_subset, "methods": aggregates,
            **({"edsr_comparison": deltas} if edsr else {}),
        })
        report = _report(rows, case, manifest["dataset"], evaluation_subset or manifest["split"])
        atomic_write(directory / "comparisons.html", report)
        package = Path(__file__).parent
        source_hash = digest(canonical({p.name: digest(p.read_bytes()) for p in package.glob("*.py")}))
        _write_json(directory, "provenance.json", {
            "schema_version": 1, "run_id": destination.name, "manifest_sha256": manifest_id,
            "dataset": manifest["dataset"], "split": manifest["split"],
            "source_url": manifest["source_url"], "license_note": manifest["license_note"],
            "source_config_sha256": digest(config_bytes), "resolved_config_sha256": digest(canonical(case)),
            "git_commit": _git_commit(package), "package_source_sha256": source_hash, "seed": case["seed"], "device": case["device"],
            "versions": {"image_lab": __version__, "python": platform.python_version(),
                         "pillow": pillow_version, "numpy": np.__version__,
                         "littlecms2": features.version("littlecms2"),
                         "zlib": features.version("zlib"), "jpeg": features.version("jpg"),
                         "libtiff": features.version("libtiff"), "webp": features.version("webp")},
            "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "lpips": perceptual.provenance if perceptual else None,
            **({"edsr": case["edsr"]} if edsr else {}),
            **({"realesrgan": case["realesrgan"]} if realesrgan else {}),
            **({"diffusion": case["diffusion"]} if diffusion else {}),
            "wall_seconds": time.perf_counter() - started,
            "files": {path.name: digest(path.read_bytes()) for path in directory.iterdir() if path.is_file()},
        })
        directory.rename(destination)
    return {"run": str(destination), "images": len(rows), "case": case_name, "split": manifest["split"]}
