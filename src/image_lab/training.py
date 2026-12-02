"""Deterministic training, local MLflow, and restartable EDSR checkpoints."""

from contextlib import contextmanager
from hashlib import file_digest
import math
import os
from pathlib import Path
import json
import tempfile
from threading import Event, Thread
from queue import Full, Queue

import numpy as np
from PIL import __version__ as pillow_version
import torch
from torch.nn import functional as F

from .core import atomic_write, canonical, digest
from .edsr import EDSR, device_for
from .train_data import patch_sets

DEFAULTS = {
    "architecture": {"channels": 32, "blocks": 8, "residual_scale": 1.0},
    "loss": "l1", "edge_weight": 0.1, "learning_rate": 1e-4,
    "lr_milestones": [25000, 40000], "lr_gamma": 0.5, "batch_size": 8, "steps": 50000,
    "validation_every": 2000, "checkpoint_every": 5000, "seed": 42, "hr_patch": 128,
}


def resolve_training(config):
    if not isinstance(config, dict) or config.keys() - DEFAULTS.keys():
        raise ValueError("unexpected training configuration fields")
    config = {**DEFAULTS, **config}
    architecture = config["architecture"]
    if not isinstance(architecture, dict) or architecture.keys() - DEFAULTS["architecture"].keys():
        raise ValueError("unexpected EDSR architecture fields")
    architecture = {**DEFAULTS["architecture"], **architecture}
    config["architecture"] = architecture
    for key, number in {**{k: config[k] for k in (
        "batch_size", "steps", "validation_every", "checkpoint_every", "hr_patch")},
        "channels": architecture["channels"], "blocks": architecture["blocks"]}.items():
        if type(number) is not int or number < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["hr_patch"] < 16 or config["hr_patch"] % 4:
        raise ValueError("HR patch must be a multiple of four and at least 16 pixels")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    for key, number in {**{k: config[k] for k in ("edge_weight", "learning_rate", "lr_gamma")},
                        "residual_scale": architecture["residual_scale"]}.items():
        if type(number) not in (float, int) or not math.isfinite(number) or number <= 0:
            raise ValueError(f"{key} must be finite and positive")
    milestones = config["lr_milestones"]
    if (not isinstance(milestones, list) or any(type(s) is not int or s < 1 for s in milestones)
            or milestones != sorted(set(milestones))):
        raise ValueError("lr_milestones must be distinct increasing positive steps")
    if config["loss"] not in ("l1", "mse", "l1-edge"):
        raise ValueError("loss must be l1, mse, or l1-edge")
    return config


def loss_function(output, target, name, weight):
    if name == "mse":
        return F.mse_loss(output, target)
    loss = F.l1_loss(output, target)
    if name == "l1-edge":
        edge = (F.l1_loss(output.diff(dim=-1), target.diff(dim=-1))
                + F.l1_loss(output.diff(dim=-2), target.diff(dim=-2))) / 2
        loss = loss + weight * edge
    return loss


def _tensors(samples, device):
    return tuple(torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
                 .to(device, dtype=torch.float32).div_(255) for images in zip(*samples))


@contextmanager
def _batches(dataset, first, last, batch, seed):
    queue = Queue(maxsize=3)
    stopped = Event()

    def put(item):
        while not stopped.is_set():
            try:
                queue.put(item, timeout=0.2)
                return
            except Full:
                pass

    def produce():
        try:
            for step in range(first, last + 1):
                if stopped.is_set():
                    return
                rng = np.random.default_rng([seed, step])
                indices = rng.integers(len(dataset.records), size=batch)
                put([dataset.sample(index, rng) for index in indices])
        except Exception as error:
            put(error)

    worker = Thread(target=produce, daemon=True)
    worker.start()
    try:
        yield queue
    finally:
        stopped.set()
        worker.join()


@torch.inference_mode()
def _validate(model, dataset, device, batch):
    model.eval()
    scores = []
    for start in range(0, len(dataset.records), batch):
        samples = [dataset.sample(i) for i in range(start, min(start + batch, len(dataset.records)))]
        lr, hr = _tensors(samples, device)
        output = model(lr).clamp(0, 1).mul(255).round().div(255)
        mse = (output[:, :, 4:-4, 4:-4] - hr[:, :, 4:-4, 4:-4]).square().mean((1, 2, 3))
        scores.extend((-10 * mse.clamp_min(1e-12).log10()).tolist())
    model.train()
    return float(np.mean(scores))


def _save(path, state):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stage = Path(stream.name)
        try:
            torch.save(state, stream)
            stream.close()
            stage.replace(path)
        finally:
            stage.unlink(missing_ok=True)


def _tracker(root, run_id, params):
    from mlflow.tracking import MlflowClient

    folder = root / "runs" / "mlflow"
    folder.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=folder.as_uri())
    if run_id:
        client.get_run(run_id)
    else:
        experiment = client.get_experiment_by_name("edsr-x4")
        eid = experiment.experiment_id if experiment else client.create_experiment("edsr-x4")
        run_id = client.create_run(eid).info.run_id
        for key, value in params.items():
            client.log_param(run_id, key, value)
    return client, run_id


def train(root, config_path, train_id, validation_id, destination, *, device="auto", resume=False):
    root = Path(root).resolve()
    destination = Path(destination).resolve()
    config = resolve_training(json.loads(Path(config_path).read_bytes()))
    resolved = device_for(device)
    implementation = Path(__file__).parent
    source = digest(canonical({p.name: digest(p.read_bytes()) for p in implementation.glob("*.py")}))
    identity = {"training_manifest": train_id, "validation_manifest": validation_id,
                "device": str(resolved), "torch": str(torch.__version__), "numpy": np.__version__,
                "implementation_sha256": source, "pillow": pillow_version,
                "cuda": torch.version.cuda if resolved.type == "cuda" else None,
                "accelerator": torch.cuda.get_device_name(resolved) if resolved.type == "cuda" else None,
                "threads": torch.get_num_threads()}
    state = None
    if resume:
        state = torch.load(destination / "latest.pt", map_location="cpu", weights_only=True)
        if (state.get("schema_version") != 1 or state.get("model") != "edsr-x4"
                or any(state.get(key) != value for key, value in identity.items())
                or {k: v for k, v in state["config"].items() if k != "steps"} !=
                   {k: v for k, v in config.items() if k != "steps"}
                or config["steps"] < state["step"]):
            raise ValueError("resume requires identical data, device, code and training configuration except steps")
    elif destination.exists():
        raise ValueError("output already exists; use --resume or choose a new output directory")
    training, validation = patch_sets(root, train_id, validation_id, config["hr_patch"])
    if state and state["step"] == config["steps"]:
        return {"output": str(destination), "step": state["step"], "best_psnr_db": state["best"]}
    destination.mkdir(parents=True, exist_ok=resume)
    if state:
        log = destination / "metrics.jsonl"
        if log.is_file():
            committed = [line for line in log.read_bytes().splitlines()
                         if line.endswith(b"}") and json.loads(line)["step"] <= state["step"]]
            atomic_write(log, b"".join(line + b"\n" for line in committed))
    atomic_write(destination / "resolved-config.json", canonical(config) + b"\n")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(config["seed"])
    previous_mode = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        return _train_steps(root, config, destination, identity, training, validation, resolved, state)
    finally:
        torch.use_deterministic_algorithms(previous_mode)


def _train_steps(root, cfg, destination, identity, training, validation, device, state):
    from mlflow.entities import Metric
    from time import time
    model = EDSR(**cfg["architecture"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, cfg["lr_milestones"], cfg["lr_gamma"])
    first, best, run_id = 1, None, None
    if state:
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first, best, run_id = state["step"] + 1, state["best"], state["mlflow_run_id"]
    client, run_id = _tracker(root, run_id, {**identity, **cfg, "output": str(destination)})
    outcome = "FAILED"
    try:
        with _batches(training, first, cfg["steps"], cfg["batch_size"], cfg["seed"]) as batches:
            for step in range(first, cfg["steps"] + 1):
                samples = batches.get()
                if isinstance(samples, Exception):
                    raise samples
                lr, hr = _tensors(samples, device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_function(model(lr), hr, cfg["loss"], cfg["edge_weight"])
                if not torch.isfinite(loss):
                    raise ValueError(f"non-finite loss at step {step}")
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), math.inf, error_if_nonfinite=True)
                rate = optimizer.param_groups[0]["lr"]
                optimizer.step()
                scheduler.step()
                metrics = {"loss": loss.item(), "grad_norm": grad.item(), "learning_rate": rate}
                last = step == cfg["steps"]
                validate = last or step % cfg["validation_every"] == 0
                improved = False
                if validate:
                    psnr = _validate(model, validation, device, cfg["batch_size"])
                    if not math.isfinite(psnr):
                        raise ValueError(f"non-finite validation PSNR at step {step}")
                    metrics["validation_psnr_db"] = psnr
                    improved = best is None or psnr > best
                    if improved:
                        best = psnr
                timestamp = int(time() * 1000)
                client.log_batch(run_id, metrics=[
                    Metric(name, value, timestamp, step) for name, value in metrics.items()
                ])
                with (destination / "metrics.jsonl").open("ab") as log:
                    log.write(canonical({"step": step, **metrics}) + b"\n")
                periodic = step % cfg["checkpoint_every"] == 0
                if periodic or validate:
                    snapshot = {**identity, "schema_version": 1, "model": "edsr-x4",
                                "config": cfg, "step": step, "best": best, "mlflow_run_id": run_id,
                                "training_pixels": sorted(row["pixel_sha256"] for row in training.records),
                                "weights": model.state_dict(), "optimizer": optimizer.state_dict(),
                                "scheduler": scheduler.state_dict()}
                    if improved:
                        _save(destination / "best.pt", snapshot)
                    if periodic:
                        _save(destination / f"step-{step:07d}.pt", snapshot)
                    _save(destination / "latest.pt", snapshot)
        outcome = "FINISHED"
    finally:
        client.set_terminated(run_id, outcome)
    with (destination / "best.pt").open("rb") as stream:
        sha = file_digest(stream, "sha256").hexdigest()
    summary = {**identity, "output": str(destination), "step": cfg["steps"], "best_psnr_db": best,
               "best_sha256": sha, "mlflow_run_id": run_id, "config": cfg}
    atomic_write(destination / "summary.json", canonical(summary) + b"\n")
    return summary
