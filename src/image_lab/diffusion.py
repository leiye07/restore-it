"""Pinned Stability AI diffusion ×4 weights and seeded RGB inference."""

from dataclasses import asdict, dataclass
from hashlib import file_digest, sha1
from importlib.metadata import version
import math

import numpy as np
from PIL import Image
import torch

MODEL = "stabilityai/stable-diffusion-x4-upscaler"
REVISION = "572c99286543a273bfd17fac263db5a77be12c4c"
ASSETS = {
    "low_res_scheduler/scheduler_config.json": "615fdb58220250bb05bc9f1382327683a4e96728",
    "model_index.json": "707195f27097fb84d29f56c8a0ea9300b5b36a83",
    "scheduler/scheduler_config.json": "3def213b5da2e3dc8b82e313d106374e70cc7a34",
    "text_encoder/config.json": "113c9c05070fd0647f57884af1a15871a64dd298",
    "text_encoder/model.fp16.safetensors": "681c555376658c81dc273f2d737a2aeb23ddb6d1d8e5b3a7064636d359a22668",
    "tokenizer/merges.txt": "76e821f1b6f0a9709293c3b6b51ed90980b3166b",
    "tokenizer/special_tokens_map.json": "ae0c5be6f35217e51c4c000fd325d8de0294e99c",
    "tokenizer/tokenizer_config.json": "887ab066b7264fd29980113a98db6acd349db0e5",
    "tokenizer/vocab.json": "469be27c5c010538f845f518c4f5e8574c78f7c8",
    "unet/config.json": "b14ab7fbdf9d227b0ebd443de6502c2a0f69e109",
    "unet/diffusion_pytorch_model.fp16.safetensors": "473c61882010d657c0c3aa27f62ee85d4b8cd3b40a4877b19a05d05bb4df20bb",
    "vae/config.json": "3dca8898737c4bbb92ccd502b080507483ad1728",
    "vae/diffusion_pytorch_model.fp16.safetensors": "68e6ec66e1d85ad6f5d017b1489626b36677522cdb568191ef9d5a2ee1df308d",
}


@dataclass(frozen=True)
class DiffusionSettings:
    steps: int = 20
    noise: int = 20
    guidance: float = 1.0
    source_blend: float = 0.0

    def __post_init__(self):
        if type(self.steps) is not int or not 1 <= self.steps <= 100:
            raise ValueError("diffusion steps must be an integer from 1 to 100")
        if type(self.noise) is not int or not 0 <= self.noise <= 350:
            raise ValueError("diffusion noise must be an integer from 0 to 350")
        for label, number, low, high in (
            ("guidance", self.guidance, 1, 5), ("source blend", self.source_blend, 0, 1)
        ):
            if type(number) not in (int, float) or not math.isfinite(number) or not low <= number <= high:
                raise ValueError(f"diffusion {label} must be in [{low}, {high}]")


def verified_assets(directory):
    for name, expected in ASSETS.items():
        with (directory / name).open("rb") as stream:
            if name.endswith(".safetensors"):
                actual = file_digest(stream, "sha256").hexdigest()
            else:
                raw = stream.read()
                actual = sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
        if actual != expected:
            raise ValueError(f"diffusion checkpoint integrity mismatch: {name}")
    return dict(ASSETS)


class DiffusionAdapter:
    def __init__(self, pipeline, seed, settings, device):
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("diffusion seeds must be nonnegative 63-bit integers")
        self.pipeline = pipeline
        self.seed = seed
        self.settings = settings
        self.device = device
        self.last_stats = {}

    @torch.inference_mode()
    def upscale(self, image, scale):
        if image.mode != "RGB" or type(scale) is not int or scale != 4:
            raise ValueError("diffusion requires RGB input and scale 4")
        width, height = image.size
        if max(width, height) > 128:
            raise ValueError("diffusion supports at most 128 pixels per LR side; select an aligned --lr-crop")
        padding = ((0, (-height) % 8), (0, (-width) % 8), (0, 0))
        padded = Image.fromarray(np.pad(np.asarray(image), padding, mode="edge"))
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        cfg = self.settings
        output = self.pipeline(
            prompt="", image=padded, num_inference_steps=cfg.steps, noise_level=cfg.noise,
            guidance_scale=cfg.guidance, generator=torch.Generator("cpu").manual_seed(self.seed),
        ).images[0]
        if self.device == "cuda":
            self.last_stats = {
                "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
        if output.mode != "RGB" or output.size != (padded.width * 4, padded.height * 4):
            raise ValueError("diffusion output failed RGB ×4 shape validation")
        output = output.crop((0, 0, width * 4, height * 4))
        if cfg.source_blend:
            source = image.resize(output.size, Image.Resampling.BICUBIC)
            output = Image.blend(output, source, cfg.source_blend)
        return output


def load_diffusion(directory, seeds, settings, device):
    from diffusers import StableDiffusionUpscalePipeline

    if device not in ("auto", "cuda") or not torch.cuda.is_available():
        raise ValueError("the verified fp16 diffusion pipeline requires CUDA")
    if len(seeds) != len(set(seeds)) or not seeds or len(seeds) > 8 or any(
        type(seed) is not int or not 0 <= seed < 2**63 for seed in seeds
    ):
        raise ValueError("provide one to eight distinct nonnegative 63-bit diffusion seeds")
    assets = verified_assets(directory)
    pipeline = StableDiffusionUpscalePipeline.from_pretrained(
        str(directory), torch_dtype=torch.float16, variant="fp16", local_files_only=True, use_safetensors=True,
    )
    pipeline.enable_model_cpu_offload()
    pipeline.enable_vae_tiling()
    pipeline.set_progress_bar_config(disable=True)
    return {f"diffusion-s{seed}": DiffusionAdapter(pipeline, seed, settings, "cuda") for seed in seeds}, {
        "model": MODEL, "revision": REVISION, "license": "CreativeML Open RAIL++-M",
        "checkpoint_hashes": assets, "settings": asdict(settings), "seeds": list(seeds),
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "diffusers": version("diffusers"), "transformers": version("transformers"),
        "accelerate": version("accelerate"), "safetensors": version("safetensors"),
        "scheduler": type(pipeline.scheduler).__name__, "low_res_scheduler": type(pipeline.low_res_scheduler).__name__,
        "prompt": "", "device": "cuda", "dtype": "float16", "model_cpu_offload": True, "vae_tiling": True,
        "max_lr_side": 128,
    }
