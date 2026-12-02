import argparse
import json
from pathlib import Path
from .core import init, ingest, audit, environment, atomic_write, canonical

def main(argv=None):
    parser = argparse.ArgumentParser(description="Image Lab")
    parser.add_argument("--root", type=Path, default=Path("."))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    commands.add_parser("doctor")
    check = commands.add_parser("audit")
    check.add_argument("--require-ready", action="store_true")
    register = commands.add_parser("ingest")
    register.add_argument("source", type=Path)
    register.add_argument("--dataset", required=True)
    register.add_argument("--split", choices=("train", "validation", "test"), required=True)
    register.add_argument("--source-url", required=True)
    register.add_argument("--license-note", required=True)
    register.add_argument("--seed", type=int, default=42)
    experiment = commands.add_parser("run", help="run a paired CPU experiment")
    experiment.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    experiment.add_argument("--case", required=True)
    experiment.add_argument("--manifest", required=True, help="source manifest SHA-256")
    experiment.add_argument("--skip-lpips", action="store_true", help="skip LPIPS for diagnostic runs")
    experiment.add_argument("--div2k-subset", choices=("validation", "internal-test"))
    experiment.add_argument("--official-lr-archive", type=Path,
                            help="path to the verified official DIV2K validation x4 LR zip")
    experiment.add_argument("--edsr", type=Path, help="EDSR checkpoint for comparison with bicubic")
    experiment.add_argument("--realesrgan", type=Path, help="official RealESRGAN_x4plus checkpoint")
    experiment.add_argument("--diffusion", type=Path, help="local pinned Stability AI ×4 checkpoint directory")
    experiment.add_argument("--diffusion-seed", type=int, action="append")
    experiment.add_argument("--diffusion-steps", type=int)
    experiment.add_argument("--diffusion-noise", type=int)
    experiment.add_argument("--diffusion-guidance", type=float)
    experiment.add_argument("--diffusion-source-blend", type=float)
    experiment.add_argument("--lr-crop", type=int, help="aligned center crop, measured in LR pixels")
    experiment.add_argument("--sample", action="append", help="select an exact source relative path; repeatable")
    experiment.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    experiment.add_argument("--paired-lr-manifest", help="frozen LR manifest for an external test set")
    training = commands.add_parser("train", help="train or resume EDSR ×4")
    training.add_argument("--config", type=Path, default=Path("configs/edsr.json"))
    training.add_argument("--train-manifest", required=True)
    training.add_argument("--validation-manifest", required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    training.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            init(args.root)
            result = {"initialized": str(args.root.resolve())}
        elif args.command == "doctor":
            result = environment(args.root)
            atomic_write(args.root / "reports/environment.json", canonical(result) + b"\n")
        elif args.command == "audit":
            result = audit(args.root, args.require_ready)
        elif args.command == "run":
            from .experiment import run
            diffusion_options = {key: value for key, value in {
                "steps": args.diffusion_steps, "noise": args.diffusion_noise,
                "guidance": args.diffusion_guidance, "source_blend": args.diffusion_source_blend,
            }.items() if value is not None}
            result = run(args.root, args.config, args.case, args.manifest, skip_lpips=args.skip_lpips,
                         div2k_subset=args.div2k_subset, official_lr_archive=args.official_lr_archive,
                         edsr=args.edsr, device=args.device, paired_lr_manifest=args.paired_lr_manifest,
                         realesrgan=args.realesrgan, samples=args.sample, lr_crop=args.lr_crop,
                         diffusion=args.diffusion, diffusion_seeds=args.diffusion_seed,
                         diffusion_options=diffusion_options)
        elif args.command == "train":
            from .training import train
            result = train(args.root, args.config, args.train_manifest, args.validation_manifest,
                           args.output, device=args.device, resume=args.resume)
        else:
            result = {"manifest": str(ingest(args.root, args.source, args.dataset,
                      args.split, args.source_url, args.license_note, args.seed))}
    except (ValueError, OSError, KeyError, ImportError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(result, indent=2))
    return 1 if result.get("ok") is False else 0

if __name__ == "__main__":
    raise SystemExit(main())
