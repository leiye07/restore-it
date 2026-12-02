import argparse
import json
from pathlib import Path
from .core import init, ingest, audit, environment, atomic_write, canonical

def main(argv=None):
    parser = argparse.ArgumentParser(description="Image Lab Milestone 0")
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
        else:
            result = {"manifest": str(ingest(args.root, args.source, args.dataset,
                      args.split, args.source_url, args.license_note, args.seed))}
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(result, indent=2))
    return 1 if result.get("ok") is False else 0

if __name__ == "__main__":
    raise SystemExit(main())
