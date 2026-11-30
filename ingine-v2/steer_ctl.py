#!/usr/bin/env python3
"""Zero-restart live steering controller for titan's Inkling-2-Mini vLLM server.

Atomically updates `/dev/shm/inkling2_steering.json` (or `--ctrl`), which every
TP worker polls every 50 ms when `INKLING2_STEERING=1` is enabled — hot-swapping
persistent GPU steering buffers with zero restart and zero KV-cache flush.

Examples:
  python3 steer_ctl.py set --path ~/dev/llm/inkling-2-mini/squidling-sm86/steering/concise.safetensors --strength 0.8
  python3 steer_ctl.py set --path concise.safetensors --strength 0.7 --mode top_k --top-k 512
  python3 steer_ctl.py clear
  python3 steer_ctl.py status
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

DEFAULT_CTRL = Path(os.environ.get("INKLING2_STEERING_CTRL", "/dev/shm/inkling2_steering.json"))


def write_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ctrl", type=Path, default=DEFAULT_CTRL)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_set = sub.add_parser("set", help="Set one or more steering profiles")
    sp_set.add_argument("--path", action="append", required=True, help="Path to .safetensors steering profile")
    sp_set.add_argument("--strength", action="append", type=float, default=[], help="Strength multiplier per profile")
    sp_set.add_argument("--mode", default="full", choices=["full", "top_k", "bias_only"])
    sp_set.add_argument("--top-k", type=int, default=512)

    sub.add_parser("clear", help="Disable all active steering vectors")
    sub.add_parser("status", help="Show current steering control JSON")

    args = p.parse_args()
    if args.cmd == "status":
        if not args.ctrl.exists():
            print(json.dumps({"active": False, "ctrl": str(args.ctrl)}))
        else:
            print(args.ctrl.read_text(encoding="utf-8").strip())
        return 0

    if args.cmd == "clear":
        write_atomic(args.ctrl, {"clear": True, "layers": []})
        print(f"Cleared steering ({args.ctrl})")
        return 0

    layers = []
    for idx, prof in enumerate(args.path):
        strength = args.strength[idx] if idx < len(args.strength) else 1.0
        resolved = str(Path(prof).expanduser().resolve())
        layers.append(
            {
                "path": resolved,
                "strength": strength,
                "mode": args.mode,
                "top_k": args.top_k,
            }
        )
    write_atomic(args.ctrl, {"clear": False, "layers": layers})
    print(f"Applied {len(layers)} steering layer(s) -> {args.ctrl}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
