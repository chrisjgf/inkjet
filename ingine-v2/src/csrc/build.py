#!/usr/bin/env python3
"""Build the inkling2_sm86_ops CUDA extension for sm_86 (RTX A6000).

Compiles src/csrc/binding.cpp, src/csrc/conv_mix_sm86.cu,
src/csrc/loop_blend_sm86.cu, src/csrc/moe_route_sm86.cu and
src/csrc/dflash2_topk_sm86.cu into inkling2_sm86_ops*.so under <repo>/build/.
Optionally copies the .so into a --out-dir.

Usage:
    python3 src/csrc/build.py [--out-dir <dir>] [--jobs <n>]
"""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent  # ingine-opt repo root
CSRC = Path(__file__).resolve().parent
SOURCES = [
    CSRC / "binding.cpp",
    CSRC / "conv_mix_sm86.cu",
    CSRC / "loop_blend_sm86.cu",
    CSRC / "moe_route_sm86.cu",
    CSRC / "dflash2_topk_sm86.cu",
    CSRC / "mxfp8_to_nvfp4_sm86.cu",
    CSRC / "steering_sm86.cu",
]
REQUIRED_HEADER = CSRC / "ops_sm86.h"

CXX_FLAGS = ["-O3", "-std=c++20"]
# No --use_fast_math: the kernels need exact fp32 rounding / rsqrt.
NVCC_FLAGS = [
    "-O3",
    "-std=c++20",
    "-gencode=arch=compute_86,code=sm_86",
    "-Xptxas=-v",
    "--expt-relaxed-constexpr",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="copy the built .so into this directory after a successful build",
    )
    parser.add_argument("--jobs", type=int, default=None, help="ninja parallelism (MAX_JOBS)")
    args = parser.parse_args()

    missing = [s for s in SOURCES if not s.exists()] + (
        [] if REQUIRED_HEADER.exists() else [REQUIRED_HEADER]
    )
    if missing:
        for s in missing:
            print(f"error: missing source {s}", file=sys.stderr)
        sys.exit(1)

    if args.jobs is not None:
        os.environ["MAX_JOBS"] = str(args.jobs)

    try:
        import torch
        from torch.utils.cpp_extension import CUDA_HOME, load
    except ImportError as e:
        print(
            "error: torch is not importable; run this inside the "
            "titan vllm-venv-df2-opt (or another venv with torch + nvcc).\n"
            f"  ({e})",
            file=sys.stderr,
        )
        sys.exit(1)

    nvcc = Path(CUDA_HOME) / "bin" / "nvcc" if CUDA_HOME else None
    nvcc_label = str(nvcc) if nvcc and nvcc.exists() else ("nvcc not found" if not CUDA_HOME else str(nvcc))
    c_compiler = os.environ.get("CXX", "c++")

    print(f"python:    {sys.executable}")
    print(f"torch:     {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"compiler:  {c_compiler} (host), {nvcc_label} (nvcc)")
    print(f"cxx flags: {CXX_FLAGS}")
    print(f"nvcc flags: {NVCC_FLAGS}")
    print(f"sources:   {', '.join(str(s) for s in SOURCES)}")

    build_dir = ROOT / "build"
    build_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    load(
        name="inkling2_sm86_ops",
        sources=[str(s) for s in SOURCES],
        extra_cflags=CXX_FLAGS,
        extra_cuda_cflags=NVCC_FLAGS,
        build_directory=str(build_dir),
        verbose=True,
    )
    elapsed = time.time() - started

    built = sorted(build_dir.glob("inkling2_sm86_ops*.so"))
    if not built:
        print(f"error: no inkling2_sm86_ops*.so produced in {build_dir}", file=sys.stderr)
        sys.exit(1)
    so_path = built[0]
    print(f"built in {elapsed:.1f}s: {so_path}")

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        target = args.out_dir / so_path.name
        shutil.copy2(so_path, target)
        print(f"copied to: {target}")


if __name__ == "__main__":
    main()
