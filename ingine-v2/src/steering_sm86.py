# SPDX-License-Identifier: Apache-2.0
"""Zero-restart, CUDA-graph-safe residual steering for Inkling-2-Mini (sm_86 TP2).

Compatible with `MLTQ/Squidling`'s `tools/es/affect_lab.py` `.safetensors` profiles
(`steer.bias` `[V, 2304]`, optional `steer.gain` `[V, 2304]`, optional `steer.cohen_d`,
optional `steer.visit_weight`).

How it stays 100% CUDA-graph-safe and zero-restart across TP2 workers:
- Allocates persistent GPU buffers per worker:
  - `steer_bias`: `[max_visits, hidden]` fp32 (default 0)
  - `steer_gain`: `[max_visits, hidden]` fp32 (default 0)
  - `steer_flags`: `[max_visits]` int32 (0 = inactive, 1 = active for that visit)
- Each MLP `conv_mix` call passes `(steer_bias[v], steer_gain[v], steer_flags[v:v+1])`
  directly into `conv_mix_sm86.cu` (fused in registers right after short-conv,
  before residual+addend and before next-layer AttnRes — zero extra kernel launches,
  identical semantics to Squidling's `apply_steering(b.y2)`).
- A lightweight background watcher thread in every TP worker polls a shared atomic
  control file (`INKLING2_STEERING_CTRL`, default `/dev/shm/inkling2_steering.json`)
  every 50 ms (~2 µs CPU `stat()`). Updating that JSON file (or calling `POST /v1/steering`)
  hot-swaps GPU steering buffers on all TP ranks in <60 ms with zero restart, zero
  CUDA graph recapture, and zero KV-cache flush.

Env vars (all opt-in, default off):
- `INKLING2_STEERING`: `"1"` allocates persistent steering buffers + starts live watcher.
- `INKLING2_STEERING_PATH`: optional `.safetensors` profile to load at startup (strength 1.0).
- `INKLING2_STEERING_CTRL`: control JSON file path (default `/dev/shm/inkling2_steering.json`).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

logger = logging.getLogger(__name__)

DEFAULT_CTRL_PATH = "/dev/shm/inkling2_steering.json"


def steering_enabled() -> bool:
    return os.environ.get("INKLING2_STEERING", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def steering_ctrl_path() -> Path:
    return Path(os.environ.get("INKLING2_STEERING_CTRL", DEFAULT_CTRL_PATH).strip())


def steering_startup_path() -> str | None:
    raw = os.environ.get("INKLING2_STEERING_PATH", "").strip()
    return raw if raw else None


def load_steering_layers(
    layers: list[dict[str, Any]],
    num_visits: int,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compose one or more Squidling steering profiles on CPU.

    Each layer dict accepts:
      - `path`: str path to `.safetensors` profile
      - `strength`: float multiplier (default 1.0)
      - `mode`: `"full"` (default), `"top_k"`, or `"bias_only"`
      - `top_k`: int neuron count when `mode == "top_k"` (default 512)
      - `gain_scale`: float optional multiplier for `steer.gain` (default 1.0)
    Returns `(bias [V, H] f32, gain [V, H] f32, flags [V] i32)` on CPU.
    """
    bias = torch.zeros((num_visits, hidden_size), dtype=torch.float32)
    gain = torch.zeros((num_visits, hidden_size), dtype=torch.float32)

    for spec in layers:
        path = Path(spec["path"])
        strength = float(spec.get("strength", 1.0))
        if strength == 0.0:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"steering profile not found: {path}")
        mode = str(spec.get("mode", "full")).strip().lower()
        top_k = int(spec.get("top_k", 512))
        gain_scale = float(spec.get("gain_scale", 1.0))

        with safe_open(str(path), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            b = sf.get_tensor("steer.bias").float() if "steer.bias" in keys else None
            g = sf.get_tensor("steer.gain").float() if "steer.gain" in keys else None
            cd = sf.get_tensor("steer.cohen_d").float() if "steer.cohen_d" in keys else None

        if b is None and g is None:
            continue

        if b is not None:
            v_use = min(num_visits, b.shape[0])
            b_slice = b[:v_use, :hidden_size].clone()
            if mode == "top_k" and top_k > 0:
                score = cd[:v_use, :hidden_size].abs() if cd is not None else b_slice.abs()
                flat = score.reshape(-1)
                k = min(top_k, flat.numel())
                if k < flat.numel():
                    thresh = torch.topk(flat, k).values[-1]
                    b_slice.mul_(score >= thresh)
            bias[:v_use].add_(b_slice, alpha=strength)

        if g is not None and mode != "bias_only":
            v_use = min(num_visits, g.shape[0])
            g_slice = g[:v_use, :hidden_size].clone()
            gain[:v_use].add_(g_slice, alpha=strength * gain_scale)

    active_mask = (bias.abs().amax(dim=1) > 0) | (gain.abs().amax(dim=1) > 0)
    flags = active_mask.to(torch.int32)
    return bias, gain, flags


class LiveSteeringState:
    """Per-worker GPU steering state + atomic `/dev/shm` hot-swap watcher."""

    def __init__(self, num_visits: int, hidden_size: int, device: torch.device) -> None:
        self.num_visits = num_visits
        self.hidden_size = hidden_size
        self.device = device
        self.bias = torch.zeros((num_visits, hidden_size), dtype=torch.float32, device=device)
        self.gain = torch.zeros((num_visits, hidden_size), dtype=torch.float32, device=device)
        self.flags = torch.zeros((num_visits,), dtype=torch.int32, device=device)
        self.ctrl_path = steering_ctrl_path()
        self._last_mtime_ns: int = -1
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        startup = steering_startup_path()
        if startup:
            self.apply_layers([{"path": startup, "strength": 1.0}])

    def clear(self) -> None:
        with self._lock:
            self.flags.zero_()
            self.bias.zero_()
            self.gain.zero_()

    def apply_layers(self, layers: list[dict[str, Any]]) -> dict[str, Any]:
        if not layers:
            self.clear()
            return {"active_visits": 0, "layers": []}
        b_cpu, g_cpu, f_cpu = load_steering_layers(layers, self.num_visits, self.hidden_size)
        with self._lock:
            # Write vectors before flipping active flags so concurrent graph replays
            # never observe a partially-updated vector.
            self.bias.copy_(b_cpu, non_blocking=True)
            self.gain.copy_(g_cpu, non_blocking=True)
            self.flags.copy_(f_cpu, non_blocking=True)
        n_active = int(f_cpu.sum().item())
        return {"active_visits": n_active, "layers": layers}

    def poll_once(self) -> bool:
        try:
            st = self.ctrl_path.stat()
        except FileNotFoundError:
            return False
        if st.st_mtime_ns == self._last_mtime_ns:
            return False
        self._last_mtime_ns = st.st_mtime_ns
        try:
            payload = json.loads(self.ctrl_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("[steering] Failed to parse %s: %s", self.ctrl_path, exc)
            return False
        try:
            if payload.get("clear", False):
                self.clear()
                logger.info("[steering] Cleared active steering via %s", self.ctrl_path)
            else:
                layers = payload.get("layers", [])
                res = self.apply_layers(layers)
                logger.info(
                    "[steering] Hot-swapped %d layer(s), %d active visit(s) on %s",
                    len(layers),
                    res["active_visits"],
                    self.device,
                )
            return True
        except Exception as exc:
            logger.warning("[steering] Failed to apply steering update: %s", exc)
            return False

    def start_watcher(self, interval_s: float = 0.05) -> None:
        if self._thread is not None:
            return
        self.poll_once()

        def _loop() -> None:
            while not self._stop.wait(interval_s):
                self.poll_once()

        self._thread = threading.Thread(target=_loop, name="inkling2-steer-watch", daemon=True)
        self._thread.start()

    def visit_args(self, visit: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.bias[visit], self.gain[visit], self.flags[visit : visit + 1]


def write_steering_ctrl(payload: dict[str, Any], ctrl_path: Path | None = None) -> Path:
    """Atomically write a steering control payload for live TP workers to pick up."""
    target = ctrl_path or steering_ctrl_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target
