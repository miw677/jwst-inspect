"""Run the scripted controller in the native Pilot runtime.

The two modes share the same scene, PhysX loop, policy adapter, mission rules,
and benchmark output.  ``webrtc`` only keeps Pilot's streamed UI visible.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import runpy
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _set(name: str, value: object) -> None:
    os.environ[name] = str(value)


def run(args: argparse.Namespace) -> None:
    """Translate CLI options into native Pilot knobs and start the runtime."""

    if args.episodes < 1 or args.max_steps < 1:
        raise ValueError("--episodes and --max-steps must be positive")
    if args.control_dt <= 0.0:
        raise ValueError("--control-dt must be positive")

    out_dir = Path(args.out_dir).resolve()
    _set("SCRIPTED_MODE", args.mode)
    _set("SCRIPTED_CONTROLLER", args.controller)
    _set("SCRIPTED_EPISODES", args.episodes)
    _set("SCRIPTED_MAX_STEPS", args.max_steps)
    _set("SCRIPTED_CONTROL_DT", args.control_dt)
    _set("SCRIPTED_ABORT_EVERY", args.abort_every)
    _set("SCRIPTED_ABORT_TRIGGER_STEP", args.abort_trigger_step)
    _set("SCRIPTED_GATE_MIN_EPISODES", args.gate_min_episodes)
    _set("SCRIPTED_REQUIRE_GREEN", int(args.require_green))
    _set("SCRIPTED_OUT_DIR", out_dir)
    _set("SCRIPTED_LINGER_SECONDS", args.linger_seconds)
    _set("SEED", args.seed)
    _set("PILOT_OUT", out_dir / "pilot_native")
    _set("PILOT_TIME_WARP", args.time_warp)
    _set(
        "PILOT_MAX_SESSION_S",
        args.episodes * args.max_steps * args.control_dt
        + args.linger_seconds
        + 300.0,
    )
    if args.target_usd:
        _set("PILOT_JWST", Path(args.target_usd).resolve())
    if args.inspector_usd:
        _set("PILOT_CRAFT_USD", Path(args.inspector_usd).resolve())
    if args.event:
        _set("PILOT_EVENT", args.event)

    runpy.run_module("environment.pilot_runtime", run_name="__main__")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("headless", "webrtc"), default="headless"
    )
    parser.add_argument(
        "--controller", choices=("scripted", "manual"), default="scripted"
    )
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--abort-every", type=int, default=0)
    parser.add_argument("--abort-trigger-step", type=int, default=600)
    parser.add_argument("--max-steps", type=int, default=2400)
    parser.add_argument("--control-dt", type=float, default=0.1)
    parser.add_argument("--gate-min-episodes", type=int, default=1)
    parser.add_argument("--time-warp", type=float, default=0.0)
    parser.add_argument("--linger-seconds", type=float, default=0.0)
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "out"))
    parser.add_argument("--target-usd", default="")
    parser.add_argument("--inspector-usd", default="")
    parser.add_argument("--event", choices=("", "shower"), default="")
    parser.add_argument("--require-green", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
