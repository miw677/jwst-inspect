"""Own orbital integration in a persistent CPU process with a session-bound protocol."""

import argparse
import contextlib
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

from .common import Activity, atomic_json, utc
from .dynamics import Propagator
from .ephemeris import Reference
from .force_telemetry import force_budget
from .kinematics import snapshot_kinematics


def encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unsupported physics protocol value: {type(value).__name__}")


def propagate_chain(physics, epochs, decorate):
    """The same sequential propagate calls a client would issue one at a time, answered together: the final snapshot carries the decorated intermediates."""
    epochs = [float(value) for value in epochs]
    if len(epochs) < 2 or any(later <= earlier for earlier, later in zip(epochs, epochs[1:], strict=False)):
        raise ValueError("a propagation chain needs at least two strictly increasing epochs")
    intermediates = [decorate(physics.propagate(et)) for et in epochs[:-1]]
    result = physics.propagate(epochs[-1])
    result["intermediate_snapshots"] = intermediates
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--session", required=True)
    parser.add_argument("--directory", required=True, type=Path)
    args = parser.parse_args()
    output = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        config = json.loads((args.attempt / "outputs/config.json").read_text())
        physics = Propagator(Reference(args.attempt, config), args.attempt, Activity(args.attempt))
        physics.cancel_path = args.directory / "stop.request"
        atomic_json(
            args.directory / "identity.json",
            {
                "pid": os.getpid(),
                "parent_pid": os.getppid(),
                "session": args.session,
                "executable": sys.executable,
                "configuration": config,
                "gpu_context": False,
                "utc": utc(),
            },
        )
    def decorate(result):
        """Every world snapshot leaves the worker with its branch seed, frame kinematics and force telemetry."""
        if "states" in result:
            result["branch_seed_et"] = physics.seed_et
            result["frame_kinematics"] = snapshot_kinematics(physics, result)
            result["force_budget"] = force_budget(physics, result)
        return result

    for line in sys.stdin:
        request = json.loads(line)
        closing = False
        try:
            if request["session"] != args.session:
                raise ValueError("stale physics session rejected")
            with contextlib.redirect_stdout(sys.stderr):
                command = request["command"]
                if command == "seed":
                    physics.mode = request["mode"]
                    result = physics.seed(float(request["et"]))
                elif command == "propagate":
                    if request["branch"] != physics.branch:
                        raise ValueError("stale physics branch rejected")
                    physics.mode = request["mode"]
                    result = physics.propagate(float(request["et"]))
                elif command == "propagate_chain":
                    if request["branch"] != physics.branch:
                        raise ValueError("stale physics branch rejected")
                    physics.mode = request["mode"]
                    result = propagate_chain(physics, request["epochs"], decorate)
                elif command == "close":
                    physics.close()
                    closing = True
                    result = {"closed": True}
                elif command == "paths":
                    from .paths import reference_paths

                    result = reference_paths(args.attempt, physics.ref, int(request["year"]))
                else:
                    raise ValueError(f"unknown physics command {command}")
                decorate(result)
            response = {"status": "success", "session": args.session, "id": request["id"], "result": result}
        except Exception as exc:
            response = {
                "status": "error",
                "session": args.session,
                "id": request.get("id"),
                "message": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        output.write(json.dumps(response, default=encode, allow_nan=False) + "\n")
        output.flush()
        if closing:
            break
    physics.close()


if __name__ == "__main__":
    main()
