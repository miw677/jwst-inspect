"""Independent directional-coverage and telemetry checks, adapted from Christian Coffrant.

Original: ccoffrant/ab-completion, f1d7360ae25cd5246d589cd8c9915a4840a90e8e.
Original script SHA-256: c1c21e9262f3a979f9f3ac9f276d1247785198c07abf98e7040a160cdd73b287.
Run ``python -m autonomous.evaluation.coverage_validation [--out DIRECTORY] [--no-plots]``.
These are CPU synthetic geometry fixtures, not spacecraft flights, mesh visibility or region acceptance.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import secrets
import subprocess
import sys

import numpy as np
import torch

from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase
from autonomous.environment.flight_math import fibonacci_sphere
from autonomous.environment.task_rules import update_mission_progress, visible_patch_mask
from autonomous.evaluation.metrics import OnlineEpisodeMetrics, compute_episode_metrics
from autonomous.evaluation.artifact_io import atomic_json


SOURCE_FILES = (
    "autonomous/evaluation/coverage_validation.py", "autonomous/environment/definitions.py",
    "autonomous/environment/flight_math.py", "autonomous/environment/task_rules.py",
    "autonomous/evaluation/metrics.py", "autonomous/evaluation/recorder.py",
)


def angular_oracle(views, normals, angle):
    """Measure each angular distance independently of the production dot-product threshold."""
    return np.asarray([
        [math.degrees(math.atan2(np.linalg.norm(np.cross(view, normal)), float(np.dot(view, normal)))) <= angle
         for normal in normals]
        for view in views
    ])


def validate():
    """Run Christian's ten geometry, backend-parity and known-trajectory metric checks on CPU."""
    checks = {}
    axes = np.concatenate((np.eye(3), -np.eye(3)))
    checks["six_axis_exact_visibility"] = bool(np.array_equal(
        visible_patch_mask(axes, axes, 20.0), np.eye(6, dtype=bool),
    ))
    normals = np.asarray(fibonacci_sphere(256))
    views = np.asarray(fibonacci_sphere(32))
    angle = 35.0
    oracle = angular_oracle(views, normals, angle)
    checks["8192_independent_angular_comparisons"] = bool(np.array_equal(
        visible_patch_mask(views, normals, angle), oracle,
    ))
    tensor_visibility = visible_patch_mask(torch.tensor(views), torch.tensor(normals), angle).numpy()
    checks["numpy_torch_visibility_parity"] = bool(np.array_equal(tensor_visibility, oracle))
    sphere = np.asarray(fibonacci_sphere(4096))
    angles = np.asarray([15.0, 30.0, 45.0, 60.0, 80.0])
    exact = (1 - np.cos(np.radians(angles))) / 2
    sampled = np.asarray([
        visible_patch_mask(np.array([[0.0, 0.0, 1.0]]), sphere, half_angle).mean() for half_angle in angles
    ])
    max_area_error = float(np.max(np.abs(exact - sampled)))
    checks["sphere_cap_area_within_one_patch"] = max_area_error <= 1 / 4096

    cfg = FreeFlyerConfig(hold_min_steps=1, coverage_half_angle_deg=angle, coverage_patches=256)
    measured = _coverage_progress(views, normals, cfg)
    expected = np.maximum.accumulate(oracle, axis=0).mean(axis=1)
    checks["runtime_coverage_matches_oracle_at_every_step"] = bool(np.allclose(
        measured, expected, atol=1e-7, rtol=0,
    ))
    checks["numpy_torch_progress_parity"] = bool(np.allclose(
        measured, _coverage_progress(views, normals, cfg, tensor=True), atol=1e-7, rtol=0,
    ))

    # Two perpendicular segments are 3 + 4 = 7 m; range is known at all three sample positions.
    rows = _known_trajectory_rows()
    batch = compute_episode_metrics(rows, standoff_target_m=10.0, coverage_target=0.35)
    online = OnlineEpisodeMetrics(standoff_target_m=10.0, coverage_target=0.35)
    for row in rows:
        online.append(row)
    summary = online.summary(pointing_p95=1.0)
    checks["batch_streaming_all_shared_metrics_match"] = all(
        key in summary and _equal_metric(value, summary[key]) for key, value in batch.items()
    )
    checks["known_path_length_7m"] = math.isclose(batch["path_length_m"], 7.0)
    checks["known_standoff_mae"] = math.isclose(
        batch["standoff_mae_m"], (math.sqrt(109) + math.sqrt(205) - 20) / 3,
    )
    checks["known_coverage_target_time_0_3s"] = math.isclose(batch["time_to_coverage_target_s"], 0.3)
    return {
        "checks": checks, "passed": all(checks.values()), "coverage": measured.tolist(),
        "oracle": expected.tolist(), "angles": angles.tolist(), "exact_area": exact.tolist(),
        "sampled_area": sampled.tolist(), "max_area_error": max_area_error,
        "normals": normals.tolist(), "final_mask": np.any(oracle[:8], axis=0).tolist(),
        "telemetry_metrics": batch, "seed": 50,
        "geometry": "synthetic unit sphere; directional proxy, no occlusion",
        "scope": "CPU synthetic fixtures; not flight, mesh, image or per-region acceptance",
        "metric_parity_scope": "Batch and streaming share an accumulator; known values are independent checks.",
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
    }


def run_validation(output=None, *, plots=True):
    """Save one distinct validation record and return its path and measured checks; never overwrite a run."""
    directory, lock = _reserve_output(output)
    try:
        result = validate()
        result.update(_source_evidence())
        result["created_at"] = datetime.now(timezone.utc).isoformat()
        result["plots"] = {"status": "disabled"}
        produced = ["validation.json", "coverage.csv"]
        # Publish numerical evidence before optional rendering so a renderer failure cannot erase the checks.
        atomic_json(directory / "validation.json", result)
        with (directory / "coverage.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["viewpoint", "runtime_coverage_fraction", "oracle_coverage_fraction"])
            writer.writerows(zip(range(1, len(result["coverage"]) + 1), result["coverage"], result["oracle"]))
        if plots:
            try:
                produced.extend(_write_plots(directory, result))
                result["plots"] = {"status": "created"}
            except ImportError as error:
                result["plots"] = {"status": "unavailable", "reason": str(error)}
                print(f"Plots unavailable: {error}. Numerical records are saved; use --no-plots to omit plots.",
                      file=sys.stderr)
        atomic_json(directory / "validation.json", result)
        for image_name in ("coverage-validation.png", "coverage-progression.gif"):
            if image_name in produced:
                sidecar = image_name + ".json"
                atomic_json(directory / sidecar, result)
                produced.append(sidecar)
        # Only files created by this run are evidence, even if another process writes into the directory.
        atomic_json(directory / "manifest.json", {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in sorted(produced)
        })
        return directory, result
    finally:
        lock.unlink(missing_ok=True)


def main(argv=None):
    """Keep the original --out entry point; omission uses the shared Scripted validation result directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New or empty result directory; existing records are never replaced")
    parser.add_argument("--no-plots", action="store_true", help="Save JSON and CSV without Matplotlib/Pillow")
    args = parser.parse_args(argv)
    try:
        directory, result = run_validation(args.out, plots=not args.no_plots)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"passed": result["passed"], "checks": result["checks"], "output": str(directory)}))
    return 0 if result["passed"] else 1


def _coverage_progress(views, normals, cfg, *, tensor=False):
    """Feed fixed viewpoints through the current mission rules without integrating a spacecraft."""
    convert = torch.tensor if tensor else np.asarray
    phase = convert([int(MissionPhase.APPROACH)])
    abort, hold = convert([False]), convert([0])
    covered = convert(np.zeros((1, len(normals)), dtype=bool))
    fractions = []
    for step, direction in enumerate(views, 1):
        progress = update_mission_progress(
            phase=phase, abort_requested=abort, abort_trigger_step=convert([-1]), step_count=convert([step]),
            hold_steps=hold, covered=covered, radial_direction=convert(direction[None]),
            surface_normals=convert(normals), range_m=convert([cfg.standoff_m]), speed_mps=convert([0.0]), cfg=cfg,
        )
        phase, abort, hold, covered = progress.phase, progress.abort_requested, progress.hold_steps, progress.covered
        fractions.append(float(progress.coverage_fraction[0]))
    return np.asarray(fractions)


def _known_trajectory_rows():
    """Build Christian's analytical three-point trajectory fixture, separate from flight evidence."""
    positions = np.asarray([[10.0, 0.0, 0.0], [10.0, 3.0, 0.0], [14.0, 3.0, 0.0]])
    rows = []
    for index, position in enumerate(positions):
        row = {
            "episode_id": 1, "seed": 50, "dt_s": 0.1, "phase": "inspect", "position_m": position,
            "range_m": float(np.linalg.norm(position)), "coverage_fraction": [0.1, 0.2, 0.4][index],
            "speed_mps": 0.1, "angular_speed_radps": 0.0, "reward": 0.0, "task_success": index == 2,
            "camera_pointing_error_deg": 1.0, "camera_aligned": True,
            "translation_effort_ns": 0.01, "attitude_effort_nms": 0.001,
            "nbv_goal_reached_event": False, "abort_requested": False, "abort_trigger_event": False,
            "abort_success": False, "termination_reason": "mission_success" if index == 2 else "",
        }
        for name in ("keepout", "corridor", "velocity", "angular_velocity"):
            row[name + "_violation"] = False
        rows.append(row)
    return rows


def _equal_metric(left, right):
    """Compare scalar metrics, preserving undefined no-Abort values in the parity check."""
    if isinstance(left, float):
        return (math.isnan(left) and math.isnan(right)) or math.isclose(left, right, abs_tol=1e-12)
    return left == right


def _reserve_output(output):
    """Reserve an empty explicit directory or a unique directory under the account's unified output root."""
    if output is None:
        from interface.task_storage import default_output_root

        parent = Path(default_output_root()).expanduser().resolve() / "scripted/validation"
        parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        for _ in range(128):
            directory = parent / f"{stamp}_coverage_{secrets.token_hex(3)}"
            try:
                directory.mkdir()
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError("Cannot reserve a unique coverage validation directory")
    else:
        directory = Path(output).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise FileExistsError(f"Validation output already contains files: {directory}; choose a new directory")
    lock = directory / ".validation.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write("Coverage validation is writing this record.\n")
    return directory, lock


def _source_evidence():
    """Hash the actual tested sources; optional Git metadata is anchored to this package, not the shell cwd."""
    package = Path(__file__).resolve().parents[2]
    revision = None
    try:
        process = subprocess.run(
            ["git", "-C", str(package), "rev-parse", "HEAD"], capture_output=True, text=True,
            timeout=5, check=False,
        )
        if process.returncode == 0:
            revision = process.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    hashes = {name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in SOURCE_FILES}
    return {
        "source_revision": revision, "script_sha256": hashes[SOURCE_FILES[0]], "source_sha256": hashes,
        "source_revision_note": "Git HEAD is optional context; source hashes identify tested uncommitted content.",
        "upstream": {"author": "Christian Coffrant", "commit": "f1d7360ae25cd5246d589cd8c9915a4840a90e8e"},
    }


def _write_plots(directory, result):
    """Render the original analytical comparison and progression animation with optional plotting packages."""
    import matplotlib
    from PIL import Image  # Check the GIF dependency before producing either image.

    del Image
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    style = {"font.size": 11, "figure.facecolor": "#121212", "axes.facecolor": "#121212",
             "savefig.facecolor": "#121212", "text.color": "#e8e8e8",
             "axes.spines.top": False, "axes.spines.right": False}
    normals = np.asarray(result["normals"])
    mask = np.asarray(result["final_mask"])
    viewpoints = np.arange(1, len(result["coverage"]) + 1)
    with plt.style.context("dark_background"), plt.rc_context(style):
        fig = plt.figure(figsize=(14, 8), layout="constrained")
        try:
            fig.suptitle("Coverage and trajectory metrics validation", fontsize=20, fontweight="bold")
            ax = fig.add_subplot(221, projection="3d")
            ax.scatter(*normals[~mask].T, c="#64748b", s=15, label="Unseen")
            ax.scatter(*normals[mask].T, c="#76b900", s=23, label="Covered")
            ax.set(title="256 proxy patches · after 8 synthetic viewpoints", xlabel="X", ylabel="Y", zlabel="Z")
            ax.legend(loc="upper left", fontsize=9)
            ax = fig.add_subplot(222)
            ax.plot(viewpoints, 100 * np.asarray(result["oracle"]), color="#76b900", lw=3,
                    label="Independent geometry oracle")
            ax.plot(viewpoints, 100 * np.asarray(result["coverage"]), ".", color="#00a58e", label="Runtime metric")
            ax.set(title="Runtime coverage at every step", xlabel="Synthetic viewpoint",
                   ylabel="Directional coverage (%)", ylim=(0, 105))
            ax.legend()
            ax = fig.add_subplot(223)
            ax.plot(result["angles"], 100 * np.asarray(result["exact_area"]), "o-", label="Exact spherical-cap area")
            ax.plot(result["angles"], 100 * np.asarray(result["sampled_area"]), "x", ms=10,
                    label="4,096-patch estimate")
            ax.set(title="Known geometry validates the coverage scale", xlabel="Visibility half-angle (degrees)",
                   ylabel="Sphere area (%)")
            ax.legend()
            ax = fig.add_subplot(224)
            ax.axis("off")
            lines = [f"{sum(result['checks'].values())}/{len(result['checks'])} acceptance checks passed", "",
                     "NumPy and Torch: same coverage progression", "Batch and streaming: same episode metrics",
                     "Known path: 7.00 m · target reached at 0.30 s", "",
                     "Synthetic geometry validation, not a flight demo.",
                     "Coverage is a directional proxy. It does not", "claim camera visibility or JWST mesh coverage."]
            ax.text(0.02, 0.95, "\n".join(lines), va="top", fontsize=13, linespacing=1.5)
            fig.savefig(directory / "coverage-validation.tmp.png", dpi=150)
            (directory / "coverage-validation.tmp.png").replace(directory / "coverage-validation.png")
        finally:
            plt.close(fig)

        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        try:
            points = left.scatter(normals[:, 0], normals[:, 2], c="#64748b", s=25)
            left.set(xlabel="X", ylabel="Z", title="Directional patches · X/Z projection", aspect="equal")
            right.plot(viewpoints, 100 * np.asarray(result["oracle"]), color="#64748b", label="Geometry oracle")
            line, = right.plot([], [], color="#76b900", lw=3, label="Runtime coverage")
            right.set(xlim=(1, len(viewpoints)), ylim=(0, 105), xlabel="Synthetic viewpoint", ylabel="Coverage (%)")
            right.legend(loc="lower right")
            masks = angular_oracle(np.asarray(fibonacci_sphere(len(viewpoints))), normals, 35.0)

            def frame(index):
                """Show accumulated independent visibility beside the runtime coverage series."""
                seen = np.any(masks[:index + 1], axis=0)
                points.set_color(np.where(seen, "#76b900", "#64748b"))
                line.set_data(viewpoints[:index + 1], 100 * np.asarray(result["coverage"][:index + 1]))
                fig.suptitle(f"Synthetic validation · viewpoint {index + 1}/{len(viewpoints)} · not a flight simulation")
                return points, line

            animation = FuncAnimation(fig, frame, frames=len(viewpoints), interval=200)
            animation.save(directory / "coverage-progression.tmp.gif", writer=PillowWriter(fps=5), dpi=100)
            (directory / "coverage-progression.tmp.gif").replace(directory / "coverage-progression.gif")
        finally:
            plt.close(fig)
    return ["coverage-validation.png", "coverage-progression.gif"]


if __name__ == "__main__":
    raise SystemExit(main())
