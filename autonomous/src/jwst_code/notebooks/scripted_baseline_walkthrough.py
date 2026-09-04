# %% [markdown]
# # 1. Scripted Flight Evidence
#
# This runnable walkthrough connects the saved Isaac/PhysX evidence to the same
# mission, controller, NBV, and evaluation code used by `run_autonomous.py`.
#
# **recorded state → 18-D observation → 6-DoF action → flight evidence → gate**

# %% [markdown]
# ## Contents
#
# 1. [Setup & Evidence](#2-setup--evidence)
# 2. [Environment Contract](#3-environment-contract)
# 3. [Policy Decision](#4-policy-decision)
# 4. [NBV Guidance](#5-nbv-guidance)
# 5. [Episode Metrics](#6-episode-metrics)
# 6. [Flight Control](#7-flight-control)
# 7. [3D Trajectory](#8-3d-trajectory)
# 8. [Abort Response](#9-abort-response)
# 9. [Scene Evidence](#10-scene-evidence)
# 10. [Runtime Summary](#11-runtime-summary)

# %% [markdown]
# ## 2. Setup & Evidence
#
# `RUN_MODE="full"` loads both Simple and Group 1 runs. Use `RUN_MODE="test"`
# to load only Simple while checking the notebook structure.

# %%
# Import dependencies, expose parameters, and locate the project and evidence.
from dataclasses import replace  # Update immutable mission configurations.
from pathlib import Path  # Resolve project, evidence, and output paths.
import json  # Read saved gate metadata.
import os  # Accept reproducible environment overrides.
import sys  # Add the discovered project root to the import path.
import time  # Measure notebook wall-clock time.

from IPython.display import Image, display  # Render bounded notebook outputs.
import matplotlib.pyplot as plt  # Build labeled evidence figures.
import numpy as np  # Prepare geometry and controller inputs.
import pandas as pd  # Read and display CSV evidence as tables.
import psutil  # Sample CPU, memory, disk, and network usage.
import torch  # Execute the production scripted controller on CPU.

RUN_MODE = os.environ.get("RUN_MODE", "full").strip().lower()
RANDOM_SEED = 50
SAMPLE_EPISODE_ID = 1
PLOT_DPI = 120
assert RUN_MODE in {"full", "test"}, "RUN_MODE must be 'full' or 'test'."

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
notebook_started_s = time.perf_counter()
process = psutil.Process()
disk_start = psutil.disk_io_counters()
network_start = psutil.net_io_counters()
resource_samples = []
figure_paths = []

search_root = Path.cwd().resolve()
project_root = None
for candidate in (search_root, *search_root.parents):
    if (candidate / "autonomous").is_dir() and (candidate / "scenes").is_dir():
        project_root = candidate
        break
    if (candidate / "jwst_code" / "autonomous").is_dir():
        project_root = candidate / "jwst_code"
        break
assert project_root is not None, "Run from the Capstone or jwst_code tree."
sys.path.insert(0, str(project_root))

from autonomous.controllers.scripted_controller import ScriptedFlightController  # Production 6-DoF controller.
from autonomous.evaluation.metrics import compute_episode_metrics, compute_gate_summary  # Production metrics and gate.
from autonomous.mission.definitions import DEFAULT_MISSION_CONFIG, TargetRelativeState  # Shared state contract.
from autonomous.mission.rules import fibonacci_sphere, select_next_view, visible_patch_mask  # Production NBV rules.

local_evidence = project_root / "report" / ".tmp" / "evidence"
workstation_evidence = Path("/data/scratch/hzhang/report_09_03_evidence")
evidence_root = Path(
    os.environ.get(
        "JWST_REPORT_EVIDENCE",
        str(local_evidence if local_evidence.exists() else workstation_evidence),
    )
).expanduser().resolve()
default_output = (
    Path("/data/scratch/hzhang/notebook_report_09_03")
    if Path("/data/scratch/hzhang").is_dir()
    else project_root / "report" / ".tmp" / "notebook_report_09_03"
)
output_root = Path(os.environ.get("JWST_NOTEBOOK_OUTPUT", str(default_output))).expanduser().resolve()
output_root.mkdir(parents=True, exist_ok=True)

resource_samples.append(
    {
        "stage": "setup",
        "elapsed_s": time.perf_counter() - notebook_started_s,
        "cpu_percent": psutil.cpu_percent(interval=None),
        "rss_mb": process.memory_info().rss / 2**20,
        "gpu_mb": torch.cuda.memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0,
    }
)
print(f"Mode={RUN_MODE}; seed={RANDOM_SEED}; project={project_root}")
print(f"Evidence={evidence_root}; figures={output_root}")
print(f"Python={sys.version.split()[0]}; NumPy={np.__version__}; Torch={torch.__version__}")

# %%
# Load saved telemetry, episode summaries, and scene metadata without recreating runtime logic.
scene_labels = {"simple": "Simple", "group1": "Group 1"}
selected_scenes = ("simple", "group1") if RUN_MODE == "full" else ("simple",)
runs = {}
for scene in selected_scenes:
    run_dir = evidence_root / f"{scene}_batch"
    episode_path, = sorted((run_dir / "metrics").glob("*_episodes.csv"))
    gate_path, = sorted((run_dir / "metrics").glob("*_gate.json"))
    telemetry_path, = sorted((run_dir / "telemetry").glob("*.csv"))
    runs[scene] = {
        "label": scene_labels[scene],
        "episodes": pd.read_csv(episode_path),
        "telemetry": pd.read_csv(telemetry_path),
        "gate": json.loads(gate_path.read_text(encoding="utf-8")),
        "episode_path": episode_path,
        "telemetry_path": telemetry_path,
    }

resource_samples.append(
    {
        "stage": "data loaded",
        "elapsed_s": time.perf_counter() - notebook_started_s,
        "cpu_percent": psutil.cpu_percent(interval=None),
        "rss_mb": process.memory_info().rss / 2**20,
        "gpu_mb": torch.cuda.memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0,
    }
)
source_summary = pd.DataFrame(
    [
        {
            "scene": run["label"],
            "episodes": len(run["episodes"]),
            "telemetry_rows": len(run["telemetry"]),
            "gate_green": bool(run["gate"]["gate_green"]),
            "telemetry_file": run["telemetry_path"].name,
        }
        for run in runs.values()
    ]
)
display(source_summary)
print(f"Loaded {source_summary['telemetry_rows'].sum():,} recorded PhysX steps.")

# %% [markdown]
# ## 3. Environment Contract
#
# `IsaacInspectionEnv` loads either USD scene, reads PhysX pose and velocity,
# passes state to the selected controller, applies world-frame force and torque,
# updates mission safety and coverage, and records telemetry. Scene geometry
# changes; the environment class and policy interface do not.

# %%
# Reconstruct each scene-specific mission configuration from the saved runtime metadata.
configs = {}
for scene, run in runs.items():
    metadata = run["gate"]["scene"]
    configs[scene] = replace(
        DEFAULT_MISSION_CONFIG,
        keepout_m=float(metadata["keepout_m"]),
        standoff_m=float(metadata["standoff_m"]),
        max_range_m=float(metadata["outer_range_m"]),
    )

contract_fields = {
    "keepout_m": "Keep-Out Radius (m)",
    "standoff_m": "Target Standoff (m)",
    "max_range_m": "Outer Range (m)",
    "velocity_limit_mps": "Speed Limit (m/s)",
    "angular_velocity_limit_radps": "Angular-Rate Limit (rad/s)",
    "corridor_half_angle_deg": "Corridor Half-Angle (deg)",
    "camera_alignment_tolerance_deg": "Camera Tolerance (deg)",
    "coverage_patches": "Coverage Patches",
    "view_candidates": "NBV Candidates",
}
contract_table = pd.DataFrame(
    {
        run["label"]: [getattr(configs[scene], field) for field in contract_fields]
        for scene, run in runs.items()
    },
    index=contract_fields.values(),
)
display(contract_table)
print("Simple and Group 1 share one environment contract and differ only in scene-derived geometry.")

# %% [markdown]
# ## 4. Policy Decision
#
# A recorded state is converted by `TargetRelativeState` into the production
# 18-D observation. `ScriptedFlightController` then returns normalized
# **Fx, Fy, Fz, Tx, Ty, Tz**; the environment scales these commands before the
# next PhysX step.

# %%
# Build the real 18-D observation from one recorded inspection state.
sample_scene = selected_scenes[0]
sample_run = runs[sample_scene]
sample_episode = sample_run["telemetry"].query("episode_id == @SAMPLE_EPISODE_ID").reset_index(drop=True)
inspection_rows = sample_episode.index[sample_episode["phase"].eq("inspect")]
assert len(inspection_rows), "The selected episode has no inspection state."
sample_index = int(inspection_rows[0])
sample = sample_episode.iloc[sample_index]
sample_config = configs[sample_scene]

position = sample[[f"position_{axis}_m" for axis in "xyz"]].to_numpy(dtype=float).reshape(1, 3)
quaternion = sample[[f"quaternion_{axis}" for axis in "xyzw"]].to_numpy(dtype=float).reshape(1, 4)
linear_velocity = sample[[f"linear_velocity_{axis}_mps" for axis in "xyz"]].to_numpy(dtype=float).reshape(1, 3)
angular_velocity = sample[[f"angular_velocity_{axis}_radps" for axis in "xyz"]].to_numpy(dtype=float).reshape(1, 3)
state = TargetRelativeState(position, quaternion, linear_velocity, angular_velocity)
observation = state.to_policy_observation(
    coverage_fraction=float(sample["coverage_fraction"]),
    abort_requested=bool(sample["abort_requested"]),
    cfg=sample_config,
)
observation_names = [
    "position_x", "position_y", "position_z",
    "quaternion_x", "quaternion_y", "quaternion_z", "quaternion_w",
    "linear_velocity_x", "linear_velocity_y", "linear_velocity_z",
    "angular_velocity_x", "angular_velocity_y", "angular_velocity_z",
    "standoff_error", "coverage", "speed", "range", "abort_requested",
]
observation_table = pd.DataFrame(
    {"component": observation_names, "normalized_value": observation[0]}
)
display(observation_table)
print(f"Observation shape={observation.shape}; phase={sample['phase']}; range={sample['range_m']:.3f} m")

# %%
# Call the production scripted controller for one fresh 6-DoF policy decision.
candidate_tensor = torch.tensor(fibonacci_sphere(sample_config.view_candidates), dtype=torch.float32)
goal_index = int(sample["navigation_goal_index"])
navigation_goal = candidate_tensor[goal_index].reshape(1, 3)
scene_metadata = sample_run["gate"]["scene"]
mission_origin = np.asarray(scene_metadata["mission_origin_m"], dtype=float)
visual_center = np.asarray(scene_metadata["visual_target_center_m"], dtype=float)
pointing_direction = visual_center - (position[0] + mission_origin)
pointing_direction /= np.linalg.norm(pointing_direction)

controller = ScriptedFlightController(sample_config)
controller.reset()
action = controller.act(
    torch.as_tensor(observation, dtype=torch.float32),
    navigation_goal=navigation_goal,
    pointing_direction=torch.as_tensor(pointing_direction.reshape(1, 3), dtype=torch.float32),
    inspection_enabled=torch.tensor([True]),
)[0].detach().cpu().numpy()
action_names = ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]
physical_action = np.r_[
    action[:3] * sample_config.max_thrust_n,
    action[3:] * sample_config.max_torque_nm,
]
action_units = ["N", "N", "N", "N m", "N m", "N m"]
action_table = pd.DataFrame(
    {
        "command": action_names,
        "normalized": action,
        "physical": physical_action,
        "unit": action_units,
    }
)
display(action_table)
print("This is a fresh policy call on recorded state, not a row-for-row replay assertion.")

# %% [markdown]
# ## 5. NBV Guidance
#
# `visible_patch_mask()` reconstructs directional proxy coverage from recorded
# viewpoints. `select_next_view()` then scores the same 256 Fibonacci-sphere
# candidates used at runtime and selects the best uncovered view after travel cost.

# %%
# Reconstruct directional coverage and call the production NBV planner.
surface_normals = np.asarray(fibonacci_sphere(sample_config.coverage_patches))
candidate_directions = np.asarray(fibonacci_sphere(sample_config.view_candidates))
covered = np.zeros((1, sample_config.coverage_patches), dtype=bool)
for _, row in sample_episode.iloc[: sample_index + 1].iterrows():
    if row["phase"] not in {"hold", "inspect"}:
        continue
    if abs(float(row["range_m"]) - sample_config.standoff_m) > 2.0 * sample_config.standoff_tolerance_m:
        continue
    viewpoint = row[[f"position_{axis}_m" for axis in "xyz"]].to_numpy(dtype=float).reshape(1, 3)
    viewpoint /= np.linalg.norm(viewpoint, axis=1, keepdims=True)
    covered |= visible_patch_mask(viewpoint, surface_normals, sample_config.coverage_half_angle_deg)

current_direction = position / np.linalg.norm(position, axis=1, keepdims=True)
selected_index, selected_goal = select_next_view(
    current_direction=current_direction,
    covered=covered,
    candidate_directions=candidate_directions,
    surface_normals=surface_normals,
    half_angle_deg=sample_config.coverage_half_angle_deg,
    travel_weight=sample_config.nbv_travel_weight,
)
figure = plt.figure(figsize=(7, 6))
axis = figure.add_subplot(111, projection="3d")
coverage_mask = covered[0]
axis.scatter(*surface_normals[~coverage_mask].T, s=10, color="#B8BDC7", alpha=0.55, label="Uncovered")
axis.scatter(*surface_normals[coverage_mask].T, s=18, color="#76B900", label="Covered")
axis.scatter(*selected_goal[0], s=130, color="#7C3AED", marker="*", label=f"Next view #{int(selected_index[0])}")
axis.set(title="NBV Decision From Recorded Coverage", xlabel="X", ylabel="Y", zlabel="Z")
axis.set_box_aspect((1, 1, 1))
axis.legend(loc="upper left")
nbv_figure = output_root / "nbv_guidance.png"
figure.savefig(nbv_figure, dpi=PLOT_DPI, bbox_inches="tight")
figure_paths.append(nbv_figure)
plt.show()
print(f"Coverage={covered.mean():.4f}; selected candidate={int(selected_index[0])}; saved={nbv_figure}")

# %% [markdown]
# ## 6. Episode Metrics
#
# Raw telemetry is grouped by episode and passed to the production
# `compute_episode_metrics()` and `compute_gate_summary()` functions. The
# notebook does not maintain a second copy of metric or gate formulas.

# %%
# Recompute saved episode metrics and verify the official gate checks.
recomputed = {}
metric_rows = []
for scene, run in runs.items():
    config = configs[scene]
    episode_results = []
    for episode_id, frame in run["telemetry"].groupby("episode_id", sort=True):
        episode_records = frame.to_dict(orient="records")
        episode_results.append(
            compute_episode_metrics(
                episode_records,
                standoff_target_m=config.standoff_m,
                coverage_target=config.coverage_target,
            )
        )
    gate = compute_gate_summary(
        episode_results,
        standoff_target_m=config.standoff_m,
        min_episodes=int(run["gate"]["required_episode_count"]),
        coverage_target=config.coverage_target,
        require_abort_episode=True,
    )
    assert gate["checks"] == run["gate"]["checks"]
    recomputed[scene] = {"episodes": episode_results, "gate": gate}
    nominal = [episode for episode in episode_results if not episode["abort_injected"]]
    violation_count = sum(
        episode[f"{name}_violation_count"]
        for episode in episode_results
        for name in ("keepout", "corridor", "velocity", "angular_velocity")
    )
    metric_rows.append(
        {
            "scene": run["label"],
            "successful_episodes": f"{sum(bool(item['task_success']) for item in episode_results)}/{len(episode_results)}",
            "min_nominal_coverage": min(item["final_coverage"] for item in nominal),
            "mean_standoff_mae_m": gate["mean_standoff_mae_m"],
            "mean_camera_aligned": gate["mean_camera_aligned_fraction"],
            "safety_violations": violation_count,
            "gate": "PASS" if gate["gate_green"] else "FAIL",
        }
    )

metric_summary = pd.DataFrame(metric_rows)
display(metric_summary)
resource_samples.append(
    {
        "stage": "metrics computed",
        "elapsed_s": time.perf_counter() - notebook_started_s,
        "cpu_percent": psutil.cpu_percent(interval=None),
        "rss_mb": process.memory_info().rss / 2**20,
        "gpu_mb": torch.cuda.memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0,
    }
)
print("Recomputed gate checks match every saved gate check.")

# %% [markdown]
# ## 7. Flight Control
#
# The recorded quantities come from each completed PhysX control step: range,
# 3D speed, approach-corridor angle, and the angle between the camera boresight
# and the direction to the visual target.

# %%
# Plot range, speed, corridor, and camera-pointing behavior for one episode per scene.
figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
scene_colors = {"simple": "#76B900", "group1": "#2F6FED"}
for scene, run in runs.items():
    frame = run["telemetry"].query("episode_id == @SAMPLE_EPISODE_ID").reset_index(drop=True)
    time_s = frame["dt_s"].cumsum()
    config = configs[scene]
    axes[0, 0].plot(time_s, (frame["range_m"] - config.standoff_m).abs(), label=run["label"], color=scene_colors[scene])
    axes[0, 1].plot(time_s, frame["speed_mps"], label=run["label"], color=scene_colors[scene])
    axes[1, 0].plot(time_s, frame["corridor_angle_deg"], label=run["label"], color=scene_colors[scene])
    axes[1, 1].plot(time_s, frame["camera_pointing_error_deg"], label=run["label"], color=scene_colors[scene])

axes[0, 0].set(title="Standoff Tracking", ylabel="Absolute Error (m)")
axes[0, 1].set(title="Three-Dimensional Speed", ylabel="Speed (m/s)")
axes[0, 1].axhline(DEFAULT_MISSION_CONFIG.velocity_limit_mps, color="#F59E0B", linestyle="--", label="Limit")
axes[1, 0].set(title="Approach-Corridor Angle", ylabel="Angle (deg)", xlabel="Time (s)")
axes[1, 0].axhline(DEFAULT_MISSION_CONFIG.corridor_half_angle_deg, color="#F59E0B", linestyle="--", label="Approach Limit")
axes[1, 1].set(title="Camera Boresight Error", ylabel="Error (deg)", xlabel="Time (s)")
axes[1, 1].axhline(DEFAULT_MISSION_CONFIG.camera_alignment_tolerance_deg, color="#F59E0B", linestyle="--", label="Aligned")
for axis in axes.flat:
    axis.grid(alpha=0.25)
    axis.legend()
figure.tight_layout()
control_figure = output_root / "flight_control.png"
figure.savefig(control_figure, dpi=PLOT_DPI, bbox_inches="tight")
figure_paths.append(control_figure)
plt.show()
print(f"Saved control evidence to {control_figure}")

# %% [markdown]
# ## 8. 3D Trajectory
#
# The trajectory below uses recorded PhysX positions. Purple markers are steps
# where the environment declared that an NBV navigation goal was reached.

# %%
# Plot the recorded three-dimensional flight path for one episode per scene.
figure = plt.figure(figsize=(13, 6))
for panel, (scene, run) in enumerate(runs.items(), start=1):
    axis = figure.add_subplot(1, len(runs), panel, projection="3d")
    frame = run["telemetry"].query("episode_id == @SAMPLE_EPISODE_ID").reset_index(drop=True)
    xyz = frame[[f"position_{coordinate}_m" for coordinate in "xyz"]].to_numpy(dtype=float)
    nbv_events = frame["nbv_goal_reached_event"].astype(bool).to_numpy()
    axis.plot(*xyz.T, color=scene_colors[scene], linewidth=1.6, label="PhysX Trajectory")
    if nbv_events.any():
        axis.scatter(*xyz[nbv_events].T, color="#7C3AED", s=35, label="NBV Reached")
    axis.scatter(0, 0, 0, color="black", marker="*", s=90, label="Mission Origin")
    axis.set(title=f"{run['label']} Episode {SAMPLE_EPISODE_ID}", xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    axis.set_box_aspect((1, 1, 1))
    axis.legend(loc="upper left")
figure.tight_layout()
trajectory_figure = output_root / "trajectory_3d.png"
figure.savefig(trajectory_figure, dpi=PLOT_DPI, bbox_inches="tight")
figure_paths.append(trajectory_figure)
plt.show()
print(f"Saved recorded 3D trajectory to {trajectory_figure}")

# %% [markdown]
# ## 9. Abort Response
#
# Each full saved run contains one injected-abort episode. A successful response
# increases target range until abort clearance without a safety violation.

# %%
# Plot target range during each injected-abort episode.
figure, axis = plt.subplots(figsize=(10, 4.5))
for scene, run in runs.items():
    abort_episode = next(item for item in recomputed[scene]["episodes"] if item["abort_injected"])
    abort_episode_id = int(abort_episode["episode_id"])
    frame = run["telemetry"].query("episode_id == @abort_episode_id").reset_index(drop=True)
    axis.plot(frame["dt_s"].cumsum(), frame["range_m"], color=scene_colors[scene], label=run["label"])
axis.axhline(DEFAULT_MISSION_CONFIG.abort_clearance_m, color="#F59E0B", linestyle="--", label="Abort Clearance")
axis.set(title="Injected Abort Response", xlabel="Time (s)", ylabel="Target Range (m)")
axis.grid(alpha=0.25)
axis.legend()
abort_figure = output_root / "abort_response.png"
figure.savefig(abort_figure, dpi=PLOT_DPI, bbox_inches="tight")
figure_paths.append(abort_figure)
plt.show()
print(f"Saved abort evidence to {abort_figure}")

# %% [markdown]
# ## 10. Scene Evidence
#
# These path-traced quick looks establish scene identity and overview-camera
# framing. Numeric conclusions come from CSV/JSON telemetry, not from pixels.

# %%
# Display the saved render for every selected scene.
displayed_scenes = []
for scene, run in runs.items():
    image_path = evidence_root / f"{scene}_render.png"
    if image_path.exists():
        print(f"{run['label']} render: {image_path}")
        display(Image(filename=str(image_path), width=760))
        displayed_scenes.append(run["label"])
    else:
        print(f"Optional render not found: {image_path}")
print(f"Displayed scene evidence: {', '.join(displayed_scenes) if displayed_scenes else 'none'}")

# %% [markdown]
# ## 11. Runtime Summary
#
# The final cell reports execution resources, generated figures, and the exact
# claim boundary. This is a saved-evidence analysis; it does not launch Isaac,
# train a model, or create a checkpoint.

# %%
# Summarize wall-clock and compute usage, then list generated artifacts and supported claims.
resource_samples.append(
    {
        "stage": "complete",
        "elapsed_s": time.perf_counter() - notebook_started_s,
        "cpu_percent": psutil.cpu_percent(interval=None),
        "rss_mb": process.memory_info().rss / 2**20,
        "gpu_mb": torch.cuda.memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0,
    }
)
resource_frame = pd.DataFrame(resource_samples)
display(resource_frame)

figure, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].plot(resource_frame["stage"], resource_frame["cpu_percent"], marker="o", label="CPU (%)")
axes[0].set(title="CPU During Notebook", ylabel="Percent")
axes[1].plot(resource_frame["stage"], resource_frame["rss_mb"], marker="o", label="Process RSS (MB)")
axes[1].plot(resource_frame["stage"], resource_frame["gpu_mb"], marker="o", label="Torch GPU (MB)")
axes[1].set(title="Memory During Notebook", ylabel="MB")
for axis in axes:
    axis.tick_params(axis="x", rotation=20)
    axis.grid(alpha=0.25)
    axis.legend()
figure.tight_layout()
resource_figure = output_root / "runtime_resources.png"
figure.savefig(resource_figure, dpi=PLOT_DPI, bbox_inches="tight")
figure_paths.append(resource_figure)
plt.show()

disk_end = psutil.disk_io_counters()
network_end = psutil.net_io_counters()
runtime_summary = pd.DataFrame(
    [
        {
            "run_mode": RUN_MODE,
            "seed": RANDOM_SEED,
            "wall_clock_s": time.perf_counter() - notebook_started_s,
            "disk_read_mb": (disk_end.read_bytes - disk_start.read_bytes) / 2**20,
            "disk_write_mb": (disk_end.write_bytes - disk_start.write_bytes) / 2**20,
            "network_sent_mb": (network_end.bytes_sent - network_start.bytes_sent) / 2**20,
            "network_received_mb": (network_end.bytes_recv - network_start.bytes_recv) / 2**20,
            "generated_figures": len(figure_paths),
            "checkpoint": "not applicable",
        }
    ]
)
display(runtime_summary)
print("Supported: saved Simple/Group 1 smoke evidence, 18-D observation, 6-DoF action, NBV, metrics, and gate recomputation.")
print("Not yet supported: formal 100-episode gate, BC/PPO, R2P comparison, or camera/occlusion mesh coverage.")
print("Artifacts:")
for path in figure_paths:
    print(f"  {path}")
