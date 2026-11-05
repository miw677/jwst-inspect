"""Observatory command fronts: every consolidated recipe and validator answers --help, and the dispatchers list what they carry.

These run in the package kernel because they touch only argument parsing; the scientific suite behind them runs
under the pinned validation interpreters through tools/observatory/run_component_suite.py.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CLI = SRC / "observatory" / "cli"
NATIVE = SRC / "observatory" / "native"
TOOLS = ROOT / "tools" / "observatory"
# every maintained tool: the desktop launcher and its display map, the connector and its clients, scene building, asset extraction, maneuver reconstruction, the CPU lane, the component suite, the planet appearance gate, the film recorder, measurer and reviewer, the Group 3 receiving load and the render probes
ENTRY_POINTS = (
    "amend_payload.py",
    "mission_scene_aim_candidate.py",
    "inspector_survey_poses.py",
    "encounter_power_trace.py",
    "spot_calibration_record.py",
    "fetch_inspector_refs.py",
    "inspector_v3_impact.py",
    "braking_feasibility.py",
    "reseal_publication.py",
    "launch.py",
    "control.py",
    "mcp_server.py",
    "validate_mcp_live.py",
    "track_acceptance.py",
    "run_native.py",
    "build_scene.py",
    "extract_spacecraft.py",
    "pin_targets.py",
    "capture_native_window.py",
    "capture_disclosure.py",
    "consume_world.py",
    "reconstruct_maneuvers.py",
    "cpu_lane.py",
    "run_component_suite.py",
    "replay_sequence.py",
    "planet_gate.py",
    "record_film.py",
    "measure_film.py",
    "review_film.py",
    "publish_package.py",
    "capture_inspector.py",
    "measure_reference.py",
    "judge_inspector_appearance.py",
    "publish_inspector.py",
    "group3_receiving_load.py",
    "probe_photometric_units.py",
    "probe_lamp_authoring.py",
    "probe_live_lamps.py",
    "profile_encounter_interval.py",
    "record_survey.py",
    "build_survey_archive.py",
    "motion_benchmark.py",
    "probe_atmosphere.py",
    "compare_encounter_kernels.py",
    "count_frame_flips.py",
    "director_proof.py",
    "replay_encounter.py",
    "verify_label_geometry.py",
    "native_motion_acceptance.py",
    "validate_motion_capture.py",
    "validate_motion_preparation.py",
    "materialize_inputs.py",
)


def _uses_argparse(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return any(isinstance(node, ast.Attribute) and node.attr == "ArgumentParser" for node in ast.walk(tree))


def _run(args: list[str], env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    import os

    env = {**os.environ, "PYTHONPATH": str(SRC), **(env_extra or {})}
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env, cwd=ROOT, check=False)


def test_data_dispatcher_lists_every_recipe_module():
    """The dispatcher lists exactly the fetch and prepare modules that exist on disk."""
    for group in ("fetch", "prepare"):
        proc = _run(["-m", "observatory.data", group])
        assert proc.returncode == 0, proc.stderr
        listed = {line.split()[1] for line in proc.stdout.splitlines() if line.startswith(group)}
        on_disk = {p.stem[len(group) + 1 :] for p in (CLI / "data").glob(f"{group}_*.py")}
        assert listed == on_disk, (group, listed ^ on_disk)


def test_validate_dispatcher_lists_validators_and_native_scripts():
    """The validate front lists every CPU validator and every in-Kit diagnostic it can resolve."""
    proc = _run(["-m", "observatory.validate"])
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    validators = {line for line in lines if not line.startswith("native ")}
    natives = {line.split()[1] for line in lines if line.startswith("native ")}
    assert validators == {p.stem for p in (CLI / "validate").glob("*.py") if p.stem != "__init__"}
    assert natives == {p.stem for p in NATIVE.glob("*.py") if p.stem != "__init__"}
    resolved = _run(["-m", "observatory.validate", "native", "native_checks"])
    assert resolved.returncode == 0 and resolved.stdout.strip() == str(NATIVE / "native_checks.py")


# the recipe that writes each prepared-product pointer the scene, the launch and the runtime read
POINTER_PRODUCERS = {
    "atmosphere": "data/prepare_earth_atmosphere.py",
    "earth_layers": "data/fetch_earth_layers.py",
    "earth_layers/epic_reference": "data/fetch_earth_layers.py",
    "lwir_thermal": "data/prepare_lwir_thermal.py",
    "mission_design": "data/prepare_design_trajectories.py",
    "ocean/color": "data/prepare_ocean_color.py",
    "ocean/wind": "data/prepare_ocean_wind.py",
    "sky/motion": "data/prepare_sky_motion.py",
    "sky/radiometry": "data/prepare_sky_radiometry.py",
    "sky/spectral_colors": "data/prepare_spectral_colors.py",
    "solar/photometry": "data/prepare_solar_photometry.py",
    "solar/surface": "data/prepare_solar_surface.py",
    "terrain": "data/prepare_terrain.py",
    "terrain/water": "data/prepare_water_mask.py",
}


def test_every_pointer_the_source_reads_has_a_producing_recipe():
    """A fresh attempt can only build what some recipe writes; the solar photometry producer was once retired while the scene still read it."""
    import re

    pattern = re.compile(r"outputs/([a-z_/]+)/latest\.json")
    read = {match for path in [*SRC.rglob("*.py"), *TOOLS.rglob("*.py")] for match in pattern.findall(path.read_text(encoding="utf-8"))}
    assert read <= set(POINTER_PRODUCERS), f"pointers read with no named producing recipe: {sorted(read - set(POINTER_PRODUCERS))}"
    for pointer, producer in POINTER_PRODUCERS.items():
        text = (CLI / producer).read_text(encoding="utf-8")
        assert f"outputs/{pointer}" in text and re.search(r"atomic_json\(.*latest\.json", text), f"{producer} does not write outputs/{pointer}/latest.json"


def test_unknown_subject_is_refused_with_the_available_list():
    """A typo names the available subjects instead of tracing back."""
    proc = _run(["-m", "observatory.data", "fetch", "nothing_here"])
    assert proc.returncode != 0
    assert "unknown fetch subject" in proc.stderr and "gravity" in proc.stderr


@pytest.mark.parametrize("script", sorted(p for p in CLI.rglob("*.py") if p.stem != "__init__"), ids=lambda p: p.stem)
def test_every_consolidated_script_parses_and_declares_its_arguments(script: Path):
    """Each relocated recipe compiles and, when it takes arguments, builds an argparse surface; runtime deps are not required here."""
    compile(script.read_text(encoding="utf-8"), str(script), "exec")
    if _uses_argparse(script):
        assert "add_argument" in script.read_text(encoding="utf-8"), script


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_maintained_entry_points_compile(name: str):
    """The desktop and connector entry points are syntactically whole in the package kernel."""
    path = TOOLS / name
    assert path.is_file(), path
    compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_every_tool_is_a_listed_entry_point():
    """A tool that is not in ENTRY_POINTS is either noise to retire or an entry point to document; the list and the directory agree."""
    on_disk = sorted(p.name for p in TOOLS.glob("*.py"))
    assert on_disk == sorted(ENTRY_POINTS), set(on_disk) ^ set(ENTRY_POINTS)


def test_layout_module_resolves_the_package_root_and_owned_subtrees():
    """observatory.layout names the same subtrees the launcher snapshots and every one of them exists."""
    proc = _run(["-c", "import json;from observatory import layout;print(json.dumps({k:str(v) for k,v in layout.subtree_roots().items()}))"])
    assert proc.returncode == 0, proc.stderr
    import json

    roots = json.loads(proc.stdout)
    assert set(roots) == set(layout_keys()), roots
    for path in roots.values():
        assert Path(path).is_dir(), path
    assert Path(roots["source"]) == SRC / "observatory"


def layout_keys():
    return ("source", "extension", "config", "materials", "tools", "library")
