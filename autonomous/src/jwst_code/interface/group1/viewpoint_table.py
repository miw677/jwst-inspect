"""Build, read and verify a scene's viewpoint table: the real eight-family planner's candidate views as data.

GPU BC batches fly exported viewpoint goals, because the live SegmentNBVPlanner serves one vehicle. This module is
the single owner of that table. It is built once from the pinned Group 1 geometry with the real planner (its
verified witness views plus the first shell augmentation of every family) and written as columnar JSON next to
this file. Batch consumers then read and verify it cheaply. Building needs pxr and the pinned runtime assets (a
workstation CPU job, no Kit or GPU); reading and verifying need neither. Rows are table-local: a row index never
equals a live planner's candidate index in inspection_tasks.json.

    python -m interface.group1.viewpoint_table --scene-mode jwst [--output PATH] [--check]
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import uuid

import numpy as np

SCHEMA = "jwst-viewpoint-table-v1"
TABLE_MODES = ("jwst", "jwst_eval", "solar")   # scene modes with the eight labelled families; Roman has none
TABLE_DIRECTORY = Path(__file__).resolve().parent
FRAME = "mission-origin target-local metres (SurveyGeometry.points and the vehicle position_m)"
# Camera entries (unit-free / metres) and triangle summaries (metres) of the loaded scene must match the table
# within this; USD builds round transforms differently. TRIANGLE_SUMMARY lists the compared summary fields.
GEOMETRY_TOLERANCE = 1e-9
TRIANGLE_SUMMARY = ("min", "max", "mean", "rms")
POLE_CAP_SINE = .1      # attitude_guidance blends toward the actual camera up below this optical-up/sightline sine
# Columns, all K rows long: (K, 3) vectors, (K, 3, 3) body rotations at the view, integers, strings and flags.
VECTOR_COLUMNS = ("position_m", "direction", "aim_point_m", "optical_up")
SOURCE_FILES = ("autonomous/environment/segment_nbv_planner.py", "autonomous/environment/surface_survey.py",
                "autonomous/environment/surface_exposure.py", "interface/group1/group1_survey.py",
                "interface/group1/viewpoint_table.py")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def table_path(scene_mode):
    """The repository table for one scene mode; only JWST and Solar have the labelled component families."""
    if scene_mode not in TABLE_MODES:
        raise ValueError(f"Viewpoint goals need the JWST, JWST evaluation or Solar scene; {scene_mode} has no viewpoint table")
    return TABLE_DIRECTORY / f"viewpoint_table_{scene_mode}.json"


# ========================================================================================================
# BUILD (real planner, no USD) AND EXPORT (pxr + pinned assets)
# ========================================================================================================
def build_viewpoint_table(geometry, mission, *, scene_mode):
    """Tabulate the real planner's base witness views and first shell augmentation of all eight families.

    Pure geometry: the planner starts in Total (no task, no flight) and one fresh all-family task triggers each
    family's augmentation exactly as a live task would. Nothing is observed; predictions only fill the columns.
    """
    from autonomous.environment.segment_nbv_planner import (
        GOAL_DWELL_S, GOAL_REACHED_DISTANCE_M, GOAL_TIMEOUT_S, MAX_INITIAL_SHELL_VIEWS, MAX_SHELL_CHOICES_PER_SAMPLE,
        NEARBY_SHELL_ANGLE_DEG, SEGMENT_REGIONS, SHELL_SEARCH_DIRECTIONS, SegmentNBVPlanner, SegmentTask,
    )
    from autonomous.environment.surface_survey import MEASUREMENT_PERIOD_S, aim_camera_rotation

    provenance = geometry.provenance
    if not provenance.get("inspection_scope_status", {}).get("applied") or "inspection_witnesses" not in provenance:
        raise ValueError("The component surface scope is not applied; build the table only from the pinned asset")
    planner = SegmentNBVPlanner(geometry, replace(mission, inspection_mode="total_nbv"), 1)
    witnesses = len(planner.viewpoints)
    planner.replace_task(0, SegmentTask())
    positions, aims = np.asarray(planner.viewpoints, dtype=float), np.asarray(planner.aim_points, dtype=float)
    regions = np.asarray(planner.candidate_regions, dtype=int)
    # Witness rotations are cached as verified; shell views use the planner's default-up aim (same as _view_rotation).
    rotations = np.array([planner.rotation_cache[k] if k in planner.rotation_cache
                          else aim_camera_rotation(geometry, positions[k], aims[k]) for k in range(len(positions))])
    optical_up = rotations @ geometry.camera_rotation[:, 1]
    forward = aims - positions
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    sine = np.linalg.norm(optical_up - (optical_up * forward).sum(axis=1, keepdims=True) * forward, axis=1)
    visible = [int(np.count_nonzero(planner.visibility_cache[k] & planner.masks[regions[k]]))
               for k in range(len(positions))]
    source = ["witness" if k < witnesses else "shell" for k in range(len(positions))]
    table = {
        "schema": SCHEMA, "scene_mode": scene_mode, "frame": FRAME, "standoff_m": float(mission.standoff_m),
        "regions": list(SEGMENT_REGIONS),
        "camera": {"camera_rotation": np.asarray(geometry.camera_rotation, dtype=float).tolist(),
                   "camera_offset_m": np.asarray(geometry.camera_offset_m, dtype=float).tolist()},
        "candidates": {
            "region_index": regions.tolist(), "source": source,
            "target_sample_index": np.asarray(planner.candidate_samples, dtype=int).tolist(),
            "position_m": positions.tolist(),
            "direction": (positions / np.linalg.norm(positions, axis=1, keepdims=True)).tolist(),
            "aim_point_m": aims.tolist(), "body_rotation": rotations.tolist(), "optical_up": optical_up.tolist(),
            "predicted_visible_count": visible, "pole_cap_at_view": (sine < POLE_CAP_SINE).tolist(),
        },
        "region_summary": {name: {**planner.candidate_visibility[name],
                                  "witness_count": int(np.count_nonzero(regions[:witnesses] == index)),
                                  "shell_count": int(np.count_nonzero(regions[witnesses:] == index))}
                           for index, name in enumerate(SEGMENT_REGIONS)},
        "planner_constants": {
            "goal_reached_distance_m": GOAL_REACHED_DISTANCE_M, "goal_timeout_s": GOAL_TIMEOUT_S,
            "goal_dwell_s": GOAL_DWELL_S, "measurement_period_s": MEASUREMENT_PERIOD_S,
            "nearby_shell_angle_deg": NEARBY_SHELL_ANGLE_DEG, "nearby_angles_deg": [10, 25],
            "nearby_azimuth_count": 6, "shell_search_directions": SHELL_SEARCH_DIRECTIONS,
            "max_initial_shell_views": MAX_INITIAL_SHELL_VIEWS,
            "max_shell_choices_per_sample": MAX_SHELL_CHOICES_PER_SAMPLE, "pole_cap_sine": POLE_CAP_SINE,
        },
        "fingerprints": _geometry_fingerprints(geometry),
    }
    table["table_sha256"] = table_sha256(table)
    return table


def export_viewpoint_table(scene_mode):
    """Compose the pinned scene in memory (pxr only, the flights' load_scene path) and build its table."""
    from pxr import Usd, UsdGeom
    from autonomous.environment.definitions import FreeFlyerConfig
    from interface.group1.asset_baseline import baseline_metadata, published_scene_assets
    from interface.group1.group1_adapter import GROUP1_SCENE_FILES
    from interface.isaac.isaac_scene_loader import DEFAULT_SIMPLE_SCENE_USD, load_scene
    from interface.runtime_assets import published_assets_metadata, runtime_assets_metadata

    table_path(scene_mode)      # refuses scene modes without the eight labelled families
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    loaded = load_scene(stage, scene_source="group1", simple_scene_usd_path=DEFAULT_SIMPLE_SCENE_USD,
                        group1_scene_usd_path="", target_usd_path=None, mission=FreeFlyerConfig(),
                        group1_scene_mode=scene_mode, enable_region_inspection=True)
    table = build_viewpoint_table(loaded.regional_geometry_factory(), loaded.mission, scene_mode=scene_mode)
    profile = Path(GROUP1_SCENE_FILES[scene_mode]).with_name("inspector_profile.json")
    files = [Path(GROUP1_SCENE_FILES[scene_mode]), profile.with_name("inspector.usda"), profile]
    published = published_scene_assets(GROUP1_SCENE_FILES[scene_mode])
    table["provenance"] = {
        "runtime_assets": runtime_assets_metadata(), "group1_baseline": baseline_metadata(),
        **({"published_assets": published_assets_metadata(published)} if published else {}),
        "scene_usd": {path.name: _file_sha256(path) for path in files},
        "source_sha256": {name: _file_sha256(PROJECT_ROOT / name) for name in SOURCE_FILES},
        "generator": {"module": __name__, "pxr": ".".join(map(str, Usd.GetVersion())),
                      "python": platform.python_version(), "created_at": datetime.now(timezone.utc).isoformat()},
    }
    # The Total geometry every batch verifies against must share the eight-family read's camera and triangles.
    verify_viewpoint_table(read_viewpoint_table(table=table), survey_geometry=loaded.survey_geometry,
                           standoff_m=loaded.mission.standoff_m)
    return table


# ========================================================================================================
# WRITE, READ AND VERIFY
# ========================================================================================================
def table_sha256(table):
    """Identity of the table's flight content (camera, shell radius, families and candidate columns)."""
    content = {key: table[key] for key in ("schema", "regions", "standoff_m", "camera", "candidates")}
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
                          .encode()).hexdigest()


def write_viewpoint_table(table, path):
    """Publish one field (and one candidate column) per line: compact JSON that still diffs by field."""
    def compact(value):
        return json.dumps(value, separators=(",", ":"), allow_nan=False)

    fields = []
    for key, value in table.items():
        if key == "candidates":
            columns = ",\n".join(f"  {json.dumps(name)}: {compact(column)}" for name, column in value.items())
            fields.append(f'"candidates": {{\n{columns}\n }}')
        else:
            fields.append(f"{json.dumps(key)}: {compact(value)}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text("{\n " + ",\n ".join(fields) + "\n}\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_viewpoint_table(scene_mode=None, *, path=None, table=None):
    """Load a table (the scene mode's repository file by default) and check its schema, columns and identity.

    Returns a copy whose camera and candidate columns are NumPy arrays (float64 vectors, int indices, bool flags).
    """
    if table is None:
        path = Path(path) if path is not None else table_path(scene_mode)
        if not path.is_file():
            raise ValueError(f"No viewpoint table at {path}; generate it with "
                             "python -m interface.group1.viewpoint_table")
        table = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(table, dict) or table.get("schema") != SCHEMA:
        raise ValueError("Unsupported viewpoint table schema")
    if scene_mode is not None and table.get("scene_mode") != scene_mode:
        raise ValueError(f"Viewpoint table belongs to scene mode {table.get('scene_mode')}, not {scene_mode}")
    if table_sha256(table) != table.get("table_sha256"):
        raise ValueError("Viewpoint table content does not match its table_sha256; regenerate it")
    columns = table["candidates"]
    count = len(columns["region_index"])
    candidates = {name: np.asarray(column, dtype=float) for name, column in columns.items() if name in VECTOR_COLUMNS}
    candidates.update(body_rotation=np.asarray(columns["body_rotation"], dtype=float),
                      region_index=np.asarray(columns["region_index"], dtype=int),
                      target_sample_index=np.asarray(columns["target_sample_index"], dtype=int),
                      predicted_visible_count=np.asarray(columns["predicted_visible_count"], dtype=int),
                      pole_cap_at_view=np.asarray(columns["pole_cap_at_view"], dtype=bool),
                      source=np.asarray(columns["source"], dtype=str))
    if (count < 1 or any(candidates[name].shape != (count, 3) for name in VECTOR_COLUMNS)
            or candidates["body_rotation"].shape != (count, 3, 3)
            or any(len(column) != count for column in candidates.values())
            or not all(np.isfinite(candidates[name]).all() for name in (*VECTOR_COLUMNS, "body_rotation"))):
        raise ValueError("Viewpoint table candidate columns are malformed")
    camera = {name: np.asarray(value, dtype=float) for name, value in table["camera"].items()}
    return {**table, "camera": camera, "candidates": candidates}


def viewpoint_table_identity(scene_mode):
    """{"scene_mode", "sha256"} of the scene's verified repository table, or None when it has no table."""
    if scene_mode not in TABLE_MODES or not table_path(scene_mode).is_file():
        return None
    return {"scene_mode": scene_mode, "sha256": read_viewpoint_table(scene_mode)["table_sha256"]}


def verify_viewpoint_table(table, *, survey_geometry, standoff_m):
    """Refuse a read table that does not describe the loaded scene: camera, shell radius, triangles, assets.

    The batch's Total survey geometry carries the same camera mount and target triangles as the eight-family read
    the table was built from, so no labelled read is needed here. Kit's USD and the export's usd-core may round
    transforms differently, so the camera and the triangle summary compare within GEOMETRY_TOLERANCE; a changed
    asset is caught by the pinned runtime snapshot below.
    """
    problems = []
    camera = table["camera"]
    camera_error = max(np.abs(np.asarray(camera["camera_rotation"]) - survey_geometry.camera_rotation).max(),
                       np.abs(np.asarray(camera["camera_offset_m"]) - survey_geometry.camera_offset_m).max())
    if not camera_error <= GEOMETRY_TOLERANCE:
        problems.append(f"camera mount differs by {camera_error:.3g}")
    if not math.isclose(table["standoff_m"], standoff_m, rel_tol=0., abs_tol=1e-9):
        problems.append(f"standoff {table['standoff_m']} m vs {standoff_m} m")
    recorded, loaded = table["fingerprints"]["target_triangles_summary"], triangles_summary(survey_geometry)
    if recorded["vertex_count"] != loaded["vertex_count"]:
        problems.append(f"target triangles: {loaded['vertex_count']} vertices vs {recorded['vertex_count']}")
    else:
        summary_error = max(np.abs(np.asarray(recorded[key]) - loaded[key]).max() for key in TRIANGLE_SUMMARY)
        if not summary_error <= GEOMETRY_TOLERANCE:
            problems.append(f"target triangles differ by {summary_error:.3g} m")
    recorded = table.get("provenance", {}).get("runtime_assets", {}).get("manifest_sha256")
    if recorded is not None:
        from interface.runtime_assets import runtime_assets_metadata

        if recorded != runtime_assets_metadata()["manifest_sha256"]:
            problems.append("runtime asset snapshot")
    published = table.get("provenance", {}).get("published_assets")
    if published is not None:
        from interface.runtime_assets import published_assets_metadata

        if published.get("entries") != published_assets_metadata(tuple(published.get("entries", ())))["entries"]:
            problems.append("published asset pins")
    if problems:
        raise ValueError("Viewpoint table does not match the loaded scene (" + ", ".join(problems)
                         + "); regenerate it with python -m interface.group1.viewpoint_table")


def triangles_sha256(geometry):
    """The target-triangle digest the component surface scope contract also compares (recorded as provenance)."""
    return hashlib.sha256(np.ascontiguousarray(geometry.visibility.triangles).tobytes()).hexdigest()


def triangles_summary(geometry):
    """Vertex count and per-axis min, max, mean and RMS (metres) of the target triangles, as verification compares."""
    vertices = np.asarray(geometry.visibility.triangles, dtype=np.float64).reshape(-1, 3)
    return {"vertex_count": len(vertices), "min": vertices.min(axis=0).tolist(), "max": vertices.max(axis=0).tolist(),
            "mean": vertices.mean(axis=0).tolist(), "rms": np.sqrt((vertices ** 2).mean(axis=0)).tolist()}


def _geometry_fingerprints(geometry):
    """Geometry and sampling identities the table was built from (provenance entries absent on custom assets)."""
    provenance = geometry.provenance
    scope = provenance.get("inspection_scope") or {}
    spans = provenance.get("triangle_spans")
    return {
        "target_triangles_sha256": triangles_sha256(geometry),
        "target_triangles_summary": triangles_summary(geometry),
        "target_mesh_spans_sha256": None if spans is None else hashlib.sha256(
            json.dumps(spans, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "component_surface_scope_sha256": scope.get("contract_sha256"),
        "inspection_scope": {"version": scope.get("version"), "inputs": scope.get("inputs"),
                             "witness_sha256": scope.get("witness_sha256")},
        "sample_set_sha256": provenance.get("sample_set_sha256"),
        "taxonomy_version": provenance.get("taxonomy_version"),
    }


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ========================================================================================================
# COMMAND LINE
# ========================================================================================================
def main(argv=None):
    """Export a table (or, with --check, rebuild and compare it with the saved one without writing)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene-mode", choices=TABLE_MODES, default="jwst")
    parser.add_argument("--output", default="", help="destination (default: the repository table for the mode)")
    parser.add_argument("--check", action="store_true",
                        help="rebuild and compare with the saved table; exit 1 when it differs or is missing")
    args = parser.parse_args(argv)
    destination = Path(args.output) if args.output else table_path(args.scene_mode)
    table = export_viewpoint_table(args.scene_mode)
    if args.check:
        saved = read_viewpoint_table(args.scene_mode, path=destination) if destination.is_file() else None
        same = saved is not None and saved["table_sha256"] == table["table_sha256"]
        print(f"{destination}: {'matches' if same else 'differs from'} the rebuilt table {table['table_sha256']}")
        return 0 if same else 1
    write_viewpoint_table(table, destination)
    rows = len(table["candidates"]["region_index"])
    print(f"Wrote {rows} viewpoints for {args.scene_mode} to {destination} (table_sha256 {table['table_sha256']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
