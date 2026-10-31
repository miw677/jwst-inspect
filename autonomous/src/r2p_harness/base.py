"""We hold the facts the harness checks or discovers about the jwst_code base and answer questions about a base, its probe profile and its run outputs without importing it."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import datetime
import hashlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from r2p_harness.knobs import knob_float, knob_int, knob_str

BASE_CONTRACT_VERSION = "r2p-base-contract-v1"
# evidence labels: O is the GitLab base e62cbf7 that v1 flew, N the GitTemu in-tree base v1.1 was proven on, G the in-tree base of GitLab main, 1093fe5 for the facts v1.2 added and 409842c for the run-config dimensions v1.3 added
# r2p_harness -> src: the directory that holds both the harness package and the in-tree base
HARNESS_SRC = Path(__file__).resolve().parents[1]
IN_TREE_BASE_NAME = "jwst_code"
SOURCE_KNOB = "knob"
SOURCE_IN_TREE = "in_tree"
PROBE_MODULE = "r2p_harness.base_probe"
PROBE_MODES = ("profile", "validate", "storage")
PYTHON_FLAGS = ("-u", "-B")
# O launchers/run_autonomous.py:141 / N launchers/run_autonomous.py:208: the launcher entry point run with python -m from the base root
LAUNCHER_MODULE = "launchers.run_autonomous"
# O interface/group2/group2_capture.py:34-37 / N interface/group2/group2_capture.py:36-39: the capture module attributes that pin the Group 2 inputs, keyed by the input identity hashes against each
CAPTURE_PINS = {"factory_replicator": "FACTORY_SHA256", "factory_labels": "FACTORY_LABELS_SHA256", "schema_path": "GROUP2_SCHEMA_REFERENCE", "schema_sha256": "GROUP2_SCHEMA_SHA256"}
# O autonomous/evaluation/recorder.py:135-136 / N autonomous/evaluation/recorder.py:152-153: the recorder attributes holding the telemetry and episode column lists
RECORDER_TELEMETRY_ATTR = "TELEMETRY_CSV_COLUMNS"
RECORDER_EPISODE_ATTR = "EPISODE_CSV_COLUMNS"

# Role table: candidate modules in preference order, the value attributes the harness relies on (attrs), the ones the probe records for the reader only (info_attrs) and the named functions and lock attributes it calls; an optional role may be absent from a base.
ROLES = {
    # O launchers/run_autonomous.py:39,223 / N launchers/run_autonomous.py:41,286; device_resolver: O :167-180 hands the parsed args to AppLauncher, N :198-205,241 resolves the device after prepare_run_arguments
    "launcher": {"modules": ("launchers.run_autonomous",), "section": "launcher", "attrs": ("OBSERVATION_SOURCES",), "info_attrs": (), "parser_factory": "build_parser", "device_resolver": "_resolve_flight_device", "optional": False},
    # O interface/dashboard/dashboard_config.py:30,42,59,172 / N interface/run_config.py:35,48,77,245; defaults_call: O interface/dashboard/dashboard_config.py:68 / G interface/run_config.py:86; conditions_call and mission_class: G interface/run_config.py:15,253 and interface/isaac/isaac_physx_bridge.py:91-96, absent on O
    "run_config": {"modules": ("interface.run_config", "interface.dashboard.dashboard_config"), "section": "run_config", "attrs": ("RUN_INTEGER_RANGES", "CADENCES"), "info_attrs": ("VERSION",), "apply": "apply_to_args", "defaults_call": "defaults", "conditions_call": "relative_motion_settings", "mission_class": "FreeFlyerConfig", "optional": False},
    # O autonomous/evaluation/recorder.py:27-28,135-136 / N autonomous/evaluation/recorder.py:28-29,152-153
    "recorder": {"modules": ("autonomous.evaluation.recorder",), "section": "recorder", "attrs": (RECORDER_TELEMETRY_ATTR, RECORDER_EPISODE_ATTR), "info_attrs": ("TELEMETRY_SCHEMA_VERSION", "EPISODE_METRICS_SCHEMA_VERSION"), "optional": False},
    # O interface/group2/group2_storage.py:23-50,55,62-64,208 / N interface/group2/group2_storage.py:23-50,55,62-64,211; guard_kwargs maps the probe payload key to the constructor keyword it fills
    "storage": {"modules": ("interface.group2.group2_storage",), "section": "storage", "attrs": ("SAVE_INTERVALS", "RGB_FIELDS", "REQUIRED_CAPTURE_FIELDS"), "info_attrs": ("SCHEMA", "CAPTURE_CADENCES", "STATE_FIELDS"), "guard_class": "Group2Storage", "guard_close": "close", "guard_retention_kwarg": "retention_root", "guard_kwargs": {"save_mode": "save_mode", "keep_episodes": "keep_episodes"}, "optional": False},
    # O interface/group2/group2_capture.py:34-37 / N interface/group2/group2_capture.py:36-39 (N:38 is an expression, so pins are read as attributes)
    "capture": {"modules": ("interface.group2.group2_capture",), "section": "capture_pins", "attrs": tuple(CAPTURE_PINS.values()), "info_attrs": (), "optional": False},
    # O interface/group1/group1_inspector.py:20 / N interface/group1/group1_inspector.py:21-23 (N injects asset_usd and source_spec from the lock)
    "inspector": {"modules": ("interface.group1.group1_inspector",), "section": "inspector", "info_attrs": (), "profile_attr": "PROFILE", "profile_fields": ("profile", "asset_usd", "source_spec", "source_sha256"), "optional": False},
    # O interface/group1/group1_adapter.py:24-27 / N interface/group1/group1_adapter.py:24-30
    "scenes": {"modules": ("interface.group1.group1_adapter",), "section": "scene_files", "attrs": ("GROUP1_SCENE_FILES",), "info_attrs": (), "optional": False},
    # O absent / N interface/runtime_assets.py:21,38,41,61 (the inventory names live under the lock document's entries key); published_call and published_path_call, N interface/runtime_assets.py:28,101,107: the pins of published versions a wrapper composes in place as @locked:NAME@ (interface/published_assets.json), absent on bases before the jwst_eval mode
    "runtime_assets": {"modules": ("interface.runtime_assets",), "section": "runtime_assets", "info_attrs": (), "metadata_call": "runtime_assets_metadata", "path_call": "runtime_asset_path", "lock_attr": "LOCK_PATH", "inventory_key": "entries", "published_call": "published_assets_metadata", "published_path_call": "published_asset_path", "optional": True},
    # O absent / N interface/group1/asset_baseline.py:14,27
    "asset_baseline": {"modules": ("interface.group1.asset_baseline",), "section": "asset_baseline", "info_attrs": (), "metadata_call": "baseline_metadata", "lock_attr": "LOCK_PATH", "optional": True},
    # O absent / N interface/flight_session.py:18-19,45-56: the module that keeps a streamed launch open after its flight and the commands it accepts
    "session": {"modules": ("interface.flight_session",), "section": "session", "attrs": ("SESSION_COMMANDS",), "info_attrs": ("SESSION_OPEN",), "optional": True},
}
# role keys that name a module member the probe calls or reads; a loaded role missing one is reported under missing_attrs as required
ROLE_MEMBER_KEYS = ("parser_factory", "apply", "defaults_call", "guard_class", "profile_attr", "metadata_call", "path_call", "lock_attr")
# the profile section holding the run-config defaults: their top-level field names, the survey mode they default to and whether the module offers the condition translation
RUN_CONFIG_DEFAULTS_SECTION = "run_config_defaults"
# Isaac Lab adds --livestream, --viz, --device, --kit_args and --enable_cameras to the base parser: O launchers/run_autonomous.py:167 / N launchers/run_autonomous.py:236
APP_LAUNCHER_MODULE = "isaaclab.app"
APP_LAUNCHER_CLASS = "AppLauncher"
APP_LAUNCHER_ADDER = "add_app_launcher_args"
PACKAGE_VERSIONS = ("isaacsim", "isaaclab")
HEAVY_MODULES = ("torch", "isaaclab", "isaacsim", "omni", "pxr", "carb")

# the two flags whose parsed values dry validation reports: O launchers/run_autonomous.py:338 / N launchers/run_autonomous.py:422, and the Isaac Lab AppLauncher device option
FACTORY_ROOT_FLAG = "--group2-factory-root"
DEVICE_FLAG = "--device"
# Scenario flags in argv order, each with the settings key or harness value it carries: O launchers/run_autonomous.py:229-362 / N launchers/run_autonomous.py:296-446
LAUNCH_FLAGS = (
    ("scene_source", "--scene-source"),
    ("group1_scene_mode", "--group1-scene-mode"),
    ("controller", "--controller"),
    ("harness.observation_source", "--observation-source"),
    ("checkpoint", "--checkpoint"),
    ("episodes", "--episodes"),
    ("harness.seed", "--seed"),
    ("max_steps", "--max-steps"),
    ("abort_every", "--abort-every"),
    ("abort_trigger_step", "--abort-trigger-step"),
    ("display_speed", "--display-speed"),
    ("episodes", "--gate-min-episodes"),
    ("harness.run_id", "--run-id"),
    ("harness.out_dir", "--out-dir"),
    ("harness.factory_root", FACTORY_ROOT_FLAG),
    ("capture_every", "--group2-capture-every"),
    ("resolution_w resolution_h", "--group2-resolution"),
    ("pt_spp", "--group2-pt-spp"),
    ("save_mode", "--group2-save-mode"),
    ("keep_episodes", "--group2-keep-episodes"),
    ("harness.storage_root", "--group2-storage-root"),
    ("harness.retention_root", "--group2-retention-root"),
)
# flags the argv omits when their value is empty, so the base default applies
OMIT_WHEN_EMPTY = ("--checkpoint", FACTORY_ROOT_FLAG, DEVICE_FLAG)
# Launch-mode heads in argv order, value None for a bare switch; Isaac Lab AppLauncher flags, run-verified in v1 job 10451 and v1.1 jobs 11103 and 11109
LAUNCH_MODE_FLAGS = {
    "livestream": (("2", "--livestream"), ("kit", "--viz"), ("harness.device", DEVICE_FLAG), ("harness.kit_args", "--kit_args")),
    "viz_kit": (("kit", "--viz"), ("harness.device", DEVICE_FLAG)),
    "headless_cameras": ((None, "--enable_cameras"), ("harness.device", DEVICE_FLAG)),
}
# O launchers/run_autonomous.py:329 / N launchers/run_autonomous.py:413: --set FIELD=JSON_VALUE edits applied last by the run-config validator
SET_FLAG = "--set"
# passed as --set on every base after the scenario flags (both validators accept it, F/compat_evidence/dry_validate.out)
HARNESS_SET_PINS = ("continuous=true",)
# O absent / N launchers/run_autonomous.py:327: passed only when the parser offers the flag, since 30019d1 flipped the u2_handoff default once
OPTIONAL_PINS = ("--no-u2-handoff",)
# O absent / N interface/run_config.py:286-288: the run-config field each optional pin sets and the value it pins, so an R2P_CONFIG_SET edit applied after the flags cannot undo it
OPTIONAL_PIN_FIELDS = {"--no-u2-handoff": ("u2_handoff", False)}
# the run-config fields every pinned flag or --set pin of the harness owns; an R2P_CONFIG_SET edit may not touch them
PINNED_CONFIG_FIELDS = (*(pin.partition("=")[0] for pin in HARNESS_SET_PINS), *(field for field, _value in OPTIONAL_PIN_FIELDS.values()))
# G interface/run_config.py:447,578-579 / N interface/run_config.py (regions default), absent on O: the run-config field that selects the navigation, which the harness passes as --set when the base's run-config defaults carry it
SURVEY_MODE_FIELD = "survey_mode"
# G autonomous/environment/definitions.py:209: directional retains the original navigation, the one O flies without the field; the scenario settings carry survey_mode only when it differs from this value
SURVEY_MODE_INHERENT = "directional"
SURVEY_ROUTE_SET = "set"
SURVEY_ROUTE_INHERENT = "inherent"
# G launchers/run_autonomous.py:319-344 (Gwen, merged in 3f4d7c1), absent on O: the operational-condition flags in argv order as (settings key, flags, kind, neutral value); a bool switch names its on and off forms, a float whose neutral is None is omitted, and the scenario settings carry a key only when its value differs from the neutral one
CONDITION_FLAGS = (
    ("observation_delay_steps", ("--observation-delay-steps",), "int", 0),
    ("command_delay_steps", ("--command-delay-steps",), "int", 0),
    ("relative_motion", ("--relative-motion",), "choice", "none"),
    ("cw_mean_motion_radps", ("--cw-mean-motion-radps",), "float", None),
    ("cw_orbit_period_s", ("--cw-orbit-period-s",), "float", None),
    ("published_thrusters", ("--published-thrusters", "--no-published-thrusters"), "bool", False),
)
CONDITION_KEYS = tuple(key for key, _flags, _kind, _neutral in CONDITION_FLAGS)
CONDITION_NEUTRAL = {key: neutral for key, _flags, _kind, neutral in CONDITION_FLAGS}
# G interface/isaac/isaac_physx_bridge.py:91-96: the delay flags become mission fields of the same name and relative_motion_settings maps the motion flags, so the probe composes the base's mission dataclass from these and the base's own translation
CONDITION_MISSION_INPUTS = ("observation_delay_steps", "command_delay_steps")
# G autonomous/environment/definitions.py:216-223 and interface/isaac/isaac_physx_bridge.py:91-104 with interface/group1/group1_inspector.py:43-45: the mission key path each condition lands at in manifest.json and how a flight's value is judged, equal to the planned value or present exactly when the planned switch is on
CONDITION_MISSION_CHECKS = {
    "observation_delay_steps": (("mission", "observation_delay_steps"), "equal"),
    "command_delay_steps": (("mission", "command_delay_steps"), "equal"),
    "relative_motion": (("mission", "relative_motion_model"), "equal"),
    "published_thrusters": (("mission", "thruster_model"), "present"),
}
# G interface/run_config.py:552,553,557,560,565 and autonomous/environment/definitions.py:474-476,482-483, absent on O except capture.archive (O interface/dashboard/dashboard_config.py:306): the run-config fields that change the capture layout or the flight behaviour and stay off in the team gate, as (key, dotted config path, neutral value); the harness passes none of them, holds the resolved config to the neutral value or to an R2P_CONFIG_SET edit of that exact path, and a base whose run config lacks a path flies its inherent neutral behaviour
CONFIG_DIMENSIONS = (
    ("capture_option", "capture.option", "optionA"),
    ("capture_semantic_gt", "capture.semantic_gt", False),
    ("capture_archive", "capture.archive", True),
    ("inspection_mode", "inspection_mode", "total_nbv"),
    ("region_history_enabled", "region_history_enabled", False),
    ("close_up_trigger_step", "close_up.trigger_step", -1),
    ("solar_dynamics", "solar_dynamics", False),
    ("scripted_standoff_hold_band_m", "scripted.standoff_hold_band_m", 0.0),
    ("scripted_pointing_rate_feedforward", "scripted.pointing_rate_feedforward", 0.0),
    ("scripted_velocity_deadband_mps", "scripted.velocity_deadband_mps", 0.0),
    ("scripted_attitude_deadband_deg", "scripted.attitude_deadband_deg", 0.0),
    ("scripted_angular_rate_deadband_radps", "scripted.angular_rate_deadband_radps", 0.0),
    # G interface/run_config.py capture.pt_wait and capture.render_profile (interface/group2/render_profiles.py), absent on O and on bases before them: the path-traced wait (D6) and the render profile (G1-27); frames and legacy capture as every earlier base does
    ("capture_pt_wait", "capture.pt_wait", "frames"),
    ("capture_render_profile", "capture.render_profile", "legacy"),
    # G interface/run_config.py stop_on_coverage_target and autonomous/environment/definitions.py FreeFlyerConfig.stop_on_coverage_target, version 1.5, absent on O and on bases before it: true ends a flight at the step its mission succeeds instead of flying the whole step budget, which every earlier base does
    ("stop_on_coverage_target", "stop_on_coverage_target", False),
)
# the dimensions that change how a captured frame renders; at their neutral values a frame renders as on every earlier base, so identity.renderer_settings digests them only when a plan departs from neutral
RENDER_DIMENSION_KEYS = ("capture_pt_wait", "capture_render_profile")
# the dimension that lets an episode end before max_steps, and the termination name of that end, G autonomous/environment/definitions.py:106,119 TerminationCode.MISSION_SUCCESS; every other early end stays unaccepted (D-jwei-080, D-jwei-085)
STOP_DIMENSION_KEY = "stop_on_coverage_target"
STOP_END_REASON = "mission_success"
# G autonomous/evaluation/recorder.py:127-139: the episodes.csv columns the stop rule reads, by name; flown_steps reads them only when a plan pins the stop on
STOP_EPISODE_ROLES = {role: (role,) for role in ("episode_id", "termination_reason", "steps", "duration_s", "time_to_coverage_target_s")}
DIMENSION_KEYS = tuple(key for key, _path, _neutral in CONFIG_DIMENSIONS)
DIMENSION_PATHS = {key: path for key, path, _neutral in CONFIG_DIMENSIONS}
DIMENSION_NEUTRAL = {key: neutral for key, _path, neutral in CONFIG_DIMENSIONS}
# where a planned dimension value comes from: the neutral pin, or the member's R2P_CONFIG_SET edit of that exact path
DIMENSION_SOURCE_NEUTRAL = "neutral"
DIMENSION_SOURCE_CONFIG_SET = "config_set"
# the verdicts of a recorded condition field: matched, differs, not_recorded for an item the arm did not pass and the base did not write, missing for an item the arm passed that the manifest does not record; differs and missing fail an arm
CONDITION_NOT_RECORDED = "not_recorded"
CONDITION_MATCHED = "matched"
CONDITION_DIFFERS = "differs"
CONDITION_MISSING = "missing"
CONDITION_FAILING = (CONDITION_DIFFERS, CONDITION_MISSING)
# the rule of a dimension check on a field the base does not offer and the manifest lacks: the base flew the neutral value, its inherent behaviour
DIMENSION_RULE_INHERENT = "inherent_neutral"
# O interface/dashboard/dashboard_config.py:193-211,252-270 / N interface/run_config.py:286-287,366-384: the dotted run-config path the base records each flag-carried scenario setting at, the same on both bases (checked against the real bases by tests/test_pairs.py); keep_by_cadence takes the planned cadence
SETTING_CONFIG_PATHS = {
    "episodes": "episodes",
    "max_steps": "episode_length_steps",
    "display_speed": "display_speed",
    "scene_source": "scene",
    "group1_scene_mode": "group1_scene_mode",
    "controller": "controller",
    "checkpoint": "checkpoint",
    "capture_every": "capture.cadence_steps",
    "resolution_w resolution_h": "capture.resolution",
    "pt_spp": "capture.pt_spp",
    "keep_episodes": "capture.keep_by_cadence.{capture_every}",
}
# O launchers/run_autonomous.py:278 / N launchers/run_autonomous.py:358: the --scene-source choice that composes the group1 entry files; the other choice composes no group1 file
GROUP1_SCENE_SOURCE = "group1"
# O launchers/run_autonomous.py:39 / N launchers/run_autonomous.py:41: the only observation-source choice on both bases
OBSERVATION_SOURCE = "truth"
# O interface/dashboard/dashboard_config.py:59-63 / N interface/run_config.py:77-81: run-config integer ranges keyed by field, mapped from scenario settings
RANGE_SETTINGS = {"episodes": "episodes", "max_steps": "episode_length_steps", "display_speed": "display_speed"}
SEED_RANGE_FIELD = "seed"

# O launchers/run_autonomous.py:146-151,227-228 and interface/dashboard/dashboard_flights.py:448 / N launchers/run_autonomous.py:213-226 and interface/flight_control.py:52-57: control commands run without Isaac
COMMAND_FLAG = "--command"
CONTROL_DIR_FLAG = "--control-dir"
SESSION_CLOSE_COMMAND = "close_session"

# O interface/group2/group2_storage.py:78-80 accepts group2_capture only / N interface/group2/group2_storage.py:78-83 accepts auto_capture and group2_capture
STORAGE_DIR_CANDIDATES = ("group2_capture", "auto_capture")
STORAGE_PROBE_RUN_ID = "r2p_storage_probe"
STORAGE_PROBE_RETENTION = "run"

# O autonomous/evaluation/recorder.py:363,282-286 / N autonomous/evaluation/recorder.py:399,320-322: the two anchors every run writes in its metrics directory
STATUS_FILE = "status.json"
MANIFEST_FILE = "manifest.json"
# O autonomous/evaluation/recorder.py:463-473 / N autonomous/evaluation/recorder.py:537-547: the status.json keys the harness reads, by name: the run, the state it reached, the rows it saved, its error and its image root
STATUS_FIELDS = {"run_id": "run_id", "state": "state", "saved_rows": "saved_rows", "error": "error", "image_root": "image_root"}
STATUS_RUN_ID_KEY = STATUS_FIELDS["run_id"]
STATUS_STATE_KEY = STATUS_FIELDS["state"]
# O autonomous/evaluation/recorder.py:346-348 / N autonomous/evaluation/recorder.py:382-384: the manifest records the real table paths
MANIFEST_PATH_KEYS = {"telemetry": "telemetry_path", "episodes": "episode_metrics_path", "gate": "gate_path"}
# O interface/isaac/isaac_simulation_adapter.py:364-371 / N interface/isaac/isaac_simulation_adapter.py:560-567: capture stream folder and image root, null when capture is off
CAPTURE_RUNTIME_PATH = ("runtime", "group2_capture")
CAPTURE_OUTPUT_KEY = "output"
CAPTURE_IMAGE_ROOT_KEY = "image_storage_root"
STATUS_IMAGE_ROOT_KEY = STATUS_FIELDS["image_root"]
# O interface/group2/group2_capture.py:106,201 / N interface/group2/group2_capture.py:116,230: the two stream files inside the capture folder
FRAMES_FILE = "frames.jsonl"
TRANSITIONS_FILE = "transitions.jsonl"
# O interface/group2/group2_capture.py:283-286 / N :312-315: each renderer arm's label, its frame.json section, the frame.json key naming its image (one of the storage RGB_FIELDS the profile reports) and the renderer token the section records
RENDERERS = (("rasterized", "realtime", "realtime_rgb", "RealTimePathTracing"), ("path_traced", "pathtraced", "pathtraced_rgb", "PathTracing"))
RENDERER_CODE_NAMES = {label: code for label, _section, _key, code in RENDERERS}
RENDERER_IMAGE_KEYS = tuple(key for _label, _section, key, _code in RENDERERS)
# O interface/group2/group2_storage.py:289,297 / N :292,300: one frame.json per archived step folder
FRAME_FILE = "frame.json"
# O interface/group2/group2_capture.py:206 / N :235 and the storage REQUIRED_CAPTURE_FIELDS: the freeze_check values a committed frame carries
FREEZE_CHECK_PASSED = "passed"
FREEZE_CHECK_VALUES = (FREEZE_CHECK_PASSED, "failed_or_incomplete")
# N interface/group2/group2_capture.py:197-198: the kind of every committed frame; absent on O, where every frame is automatic
CAPTURE_KIND_KEY = "capture_kind"
CAPTURE_AUTOMATIC = "automatic"
CAPTURE_MANUAL = "manual"
CAPTURE_KINDS = (CAPTURE_AUTOMATIC, CAPTURE_MANUAL)
# O interface/group2/group2_storage.py:113,387 / N :116,169,393: episode_<sequence>_<uuid hex> and step_<step> archive folder names; a hidden folder (N .live) holds the live cache, never an archive
ARCHIVE_EPISODE_DIR = re.compile(r"^episode_\d+_[0-9a-f]{32}$")
ARCHIVE_STEP_DIR = re.compile(r"^step_(\d+)$")
ARCHIVE_HIDDEN_PREFIX = "."
# O interface/group2/group2_capture.py:343,357 / N interface/group2/group2_capture.py:383,397: the live ViewportFactory sets its capture strategy and the multi-GPU flag on an instance, which the probe cannot read without Kit, so the renderer settings read these source lines
CAPTURE_RENDER_PATTERNS = {
    "capture_strategy": (re.compile(r'self\.capture_strategy\s*=\s*"([^"]+)"'), str),
    "multi_gpu": (re.compile(r'"/renderer/multiGpu/enabled"\s*,\s*(True|False)\s*\)'), bool),
}
# G interface/group2/render_profiles.py, the module beside the capture module that the capture imports: each non-legacy render profile's fixed renderer switches and the published exposure record it reads; we scan it as text, as the capture module, and never import the base
RENDER_PROFILE_MODULE = "render_profiles.py"
RENDER_PROFILE_NEUTRAL = "legacy"
# G render_profiles.py PRODUCTION_V1_PATHTRACED and PRODUCTION_V1_SHARED: renderer setting name -> (pattern, cast); pt_denoiser overrides the Factory default the capture would otherwise apply
RENDER_PROFILE_PATTERNS = {
    "production_v1": {
        "pt_denoiser": (re.compile(r'\(\s*"/rtx/pathtracing/optixDenoiser/enabled"\s*,\s*(True|False)\s*\)'), bool),
        "pt_firefly_filter": (re.compile(r'\(\s*"/rtx/pathtracing/fireflyFilter/enabled"\s*,\s*(True|False)\s*\)'), bool),
        "auto_exposure": (re.compile(r'\(\s*"/rtx/post/histogram/enabled"\s*,\s*(True|False)\s*\)'), bool),
        "exposure_manifest_sha256": (re.compile(r'EXPOSURE_MANIFEST_SHA256\s*=\s*"([0-9a-f]{64})"'), str),
    },
}
# G render_profiles.py EXPOSURE_VERSION_DIR, EXPOSURE_FILE, EXPOSURE_MANIFEST, EXPOSURE_MANIFEST_SHA256: the exposure record production_v1 reads at run time and the manifest digest it holds that record to
RENDER_PROFILE_EXPOSURE_PATTERNS = {
    "version_dir": re.compile(r'EXPOSURE_VERSION_DIR\s*=\s*Path\(\s*"([^"]+)"\s*\)'),
    "file": re.compile(r'EXPOSURE_FILE\s*=\s*"([^"]+)"'),
    "manifest": re.compile(r'EXPOSURE_MANIFEST\s*=\s*"([^"]+)"'),
    "manifest_sha256": re.compile(r'EXPOSURE_MANIFEST_SHA256\s*=\s*"([0-9a-f]{64})"'),
}
RENDER_PROFILE_EXPOSURE_PROFILES = ("production_v1",)
# O autonomous/evaluation/recorder.py:538 / N autonomous/evaluation/recorder.py:594: the manifest key paths stamped per arm, each dropped before two arms are compared; a nested per-arm value is one more key path
VOLATILE_MANIFEST_KEYS = (("created_at",),)
# telemetry columns a base writes per process rather than per flight state, such as a wall-clock stamp, which matching_start and the divergence comparison skip; none on O (v6) or N (v11)
VOLATILE_TELEMETRY_COLUMNS = ()
NORMALIZE_TOKENS = {"arm_root": "<arm_root>", "run_id": "<run_id>", "capture_stream": "<capture_stream>", "kit_cache_base": "<kit_cache_base>", "stream_port": "<stream_port>", "perception_stream": "<perception_stream>"}
# G interface/isaac/isaac_simulation_adapter.py _start_perception_gate and launchers/run_autonomous.py, version 1.4: a gated flight records its gate under runtime.perception_gate and its --perception-stream under arguments; the stream and the two image keys are the one per-arm difference a gated plan pins, so they are tokens when two arms are compared, and a default manifest carries none of them
GATE_RUNTIME_PATH = ("runtime", "perception_gate")
GATE_STREAM_PATHS = (("arguments", "perception_stream"), (*GATE_RUNTIME_PATH, "stream"), (*GATE_RUNTIME_PATH, "image_key"), (*GATE_RUNTIME_PATH, "counterfactual_key"))
# the gate's two ledgers, located through the manifest like the telemetry, as output map entry -> runtime.perception_gate key
GATE_LEDGER_KEYS = {"perception_gate_ledger": "ledger_path", "policy_inputs": "policy_inputs_path"}
# G interface/isaac/runtime_bootstrap.py:24-33: the base caches Kit under <KIT_PORTABLE_ROOT or ~/.cache/jwst_inspect>/isaac-sim-<version>/<scene source>, records that path as runtime.kit_portable_root and appends it to kit_args as --portable-root; the part above isaac-sim-<version> is where shaders are cached, not a flight condition
KIT_PORTABLE_ROOT_LEVELS = 2
# arms.kit_args: a livestream worker's signal and UDP ports, which differ per worker and reach the manifest inside arguments.kit_args
STREAM_PORT_ARG = re.compile(r"\b(signalPort|streamPort)=\d+")
# O autonomous/evaluation/recorder.py:527 / N autonomous/evaluation/recorder.py:583: the manifest key holding the resolved run config that apply_to_args returns
MANIFEST_CONFIG_KEY = "config"
# manifest fields the harness reads by name, each a key path; absent on a base that does not write it
MANIFEST_FIELDS = {
    "run_id": ("run_id",),
    "telemetry_schema": ("telemetry_schema",),
    "episode_schema": ("episode_schema",),
    "config_schema": (MANIFEST_CONFIG_KEY, "schema"),
    "stream": (MANIFEST_CONFIG_KEY, "stream"),
    "capture_enabled": (MANIFEST_CONFIG_KEY, "capture", "enabled"),
    "factory_root_effective": (MANIFEST_CONFIG_KEY, "capture", "factory_root"),
    "survey_mode": (MANIFEST_CONFIG_KEY, "survey_mode"),
    "inspection_target": (MANIFEST_CONFIG_KEY, "inspection_target"),
    "continuous": (MANIFEST_CONFIG_KEY, "continuous"),
    "u2_handoff": (MANIFEST_CONFIG_KEY, "u2_handoff"),
    "seed": (MANIFEST_CONFIG_KEY, "seed"),
    "episodes": (MANIFEST_CONFIG_KEY, "episodes"),
    # O autonomous/evaluation/recorder.py:520 / N autonomous/evaluation/recorder.py:576
    "observation_version": ("observation_version",),
    # O launchers/run_autonomous.py:216 / N interface/isaac/isaac_simulation_adapter.py:448: the Isaac versions the launcher recorded in the runtime block
    "isaac_sim_version": ("runtime", "isaac_sim_version"),
    "isaac_lab_version": ("runtime", "isaac_lab_version"),
    # N interface/isaac/isaac_simulation_adapter.py:105,119; absent on O
    "simulation_device": ("runtime", "simulation_device"),
    "policy_device": ("runtime", "policy_device"),
    # G interface/isaac/runtime_bootstrap.py:33; absent on O
    "kit_portable_root": ("runtime", "kit_portable_root"),
    "sensor_noise_std": ("mission", "sensor_noise_std"),
    "scene_source_usd": ("scene", "source_usd"),
    "runtime_assets_manifest_sha256": ("scene", "source_contract", "runtime_assets", "manifest_sha256"),
    # N interface/isaac/isaac_scene_loader.py:136-139: the pins of the published versions a scene read in place (jwst_eval), absent for snapshot scenes and on O
    "published_assets": ("scene", "source_contract", "published_assets"),
    "capture_runtime": CAPTURE_RUNTIME_PATH,
    # N interface/isaac/isaac_simulation_adapter.py:466-475: present only when manual controls were attached to the flight
    "manual_controls": ("runtime", "manual_controls"),
    # O autonomous/evaluation/recorder.py:539-542 / N autonomous/evaluation/recorder.py:595-598: the parsed launcher arguments, where out_dir is the --out-dir dest
    "arguments_out_dir": ("arguments", "out_dir"),
    # the --scene-usd default the launcher derives from its own base root, read by manifest_base_root
    "arguments_scene_usd": ("arguments", "scene_usd"),
}
# O autonomous/evaluation/recorder.py:530-535 / G autonomous/evaluation/recorder.py:606-613: the manifest key holding the sha256 of every *.py file under autonomous, interface and launchers of the base the run flew, keyed by path relative to that base root, the same keys as tree_digest entries
MANIFEST_SOURCES_KEY = "source_sha256"
# O interface/isaac/isaac_scene_loader.py:23-24 and launchers/run_autonomous.py:36 / G interface/isaac/isaac_scene_loader.py:24-25 and launchers/run_autonomous.py:39,388: the --scene-usd default is the resolved base root joined with these parts, and the manifest records it under arguments.scene_usd because the harness never passes --scene-usd
BASE_ROOT_ANCHOR = ("autonomous", "scenes", "simple_scene.usd")
# the run-config fields dry validation reads from the resolved config, the same table as the manifest reads
CONFIG_FIELDS = tuple(name for name, path in MANIFEST_FIELDS.items() if path[0] == MANIFEST_CONFIG_KEY)
# the fields the plan gate cannot judge without, written by both bases (V1 and v1.1 probe manifests); survey_mode, inspection_target and u2_handoff are absent on O
REQUIRED_CONFIG_FIELDS = ("config_schema", "stream", "capture_enabled", "factory_root_effective", "continuous", "seed", "episodes")

# O autonomous/environment/inspection_environment.py:785 and interface/isaac/isaac_simulation_adapter.py:242 / N autonomous/environment/flight_loop.py:162 and interface/isaac/isaac_simulation_adapter.py:359: the states status.json ends in, completed being the state of a flight that ran its whole budget or, under stop_on_coverage_target, ended at mission_success
FLIGHT_COMPLETED_STATE = "completed"
FLIGHT_TERMINAL_STATES = (FLIGHT_COMPLETED_STATE, "stopped", "failed")
# N interface/flight_session.py:26,39-40,56,90,104 and interface/isaac/isaac_simulation_adapter.py:421,431,456,460; absent on O
SESSION_LINK_FILE = "session_link.json"
SESSION_FILE = "session.json"
CLOSE_SESSION_FILE = "close_session.json"
START_REQUEST_FILE = "start_request.json"
SESSION_LINK_KEY = "directory"
SESSION_IDLE_STATE = "idle"
# N interface/flight_session.py:39,101,104: the session.json keys holding the session state and its last update; absent on O
SESSION_STATE_KEY = "state"
SESSION_UPDATED_KEY = "updated_at"
# README section 3: the poll of every harness wait loop; a launcher's exit ends the wait at once, so the poll sets how soon a done flight's idle session is closed and a stall is judged, and it stays 10 s until an arm flies at 1 s (G interface/isaac/isaac_simulation_adapter.py:482-484 builds the flight controls just after publishing idle)
POLL_KNOB = "R2P_POLL_S"
POLL_DEFAULT_S = 10.0
# README section 3: how often a wait loop prints its progress line, apart from the poll, so a shorter poll leaves the log as long as a 10 s poll made it
PROGRESS_PRINT_KNOB = "R2P_PROGRESS_PRINT_S"
PROGRESS_PRINT_DEFAULT_S = 10.0

# Telemetry roles with aliases in preference order: O autonomous/evaluation/recorder.py:135 / N autonomous/evaluation/recorder.py:152; v1 names kept in both. A renamed launcher column costs one alias here: harness_columns writes it under its role name, which the schema, validate and divergence read
TELEMETRY_KEY_ROLES = ("episode_id", "seed", "step")
ACTION_ROLES = (
    "commanded_force_x_normalized", "commanded_force_y_normalized", "commanded_force_z_normalized",
    "commanded_torque_x_normalized", "commanded_torque_y_normalized", "commanded_torque_z_normalized",
)
STATE_ROLES = (
    "position_x_m", "position_y_m", "position_z_m",
    "quaternion_x", "quaternion_y", "quaternion_z", "quaternion_w",
    "linear_velocity_x_mps", "linear_velocity_y_mps", "linear_velocity_z_mps",
    "angular_velocity_x_radps", "angular_velocity_y_radps", "angular_velocity_z_radps",
)
TELEMETRY_ROLES = {role: (role,) for role in (*TELEMETRY_KEY_ROLES, *ACTION_ROLES, *STATE_ROLES)}
# O autonomous/evaluation/recorder.py:136 / N autonomous/evaluation/recorder.py:153
EPISODE_ROLES = {role: (role,) for role in ("episode_id", "episode_status", "termination_reason")}
# N autonomous/evaluation/recorder.py:31,91-92,255-260: the values an automatic flight writes in every telemetry row; absent on O
CONTROL_OWNERSHIP = {
    "control_mode": ("automatic",),
    "manual_assisted": ("False",),
    "manual_steps": ("0",),
    "recovery_state": ("idle",),
}
CONTROL_AUTOMATIC = "automatic"
CONTROL_VIOLATED = "violated"
CONTROL_NOT_RECORDED = "not_recorded"
# a launcher column whose name a harness prefix column already takes is carried under this prefix, so a recorder that adds such a column never collides with the harness tables
LAUNCHER_COLUMN_PREFIX = "launcher_"
# O autonomous/environment/inspection_environment.py:707-709 / N autonomous/environment/flight_loop.py:46-48: episodes count from 1 and, with no flight experiment loaded, episode e resets with launcher seed + e - 1; telemetry rows start at control step 1 because step 0 is the reset state (agent3.md sections 2.1 and 4.2)
FIRST_EPISODE_ID = 1
FIRST_TELEMETRY_STEP = 1

# isaaclab/app/app_launcher.py:755,783,816,937,956 read these launch switches, and O interface/dashboard/dashboard_config.py:181 / N interface/run_config.py:254 read LIVESTREAM
APP_LAUNCHER_ENV = ("LIVESTREAM", "HEADLESS", "ENABLE_CAMERAS", "XR", "PUBLIC_IP")
# O absent / N interface/isaac/isaac_simulation_adapter.py:544, interface/task_storage.py:29 and interface/flight_session.py:142 read these output roots
OUTPUT_ROOT_ENV = ("GROUP2_MANUAL_STORAGE_ROOT", "JWST_OUTPUT_ROOT")
# O interface/isaac/isaac_physx_bridge.py:59-63 / N interface/isaac/isaac_physx_bridge.py:61-65 read these scene choices
SCENE_ENV = ("AUTONOMOUS_SCENE_SOURCE", "AUTONOMOUS_SCENE_USD", "GROUP1_SCENE_USD", "GROUP1_SCENE_MODE", "JWST_TARGET_USD")
# a member's shell must not reach a base process through any variable the base or AppLauncher reads
SCRUBBED_ENV = (*APP_LAUNCHER_ENV, *OUTPUT_ROOT_ENV, *SCENE_ENV)
# O launchers/run_autonomous.py:208 / N interface/isaac/runtime_bootstrap.py:24: the Kit cache base the launcher reads and the harness passes through
BASE_READ_ENV = ("KIT_PORTABLE_ROOT",)
# Kit accepts its license and privacy prompts only from these variables, run-verified in v1 job 10451
KIT_EULA_ENV = {"OMNI_KIT_ACCEPT_EULA": "Y", "ACCEPT_EULA": "Y", "PRIVACY_CONSENT": "Y"}
# G 409842c G2_benchmark/capture/collect_flight.py:87-88,224,416-429: Group 2 gives each concurrent Kit process of one account its own KIT_PORTABLE_ROOT; the second viz_kit arm of job 26431 waited on the first launcher with one shared cache, but jobs 26433, 26437 and 26444 shared one cache and captured at once, so the cache is not shown to be the cause of that wait
KIT_CACHE_ENV = "KIT_PORTABLE_ROOT"
KIT_CACHE_SLOT_PREFIX = "r2p_slot_"
KIT_CACHE_LOCK_PREFIX = "jwst-r2p-kit-cache"


def kit_cache_root() -> Path:
    """We read the directory that holds this account's per-worker Kit cache slots, refusing a relative path, which the harness and the launcher would resolve against two different working directories."""
    root = Path(knob_str("R2P_KIT_CACHE_ROOT", str(Path.home() / ".cache" / "jwst_inspect"))).expanduser()
    if not root.is_absolute():
        raise ValueError(f"R2P_KIT_CACHE_ROOT={str(root)!r}: configured a relative path, an absolute path required; the harness creates slots from its own working directory while the launcher runs from the base root (G interface/isaac/runtime_bootstrap.py:24-25)")
    # the slots and Kit's own caches are written under this root, so it passes the check every other harness writer passes (README section 11); pairs imports base, hence the local import
    from r2p_harness import pairs
    pairs.refuse_forbidden_root(root, "R2P_KIT_CACHE_ROOT")
    return root


def kit_cache_slots() -> int:
    """We read how many Kit cache slots this account's concurrent workers may hold, refusing a count below one."""
    slots = knob_int("R2P_KIT_CACHE_SLOTS", 8)
    if slots < 1:
        raise ValueError(f"R2P_KIT_CACHE_SLOTS={slots}: configured {slots}, at least one slot required")
    return slots


@contextlib.contextmanager
def kit_cache_slot(label: str):
    """We reserve the first free Kit cache slot of this account for one concurrent worker, holding it by an abstract socket, and yield its root until the worker ends."""
    root = kit_cache_root()
    slots = kit_cache_slots()
    # slots under another root are other folders, so the lock names carry the root as well as the account
    namespace = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:12]
    held = []
    for index in range(slots):
        lock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            lock.bind(f"\0{KIT_CACHE_LOCK_PREFIX}-{os.getuid()}-{namespace}-{index}")
        except OSError:
            lock.close()
            held.append(index)
            continue
        path = root / f"{KIT_CACHE_SLOT_PREFIX}{index}"
        try:
            path.mkdir(parents=True, exist_ok=True)
            warm = any(path.iterdir())
            print(f"kit_cache_slot {label} slot={index} root={path} warm={warm} held_by_others={held}", flush=True)
            yield path
        finally:
            lock.close()
            print(f"kit_cache_slot {label} released slot={index} root={path}", flush=True)
        return
    raise RuntimeError(f"kit_cache_slot {label}: all {slots} slots under {root} are held by other workers of this account (held {held}); raise R2P_KIT_CACHE_SLOTS or wait for a worker to end")

# git cat-file blob HEAD:autonomous/src/jwst_code/autonomous/scenes/simple_scene.usd on GitLab main 1093fe5: the stored blob of an LFS-tracked file, the pointer a checkout without git-lfs leaves in place of content
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
TREE_SKIP_DIRS = ("__pycache__", ".pytest_cache", ".git", ".mypy_cache", ".ruff_cache")
TREE_SKIP_SUFFIXES = (".pyc", ".pyo")
# the tree_digest key holding relative path to sha256; only these entries can name the paths a drift gate refuses on
TREE_ENTRIES_KEY = "entries"
# Check 4 of the change plan: a lock document is a JSON object with a root and a files list of {path, sha256, source}; N interface/runtime_assets.json and interface/group1/asset_lock.json, none on O
LOCK_DOCUMENT_KEYS = ("root", "files")
LOCK_ENTRY_KEYS = ("path", "sha256", "source")
PROVENANCE_SKIP_DIRS = ("tests", *TREE_SKIP_DIRS)
PUBLICATION_MANIFEST = "PUBLICATION_MANIFEST.csv"
CURRENT_POINTER = "current"
METHOD_LOCK_CHAIN = "lock_chain"
METHOD_UNRESOLVED = "unresolved"
VOLATILE_PROFILE_KEYS = ("elapsed_s", "probe_run", "written_utc", "role_elapsed_s")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
# marks a manifest field the base did not write, distinct from one it wrote as null
_ABSENT = object()


@dataclasses.dataclass(frozen=True)
class BaseRoot:
    """We name one base root and which source chose it."""

    path: Path
    source: str


@dataclasses.dataclass(frozen=True)
class Finding:
    """We record one checked base fact with its status, detected and expected values and the evidence behind it."""

    item: str
    status: str
    detected: object
    expected: object
    evidence: str

    def as_dict(self) -> dict:
        """We return the finding as a plain dict for JSON documents."""
        return dataclasses.asdict(self)


def base_root_from(path, source: str) -> BaseRoot:
    """We accept PATH as a base root when it holds the launcher module, refusing it otherwise with the source named."""
    if source not in (SOURCE_KNOB, SOURCE_IN_TREE):
        raise ValueError(f"base root source {source!r} is not one of {(SOURCE_KNOB, SOURCE_IN_TREE)}")
    root = Path(os.path.abspath(os.path.expanduser(str(path))))
    launcher = root.joinpath(*LAUNCHER_MODULE.split(".")).with_suffix(".py")
    if not launcher.is_file():
        raise FileNotFoundError(f"base root {root} (source {source}) has no {launcher.relative_to(root)}; expected a jwst_code directory holding the launcher module {LAUNCHER_MODULE}")
    return BaseRoot(path=root, source=source)


def resolve_base_root(planned: str | None = None) -> BaseRoot:
    """We resolve the base root from R2P_BASE_ROOT when set, else the in-tree sibling of the harness, and refuse a root that differs from the PLANNED one."""
    configured = knob_str("R2P_BASE_ROOT", "")
    in_tree = HARNESS_SRC / IN_TREE_BASE_NAME
    if configured:
        root = base_root_from(configured, SOURCE_KNOB)
    elif (in_tree / Path(*LAUNCHER_MODULE.split("."))).with_suffix(".py").is_file():
        root = base_root_from(in_tree, SOURCE_IN_TREE)
    else:
        raise FileNotFoundError(f"no base root: R2P_BASE_ROOT is unset and the in-tree base {in_tree} has no {Path(*LAUNCHER_MODULE.split('.')).with_suffix('.py')}; set R2P_BASE_ROOT to a jwst_code directory")
    if planned is not None:
        planned_path = Path(os.path.abspath(os.path.expanduser(str(planned))))
        if planned_path != root.path and planned_path.resolve() != root.path.resolve():
            raise ValueError(f"base root detected {root.path} (source {root.source}) differs from the planned {planned_path}; set R2P_BASE_ROOT={planned_path} or plan again against the new base")
    print(f"resolve_base_root path={root.path} source={root.source} planned={planned or 'none'}", flush=True)
    return root


def interpreter() -> Path:
    """We resolve the Isaac Lab interpreter under R2P_ISAACLAB_ROOT and refuse a missing one."""
    root = Path(knob_str("R2P_ISAACLAB_ROOT", "/data/shared/env/IsaacLab"))
    python = root / "env_isaaclab" / "bin" / "python"
    if not python.is_file():
        raise FileNotFoundError(f"Isaac Lab interpreter missing at {python}; detected R2P_ISAACLAB_ROOT={root}")
    return python


def child_env(base_root) -> tuple[dict, dict]:
    """We build the environment a base process runs with: the caller's environment without the scrubbed names, the Kit acceptance variables and the base root first on PYTHONPATH, plus the subset we record."""
    root = _root_path(base_root)
    env = dict(os.environ)
    scrubbed = sorted(name for name in SCRUBBED_ENV if name in env)
    for name in scrubbed:
        env.pop(name)
    env.update(KIT_EULA_ENV)
    existing = os.environ.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([str(root), existing]) if existing else str(root)
    inherited = {name: env[name] for name in BASE_READ_ENV if name in env}
    subset = {"set": {**KIT_EULA_ENV, "PYTHONPATH": env["PYTHONPATH"]}, "inherited": inherited, "scrubbed": scrubbed}
    print(f"child_env base_root={root} scrubbed={scrubbed} inherited={sorted(inherited)} pythonpath_entries={len(env['PYTHONPATH'].split(os.pathsep))}", flush=True)
    return env, subset


def tree_digest(base_root) -> dict:
    """We digest every file under the base root by relative path, size and sha256, refusing a tree that holds a Git LFS pointer instead of content."""
    root = _root_path(base_root)
    if not root.is_dir():
        raise FileNotFoundError(f"tree_digest: base root {root} is not a directory")
    started = time.monotonic()
    entries: dict[str, str] = {}
    sizes: dict[str, int] = {}
    pointers: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        # os.walk lists a symlinked directory among dirnames without descending, so we record its target as an entry instead of losing it
        linked = sorted(d for d in dirnames if d not in TREE_SKIP_DIRS and (Path(dirpath) / d).is_symlink())
        dirnames[:] = sorted(d for d in dirnames if d not in TREE_SKIP_DIRS and d not in linked)
        for name in sorted(filenames) + linked:
            if name.endswith(TREE_SKIP_SUFFIXES):
                continue
            path = Path(dirpath) / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                target = os.readlink(path)
                entries[relative] = hashlib.sha256(f"symlink:{target}".encode("utf-8")).hexdigest()
                sizes[relative] = 0
                continue
            with open(path, "rb") as fh:
                head = fh.read(len(LFS_POINTER_PREFIX))
                if head == LFS_POINTER_PREFIX:
                    pointers.append(relative)
                fh.seek(0)
                entries[relative] = hashlib.file_digest(fh, "sha256").hexdigest()
            sizes[relative] = path.stat().st_size
    if pointers:
        raise ValueError(f"tree_digest refuses {root}: {len(pointers)} file(s) are Git LFS pointers, not content: {pointers}; detected prefix {LFS_POINTER_PREFIX.decode('ascii')!r}, expected file content; fetch the content or use a commit that stores these files in Git")
    lines = "".join(f"{relative}\0{sizes[relative]}\0{entries[relative]}\n" for relative in sorted(entries))
    digest = hashlib.sha256(lines.encode("utf-8")).hexdigest()
    result = {"root": root.as_posix(), "sha256": digest, "files": len(entries), "bytes": sum(sizes.values()), TREE_ENTRIES_KEY: dict(sorted(entries.items()))}
    print(f"tree_digest root={root} files={result['files']} bytes={result['bytes']} sha256={digest[:16]} elapsed_s={time.monotonic() - started:.2f}", flush=True)
    return result


def tree_diff(planned: dict, current: dict) -> list[str]:
    """We list the relative paths whose digest differs, appeared or vanished between two tree_digest results, in path order, refusing a digest that lacks its per-file entries."""
    before, after = _tree_entries(planned, "planned"), _tree_entries(current, "current")
    return sorted(path for path in set(before) | set(after) if before.get(path) != after.get(path))


def launcher_args(argv) -> list[str]:
    """We return the launcher's own arguments from a full argv that may start with the interpreter, its flags and -m LAUNCHER_MODULE."""
    items = [str(item) for item in argv]
    for index in range(len(items) - 1):
        if items[index] == "-m" and items[index + 1] == LAUNCHER_MODULE:
            return items[index + 2:]
    if LAUNCHER_MODULE in items:
        raise ValueError(f"argv names {LAUNCHER_MODULE} without a preceding -m: {items[:8]}")
    return items


def run_probe(base_root, mode: str, payload: dict | None = None, log_path=None) -> dict:
    """We run base_probe MODE in the Isaac Lab interpreter with the base root first on sys.path, supervised on the R2P_PROBE_STALL_S stall window, and return its JSON document."""
    if mode not in PROBE_MODES:
        raise ValueError(f"probe mode {mode!r} is not one of {PROBE_MODES}")
    if mode in ("validate", "storage") and not payload:
        raise ValueError(f"probe mode {mode} needs a payload: validate takes argvs, storage takes scratch")
    root = base_root if isinstance(base_root, BaseRoot) else base_root_from(base_root, SOURCE_KNOB)
    stall_s = knob_float("R2P_PROBE_STALL_S", 60.0)
    if stall_s <= 0:
        raise ValueError(f"R2P_PROBE_STALL_S={stall_s} must be positive")
    python = interpreter()
    env, subset = child_env(root)
    existing = os.environ.get("PYTHONPATH", "")
    # the base root stays first so base modules shadow nothing of ours, and the harness follows so the probe can import base.py
    env["PYTHONPATH"] = os.pathsep.join([str(root.path), str(HARNESS_SRC)] + ([existing] if existing else []))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subset["set"].update(PYTHONPATH=env["PYTHONPATH"], PYTHONDONTWRITEBYTECODE=env["PYTHONDONTWRITEBYTECODE"])
    with tempfile.TemporaryDirectory(prefix="r2p_base_probe_") as tmp:
        out_path = Path(tmp) / f"{mode}.json"
        argv = [str(python), *PYTHON_FLAGS, "-m", PROBE_MODULE, mode, "--out", str(out_path)]
        if payload:
            input_path = Path(tmp) / f"{mode}_input.json"
            input_path.write_text(json.dumps(payload, indent=1, default=str) + "\n", encoding="utf-8")
            argv += ["--input", str(input_path)]
        log = Path(log_path) if log_path is not None else Path(tmp) / f"{mode}.log"
        print(f"run_probe start mode={mode} base_root={root.path} source={root.source} interpreter={python} stall_window_s={stall_s} log={log}", flush=True)
        run = _supervised_run(argv, root.path, env, log, stall_s, f"base_probe {mode}")
        if run["stalled"] or run["exit_status"] != 0 or not out_path.is_file():
            raise RuntimeError(f"base probe {mode} on {root.path} failed: exit_status={run['exit_status']} stalled={run['stalled']} output_present={out_path.is_file()} expected exit 0 with a JSON document; output tail {run['output_tail']}")
        with open(out_path, encoding="utf-8") as fh:
            doc = json.load(fh)
    doc["probe_run"] = {key: run[key] for key in ("exit_status", "elapsed_s", "started_utc", "ended_utc", "stall_window_s", "output_lines")}
    doc["probe_run"].update({"mode": mode, "interpreter": str(python), "cwd": str(root.path), "base_root_source": root.source, "env": subset, "log": str(log) if log_path is not None else ""})
    print(f"run_probe done mode={mode} base_root={root.path} elapsed_s={run['elapsed_s']} keys={len(doc)}", flush=True)
    return doc


def profile_digest(profile: dict) -> str:
    """We digest a probe profile as canonical JSON without its timings and run record, so the same base gives the same digest."""
    stable = {key: value for key, value in profile.items() if key not in VOLATILE_PROFILE_KEYS}
    return hashlib.sha256(json.dumps(stable, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def check_profile(profile: dict, settings: dict, launch_mode: str) -> list[Finding]:
    """We check a probe profile against the flags, pins, roles, scene and ranges the harness needs for SETTINGS in LAUNCH_MODE, returning one finding per item."""
    findings: list[Finding] = []
    add = findings.append
    flags = profile.get("flags") or {}
    modules = profile.get("modules") or {}
    failed_imports = profile.get("failed_imports") or {}
    for role, spec in ROLES.items():
        module = modules.get(role)
        absent = (profile.get("absent") or {}).get(role)
        if module:
            add(Finding(f"role:{role}", "pass", module, list(spec["modules"]), (profile.get("files") or {}).get(role, "")))
        elif role in failed_imports:
            # a candidate that exists but breaks inside its own import is a defect of the base, optional role or not
            add(Finding(f"role:{role}", "fail", absent, list(spec["modules"]), f"candidate {failed_imports[role]} exists but failed to import"))
        else:
            add(Finding(f"role:{role}", "absent" if spec["optional"] else "fail", absent, list(spec["modules"]), "optional role" if spec["optional"] else "required role"))
    for role, names in sorted((profile.get("missing_attrs") or {}).items()):
        spec = ROLES.get(role) or {}
        for name in names:
            required = name not in spec.get("info_attrs", ())
            add(Finding(f"attr:{role}.{name}", "fail" if required else "warn", None, name, f"{'required' if required else 'informational'} attribute of {modules.get(role)}"))
    for section, error in sorted((profile.get("errors") or {}).items()):
        add(Finding(f"probe_error:{section}", "fail", error, "no error", "base_probe"))
    for role, path in sorted((profile.get("outside_root") or {}).items()):
        add(Finding(f"module_location:{role}", "fail", path, f"under {profile.get('base_root')}", "base_probe module __file__"))
    add(Finding("app_launcher_args", "pass" if profile.get("app_launcher_args") is True else "fail", profile.get("app_launcher_args"), True, f"{APP_LAUNCHER_MODULE}.{APP_LAUNCHER_CLASS}.{APP_LAUNCHER_ADDER}"))
    if launch_mode not in LAUNCH_MODE_FLAGS:
        add(Finding("launch_mode", "fail", launch_mode, list(LAUNCH_MODE_FLAGS), "base.LAUNCH_MODE_FLAGS"))
        mode_flags = ()
    else:
        add(Finding("launch_mode", "pass", launch_mode, list(LAUNCH_MODE_FLAGS), "base.LAUNCH_MODE_FLAGS"))
        mode_flags = LAUNCH_MODE_FLAGS[launch_mode]
    for _value, flag in mode_flags:
        add(Finding(f"flag:{flag}", "pass" if flag in flags else "fail", flag in flags, True, f"launch mode {launch_mode}"))
    for source, flag in LAUNCH_FLAGS:
        if flag not in flags:
            add(Finding(f"flag:{flag}", "fail", False, True, f"carries {source}"))
            continue
        choices = flags[flag].get("choices")
        keys = source.split()
        if choices and not source.startswith("harness.") and len(keys) == 1:
            if keys[0] not in settings:
                add(Finding(f"flag:{flag}", "fail", f"settings lack {keys[0]}", keys[0], f"carries {source}"))
                continue
            value = settings[keys[0]]
            accepted = [str(choice) for choice in choices]
            add(Finding(f"flag:{flag}", "pass" if str(value) in accepted else "fail", value, choices, f"parser choices for {source}"))
        else:
            add(Finding(f"flag:{flag}", "pass", True, True, f"carries {source}"))
    add(Finding(f"flag:{SET_FLAG}", "pass" if SET_FLAG in flags else "fail", SET_FLAG in flags, True, f"carries {list(HARNESS_SET_PINS)} and R2P_CONFIG_SET edits"))
    for pin in OPTIONAL_PINS:
        add(Finding(f"optional_pin:{pin}", "pass" if pin in flags else "absent", pin in flags, "passed when offered", "base.OPTIONAL_PINS"))
    sources = profile.get("observation_sources") or []
    add(Finding("observation_source", "pass" if OBSERVATION_SOURCE in sources else "fail", sources, OBSERVATION_SOURCE, "launcher OBSERVATION_SOURCES"))
    supported = profile.get("session_close_supported") is True
    session_module = modules.get("session")
    if session_module:
        # a base that keeps a streamed launch open must also let us close it, or every streamed arm idles to the stall window
        commands = (profile.get("session") or {}).get("SESSION_COMMANDS") or []
        offered = SESSION_CLOSE_COMMAND in commands
        detected = {"command_choice": supported, "session_commands": commands}
        add(Finding("session_close", "pass" if supported and offered else "fail", detected, f"{SESSION_CLOSE_COMMAND} among the {COMMAND_FLAG} choices and the session module's SESSION_COMMANDS", f"session module {session_module}"))
    elif supported:
        add(Finding("session_close", "warn", supported, f"a session module among {list(ROLES['session']['modules'])} behind {COMMAND_FLAG} {SESSION_CLOSE_COMMAND}", f"{COMMAND_FLAG} choices"))
    else:
        add(Finding("session_close", _optional_status("session", failed_imports), supported, f"{COMMAND_FLAG} {SESSION_CLOSE_COMMAND} when the base keeps a session open", failed_imports.get("session", "base without a session module")))
    if session_module or supported:
        add(Finding(f"flag:{CONTROL_DIR_FLAG}", "pass" if CONTROL_DIR_FLAG in flags else "fail", CONTROL_DIR_FLAG in flags, True, f"carries the metrics directory of {COMMAND_FLAG} {SESSION_CLOSE_COMMAND}"))
    recorder = profile.get("recorder") or {}
    findings.extend(_role_findings(recorder.get(RECORDER_TELEMETRY_ATTR) or [], TELEMETRY_ROLES, "telemetry_role", recorder.get("TELEMETRY_SCHEMA_VERSION")))
    findings.extend(_role_findings(recorder.get(RECORDER_EPISODE_ATTR) or [], EPISODE_ROLES, "episode_role", recorder.get("EPISODE_METRICS_SCHEMA_VERSION")))
    storage = profile.get("storage") or {}
    intervals = save_intervals(profile) if storage.get("SAVE_INTERVALS") else {}
    save_mode = settings.get("save_mode")
    if save_mode is None or int(save_mode) not in intervals:
        add(Finding("storage:save_mode", "fail", save_mode, sorted(intervals), "storage SAVE_INTERVALS"))
    else:
        interval = intervals[int(save_mode)]
        add(Finding("storage:save_mode", "pass" if interval else "fail", interval, "an archive interval of at least 1 step", "storage SAVE_INTERVALS"))
        capture_every = settings.get("capture_every")
        if interval and capture_every:
            # collect exports a capture only from its archived step folder, so every captured step must fall on the archive interval; job 26476 captured every 50 steps under save mode 3 (interval 100), committed 48 frames per arm, archived 24, and collect refused it
            covered = int(capture_every) % int(interval) == 0
            add(Finding("storage:archive_covers_capture", "pass" if covered else "fail", f"capture_every={capture_every} archive interval={interval} under save_mode={save_mode}", f"capture_every a multiple of the save mode's archive interval, among save modes {intervals}", "storage SAVE_INTERVALS and records._archived_frames"))
    required = [list(pair) for pair in storage.get("REQUIRED_CAPTURE_FIELDS") or []]
    add(Finding("storage:freeze_check", "pass" if ["freeze_check", "passed"] in required else "fail", required, ["freeze_check", "passed"], "storage REQUIRED_CAPTURE_FIELDS"))
    rgb_fields = storage.get("RGB_FIELDS") or {}
    paired = isinstance(rgb_fields, dict) and all(rgb_fields.get(key) for key in RENDERER_IMAGE_KEYS)
    add(Finding("storage:rgb_fields", "pass" if paired else "fail", rgb_fields, f"an image name for every paired renderer key {list(RENDERER_IMAGE_KEYS)}", "storage RGB_FIELDS"))
    pins = profile.get("capture_pins") or {}
    for name in CAPTURE_PINS.values():
        value = pins.get(name)
        valid = isinstance(value, str) and (bool(_HEX64.match(value)) or os.path.isabs(value))
        add(Finding(f"pin:{name}", "pass" if valid else "fail", value, "64 hex or an absolute path", "capture module attribute"))
    inspector = profile.get("inspector") or {}
    for name in ROLES["inspector"]["profile_fields"]:
        value = inspector.get(name)
        add(Finding(f"inspector:{name}", "pass" if value else "fail", value, "non-empty", "inspector PROFILE"))
    scenes = profile.get("scene_files") or {}
    mode = settings.get("group1_scene_mode")
    entry = scenes.get(mode) if isinstance(scenes, dict) else None
    if entry is None:
        add(Finding("scene_mode", "fail", mode, sorted(scenes) if isinstance(scenes, dict) else scenes, "scenes GROUP1_SCENE_FILES"))
    else:
        add(Finding("scene_mode", "pass" if Path(entry).is_file() else "fail", entry, f"an existing entry for mode {mode}", "scenes GROUP1_SCENE_FILES"))
    ranges = {row[0]: (row[1], row[2]) for row in (profile.get("run_config") or {}).get("RUN_INTEGER_RANGES") or []}
    for key, field in RANGE_SETTINGS.items():
        value = settings.get(key)
        if field not in ranges or value is None:
            add(Finding(f"range:{key}", "fail", value, field, "run_config RUN_INTEGER_RANGES"))
            continue
        low, high = ranges[field]
        add(Finding(f"range:{key}", "pass" if low <= int(value) <= high else "fail", value, [low, high], f"run_config RUN_INTEGER_RANGES {field}"))
    add(Finding("range:seed", "pass" if SEED_RANGE_FIELD in ranges else "fail", list(ranges.get(SEED_RANGE_FIELD, ())), "a discovered seed range", "run_config RUN_INTEGER_RANGES"))
    cadences = (profile.get("run_config") or {}).get("CADENCES") or []
    capture_every = settings.get("capture_every")
    add(Finding("range:capture_every", "pass" if capture_every is not None and int(capture_every) in cadences else "fail", capture_every, cadences, "run_config CADENCES"))
    runtime_assets = profile.get("runtime_assets")
    if runtime_assets:
        locked = runtime_assets.get("locked_paths") or {}
        lock_path = runtime_assets.get("lock_path", "")
        # N interface/group1/asset_baseline.py:32-39,90 verifies every group1 file before a locked scene composes and the inventory is one pinned snapshot, so any removal refuses here, before the allocation
        missing = []
        published = (runtime_assets.get("published") or {}).get("entries") or {}
        for name, path in sorted(locked.items()):
            present = Path(path).exists()
            if not present:
                missing.append(name)
            expected = "an existing root of the pinned published version" if name in published else "an existing path in the pinned snapshot"
            add(Finding(f"runtime_asset:{name}", "pass" if present else "fail", path if present else f"absent {path}", expected, lock_path))
        add(Finding("runtime_assets", "pass" if locked and not missing else "fail", {"snapshot": runtime_assets.get("snapshot"), "locked": len(locked), "missing": missing}, "every locked path present", lock_path))
    else:
        add(Finding("runtime_assets", _optional_status("runtime_assets", failed_imports), None, "optional runtime inventory", failed_imports.get("runtime_assets", f"base without {ROLES['runtime_assets']['modules'][0]}")))
    baseline = profile.get("asset_baseline")
    add(Finding("asset_baseline", "pass" if baseline else _optional_status("asset_baseline", failed_imports), (baseline or {}).get("baseline"), "optional asset baseline", (baseline or {}).get("lock_path", failed_imports.get("asset_baseline", f"base without {ROLES['asset_baseline']['modules'][0]}"))))
    findings.extend(condition_findings(profile, settings))
    findings.extend(dimension_findings(profile, settings))
    failed = [finding.item for finding in findings if finding.status == "fail"]
    print(f"check_profile base_root={profile.get('base_root')} launch_mode={launch_mode} findings={len(findings)} failed={len(failed)} first_failed={failed[:5]}", flush=True)
    return findings


def condition_findings(profile: dict, settings: dict) -> list[Finding]:
    """We check the survey pin and every condition flag of SETTINGS against the capabilities the profile shows, one finding each: pass when passed, absent for a neutral value the base lacks, fail for any other value the base lacks."""
    try:
        capabilities = condition_capabilities(profile)
    except ValueError as exc:
        return [Finding(SURVEY_MODE_FIELD, "fail", str(exc), f"the {RUN_CONFIG_DEFAULTS_SECTION} profile section", f"run_config {ROLES['run_config']['defaults_call']}()")]
    values = {key: settings.get(key, neutral) for key, neutral in CONDITION_NEUTRAL.items()}
    record, problems = resolve_conditions(capabilities, settings.get(SURVEY_MODE_FIELD, SURVEY_MODE_INHERENT), values, profile.get("base_root"))
    survey = record[SURVEY_MODE_FIELD]
    findings = [Finding(SURVEY_MODE_FIELD, "fail" if SURVEY_MODE_FIELD in problems else "pass", {key: survey[key] for key in ("value", "route", "base_default")}, f"passed as {SET_FLAG} when the run-config defaults carry {SURVEY_MODE_FIELD}, else the inherent {SURVEY_MODE_INHERENT!r} navigation", problems.get(SURVEY_MODE_FIELD) or f"run_config {ROLES['run_config']['defaults_call']}() fields")]
    for key, entry in record["flags"].items():
        status = "fail" if key in problems else ("pass" if entry["passed"] or entry["offered"] else "absent")
        detected = {name: entry[name] for name in ("value", "flag", "offered", "passed")}
        expected = f"{entry['flag']} omitted while unset; a value only through an offered flag" if entry["neutral"] is None else f"the neutral {entry['neutral']!r} passed when the parser offers {entry['flag']}, omitted otherwise; another value only through an offered flag"
        findings.append(Finding(f"condition:{key}", status, detected, expected, problems.get(key) or "base.CONDITION_FLAGS"))
    return findings


def optional_pins(profile: dict) -> list[str]:
    """We return the optional pin flags the probed parser offers, in contract order."""
    flags = profile.get("flags") or {}
    return [pin for pin in OPTIONAL_PINS if pin in flags]


def seed_range(profile: dict) -> list[int]:
    """We return the [low, high] seed range the probed run-config validator enforces, refusing a profile without one."""
    for row in (profile.get("run_config") or {}).get("RUN_INTEGER_RANGES") or []:
        if row[0] == SEED_RANGE_FIELD:
            return [int(row[1]), int(row[2])]
    raise ValueError(f"profile of {profile.get('base_root')} has no {SEED_RANGE_FIELD} entry in run_config RUN_INTEGER_RANGES; detected {(profile.get('run_config') or {}).get('RUN_INTEGER_RANGES')}")


def save_intervals(profile: dict) -> dict:
    """We return the probed storage SAVE_INTERVALS with integer save modes, where None means the mode archives nothing."""
    raw = (profile.get("storage") or {}).get("SAVE_INTERVALS")
    if not raw:
        raise ValueError(f"profile of {profile.get('base_root')} has no storage SAVE_INTERVALS")
    return {int(mode): (None if interval is None else int(interval)) for mode, interval in raw.items()}


def storage_choice(result: dict) -> str:
    """We return the first storage folder name the base's own guard accepted, refusing when it accepted none."""
    accepted = [name for name in result.get("candidates", []) if (result.get("results") or {}).get(name, {}).get("accepted")]
    if not accepted:
        raise ValueError(f"the base storage guard accepted none of {result.get('candidates')}: {result.get('results')}")
    return accepted[0]


def output_map(metrics_dir, require=()) -> dict:
    """We locate a run's files through its own manifest and status, then the same basename in this run directory for a moved attempt, then the one child folder holding both stream files, and record how each was found."""
    metrics = Path(metrics_dir)
    run_dir = metrics.parent
    out: dict = {"metrics": metrics, "run_dir": run_dir, "found": {}, "missing": [], "notes": [], "frames": None, "transitions": None, "run_id": None, "manifest_run_id": None}
    names = ("status", "manifest", "telemetry", "episodes", "gate", "capture_stream", "image_root")
    for name in names:
        out[name] = None
    if not metrics.is_dir():
        out["missing"] = list(names)
        out["notes"].append(f"metrics directory {metrics} is absent")
        return _require_outputs(out, require)
    status_doc, manifest_doc = None, None
    for name, filename in (("status", STATUS_FILE), ("manifest", MANIFEST_FILE)):
        path = metrics / filename
        doc = _read_json(path)
        if doc is None:
            out["found"][name] = "missing"
            out["notes"].append(f"{filename} absent or unreadable under {metrics}")
        else:
            out[name] = path
            out["found"][name] = "anchor"
            status_doc, manifest_doc = (doc, manifest_doc) if name == "status" else (status_doc, doc)
    out["run_id"] = (status_doc or {}).get(STATUS_RUN_ID_KEY)
    out["manifest_run_id"] = _get_path(manifest_doc or {}, MANIFEST_FIELDS["run_id"], None)
    for name, key in MANIFEST_PATH_KEYS.items():
        recorded = (manifest_doc or {}).get(key)
        out[name], out["found"][name] = _locate(recorded, metrics, run_dir, "file", out["notes"], key)
    capture_runtime = _get_path(manifest_doc or {}, CAPTURE_RUNTIME_PATH, None)
    capture_enabled = _get_path(manifest_doc or {}, MANIFEST_FIELDS["capture_enabled"], None)
    if manifest_doc is not None and capture_runtime is None and capture_enabled is False:
        out["found"]["capture_stream"] = "capture_disabled"
        out["notes"].append(f"manifest {'.'.join(CAPTURE_RUNTIME_PATH)} is absent or null and {'.'.join(MANIFEST_FIELDS['capture_enabled'])} is false: the base ran this flight without capture")
    else:
        recorded = capture_runtime.get(CAPTURE_OUTPUT_KEY) if isinstance(capture_runtime, dict) else None
        path, how = _locate(recorded, metrics, run_dir, "dir", out["notes"], ".".join((*CAPTURE_RUNTIME_PATH, CAPTURE_OUTPUT_KEY)))
        if path is None:
            # O interface/group2/group2_capture.py:73 names it group2_capture_<hex12> and N :77 capture_<hex12>, so the scan matches the two stream files, never a name, and skips N capture_status.json by the is_dir filter
            streams = sorted(child for child in metrics.iterdir() if child.is_dir() and all((child / name).is_file() for name in (FRAMES_FILE, TRANSITIONS_FILE)))
            if len(streams) == 1:
                path, how = streams[0], "scan"
            elif len(streams) > 1:
                how = "ambiguous"
                out["notes"].append(f"{len(streams)} folders under {metrics} hold both {FRAMES_FILE} and {TRANSITIONS_FILE}: {[child.name for child in streams]}; expected one")
        out["capture_stream"], out["found"]["capture_stream"] = path, how
    recorded_roots = [(f"manifest.{CAPTURE_IMAGE_ROOT_KEY}", capture_runtime.get(CAPTURE_IMAGE_ROOT_KEY) if isinstance(capture_runtime, dict) else None), (f"status.{STATUS_IMAGE_ROOT_KEY}", (status_doc or {}).get(STATUS_IMAGE_ROOT_KEY))]
    image_root, image_how = None, "missing"
    for label, recorded in recorded_roots:
        image_root, image_how = _locate(recorded, metrics, run_dir, "dir", out["notes"], label, sibling=True)
        if image_root is not None:
            image_how = f"{image_how}:{label}"
            break
    if image_root is None:
        candidates = [run_dir / name for name in STORAGE_DIR_CANDIDATES if (run_dir / name).is_dir()]
        if len(candidates) == 1:
            image_root, image_how = candidates[0], "candidate"
    out["image_root"], out["found"]["image_root"] = image_root, image_how
    gate_runtime = _get_path(manifest_doc or {}, GATE_RUNTIME_PATH, None)
    if isinstance(gate_runtime, dict):
        # only a gated flight records its ledgers; they stay outside names, so a default flight's map is unchanged
        for name, key in GATE_LEDGER_KEYS.items():
            out[name], out["found"][name] = _locate(gate_runtime.get(key), metrics, run_dir, "file", out["notes"], ".".join((*GATE_RUNTIME_PATH, key)))
    if out["capture_stream"] is not None:
        out["frames"] = out["capture_stream"] / FRAMES_FILE
        out["transitions"] = out["capture_stream"] / TRANSITIONS_FILE
    out["missing"] = [name for name in names if out[name] is None]
    print(f"output_map metrics={metrics} run_id={out['run_id']} found={out['found']} missing={out['missing']} capture_stream={None if out['capture_stream'] is None else out['capture_stream'].name} image_root={out['image_root']}", flush=True)
    return _require_outputs(out, require)


def resolve_roles(header, roles: dict) -> dict[str, str]:
    """We map each role to the one header column among its aliases, refusing a missing role, an ambiguous match or a repeated column with detected and expected side by side."""
    columns = list(header)
    repeated = sorted({column for column in columns if columns.count(column) > 1})
    if repeated:
        raise ValueError(f"resolve_roles: header repeats {repeated}; detected {len(columns)} columns")
    present = set(columns)
    mapping, missing, ambiguous = {}, [], []
    for role, aliases in roles.items():
        hits = [alias for alias in aliases if alias in present]
        if not hits:
            missing.append((role, list(aliases)))
        elif len(hits) > 1:
            ambiguous.append((role, hits))
        else:
            mapping[role] = hits[0]
    if missing or ambiguous:
        raise ValueError(f"resolve_roles: missing roles {missing} and ambiguous roles {ambiguous}; detected header of {len(columns)} columns {columns}")
    return mapping


def header_sha256(header) -> str:
    """We digest a launcher header as canonical JSON of its column names in order."""
    return hashlib.sha256(json.dumps([str(column) for column in header], separators=(",", ":")).encode("utf-8")).hexdigest()


def control_ownership(manifest: dict, header, rows) -> dict:
    """We decide whether every telemetry row was flown automatically, applying the check only when the manifest shows the base attached manual controls."""
    manual = _get_path(manifest or {}, MANIFEST_FIELDS["manual_controls"], None)
    if manual is None:
        return {"status": CONTROL_NOT_RECORDED, "details": {"reason": f"manifest has no {'.'.join(MANIFEST_FIELDS['manual_controls'])}, so the base attached no manual controls", "rows": len(rows)}}
    columns = set(header)
    missing = [column for column in CONTROL_OWNERSHIP if column not in columns]
    if missing:
        return {"status": CONTROL_VIOLATED, "details": {"reason": "manual controls were attached but the telemetry lacks the ownership columns", "missing_columns": missing, "expected_columns": list(CONTROL_OWNERSHIP), "rows": len(rows)}}
    counts = {column: 0 for column in CONTROL_OWNERSHIP}
    # the episode and step a violation names come from the columns the key roles resolve to, under their role name or a launcher alias
    keys = {role: next((alias for alias in TELEMETRY_ROLES[role] if alias in columns), role) for role in ("episode_id", "step")}
    first = None
    for row in rows:
        for column, allowed in CONTROL_OWNERSHIP.items():
            value = str(row.get(column))
            if value not in allowed:
                counts[column] += 1
                if first is None:
                    first = {"episode_id": row.get(keys["episode_id"]), "step": row.get(keys["step"]), "column": column, "detected": value, "expected": list(allowed)}
    violating = {column: count for column, count in counts.items() if count}
    status = CONTROL_VIOLATED if violating else CONTROL_AUTOMATIC
    details = {"rows": len(rows), "violating_rows": violating, "first_violation": first, "manual_controls_active": manual.get("active") if isinstance(manual, dict) else None}
    print(f"control_ownership status={status} rows={len(rows)} violating={violating} first={first}", flush=True)
    return {"status": status, "details": details}


def session_state(metrics_dir) -> dict:
    """We read the session a flight is linked to, mirroring the base's own reader, and report linked false when the base keeps no session."""
    metrics = Path(metrics_dir)
    link_path = metrics / SESSION_LINK_FILE
    link = _read_json(link_path)
    if not link:
        return {"linked": False, "state": None, "directory": None, "session_file": None, "close_requested": False, "start_pending": False, "updated_at": None, "link": str(link_path)}
    recorded = Path(str(link.get(SESSION_LINK_KEY, "")))
    directory = recorded.resolve()
    # N interface/flight_session.py:29-31: every flight of a session is a sibling run directory, so the session sits beside the metrics folder's run folder
    if directory.parent != metrics.resolve().parent.parent or recorded.is_symlink():
        raise ValueError(f"session link {link_path} names {recorded}, outside {metrics.resolve().parent.parent}; expected a sibling run directory")
    state = _read_json(directory / SESSION_FILE) or {}
    pending = (directory / START_REQUEST_FILE).exists()
    return {
        "linked": True,
        "state": state.get(SESSION_STATE_KEY),
        "directory": str(directory),
        "session_file": str(directory / SESSION_FILE),
        "close_requested": (directory / CLOSE_SESSION_FILE).exists(),
        "start_pending": pending,
        "updated_at": state.get(SESSION_UPDATED_KEY),
        "link": str(link_path),
    }


def flight_done(metrics_dir) -> tuple[bool, str]:
    """We say the flight is done when status.json reaches a terminal state and, on a base that links a session, that session waits idle with no start pending."""
    metrics = Path(metrics_dir)
    status = _read_json(metrics / STATUS_FILE)
    state = (status or {}).get(STATUS_STATE_KEY)
    if state not in FLIGHT_TERMINAL_STATES:
        return False, f"status state {state!r} is not terminal {FLIGHT_TERMINAL_STATES}"
    session = session_state(metrics)
    if not session["linked"]:
        return True, f"status state {state!r} and no {SESSION_LINK_FILE}"
    if session["state"] != SESSION_IDLE_STATE or session["start_pending"]:
        return False, f"status state {state!r} but session state {session['state']!r} start_pending={session['start_pending']} close_requested={session['close_requested']}, expected {SESSION_IDLE_STATE!r} with no start pending"
    return True, f"status state {state!r} and session {session['directory']} {SESSION_IDLE_STATE} close_requested={session['close_requested']}"


def close_session(base_root, metrics_dir, env: dict, log_path) -> dict:
    """We ask the base to close the session of METRICS_DIR through its own close_session command, supervised on the R2P_SESSION_CLOSE_STALL_S stall window, and return the run record without raising on a refusal."""
    root = base_root if isinstance(base_root, BaseRoot) else base_root_from(base_root, SOURCE_KNOB)
    stall_s = knob_float("R2P_SESSION_CLOSE_STALL_S", 60.0)
    if stall_s <= 0:
        raise ValueError(f"R2P_SESSION_CLOSE_STALL_S={stall_s} must be positive")
    metrics = Path(metrics_dir)
    argv = [str(interpreter()), *PYTHON_FLAGS, "-m", LAUNCHER_MODULE, COMMAND_FLAG, SESSION_CLOSE_COMMAND, CONTROL_DIR_FLAG, str(metrics)]
    before = _session_snapshot(metrics)
    print(f"close_session start metrics={metrics} session_state={before.get('state')} close_requested={before.get('close_requested')} stall_window_s={stall_s} log={log_path}", flush=True)
    run = _supervised_run(argv, root.path, env, Path(log_path), stall_s, "close_session")
    after = _session_snapshot(metrics)
    # exit 0 alone says only that the base accepted the command; the latch file in the linked session says the close reached it
    if run["stalled"]:
        outcome = "unknown"
    elif run["exit_status"] != 0:
        outcome = "refused"
    else:
        outcome = "requested" if after.get("close_requested") is True else "unconfirmed"
    record = {**run, "command": SESSION_CLOSE_COMMAND, "control_dir": str(metrics), "outcome": outcome, "session_before": before, "session_after": after}
    print(f"close_session done metrics={metrics} outcome={outcome} exit_status={run['exit_status']} elapsed_s={run['elapsed_s']} close_requested_after={after.get('close_requested')}", flush=True)
    return record


def normalize_manifest(manifest: dict, arm_root, run_id: str, stream_name: str) -> dict:
    """We replace the arm root, run id, capture-stream folder name, the Kit cache base the arm recorded, any livestream port and a gated flight's perception stream with tokens and drop the volatile keys, so two arms of one pair compare equal exactly when their conditions match."""
    if not isinstance(run_id, str) or not run_id:
        raise ValueError(f"normalize_manifest for arm root {arm_root}: run_id detected {run_id!r}, expected the non-empty run id from the arm's status.json")
    root = Path(arm_root)
    roots = {str(root), str(root.resolve())}
    out_dir = _get_path(manifest, MANIFEST_FIELDS["arguments_out_dir"], None)
    if isinstance(out_dir, str) and Path(out_dir).parent.name == run_id:
        # the harness arm layout is <arm_root>/run/<run_id>/metrics, so the third ancestor of out_dir is the arm root the launcher recorded before any move
        roots.add(str(Path(out_dir).parent.parent.parent))
    replacements = [(value, NORMALIZE_TOKENS["arm_root"]) for value in sorted(roots, key=len, reverse=True) if value]
    portable_root = _get_path(manifest, MANIFEST_FIELDS["kit_portable_root"], None)
    if isinstance(portable_root, str) and len(Path(portable_root).parts) > KIT_PORTABLE_ROOT_LEVELS + 1:
        # a concurrent worker's Kit cache slot, a member's KIT_PORTABLE_ROOT and the base default all sit above isaac-sim-<version>/<scene source>, which stays compared
        cache_base = str(Path(portable_root).parents[KIT_PORTABLE_ROOT_LEVELS - 1])
        replacements.append((cache_base, NORMALIZE_TOKENS["kit_cache_base"]))
    replacements.append((run_id, NORMALIZE_TOKENS["run_id"]))
    if stream_name:
        replacements.append((stream_name, NORMALIZE_TOKENS["capture_stream"]))
    stable = manifest
    for path in VOLATILE_MANIFEST_KEYS:
        stable = _drop_path(stable, path)
    for path in GATE_STREAM_PATHS:
        # present only on a gated flight, whose two arms of the treatment read different streams by design
        stable = _set_present_path(stable, path, NORMALIZE_TOKENS["perception_stream"])
    return _tokenize(stable, replacements, ((STREAM_PORT_ARG, rf"\1={NORMALIZE_TOKENS['stream_port']}"),))


def provenance_maps(base_root) -> list[dict]:
    """We find every lock document in the base tree by shape, a JSON object with a root and a files list of path, sha256 and source, skipping tests and caches."""
    root = _root_path(base_root)
    maps = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in PROVENANCE_SKIP_DIRS)
        for name in sorted(filenames):
            if not name.endswith(".json"):
                continue
            path = Path(dirpath) / name
            raw = path.read_bytes()
            try:
                doc = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(doc, dict) or not all(key in doc for key in LOCK_DOCUMENT_KEYS) or not isinstance(doc["files"], list) or not isinstance(doc["root"], str):
                continue
            # N interface/group1/asset_lock.json lists external raw files with path and sha256 only; they are sources themselves
            if not doc["files"] or not all(isinstance(entry, dict) and all(key in entry for key in LOCK_ENTRY_KEYS[:2]) for entry in doc["files"]):
                continue
            entries = [entry for entry in doc["files"] if all(key in entry for key in LOCK_ENTRY_KEYS)]
            if not entries:
                continue
            files = {str(entry["path"]): {"sha256": entry["sha256"], "source": entry["source"], "source_sha256": entry.get("source_sha256", ""), "external": bool(entry.get("external", False))} for entry in entries}
            external = sorted(str(entry["path"]) for entry in doc["files"] if "source" not in entry)
            # an external entry carries its own sha256, which pins a raw file a published version composes in place
            external_sha = {str(entry["path"]): entry["sha256"] for entry in doc["files"] if "source" not in entry}
            maps.append({"document": path.relative_to(root).as_posix(), "path": path.as_posix(), "sha256": hashlib.sha256(raw).hexdigest(), "schema": doc.get("schema", ""), "root": doc["root"], "files": files, "external_files": external, "external_sha256": external_sha})
    print(f"provenance_maps base_root={root} documents={[entry['document'] for entry in maps]} entries={[len(entry['files']) for entry in maps]} external={[len(entry['external_files']) for entry in maps]}", flush=True)
    return maps


def published_version(path, maps: list[dict]) -> dict:
    """We follow source links through the lock documents from PATH to a published version directory holding PUBLICATION_MANIFEST.csv, recording every hop and whether that version is current."""
    start = Path(os.path.abspath(str(path)))
    record = {
        "start_path": start.as_posix(), "chain": [], "resolved_path": "", "version_path": "", "manifest_path": "", "manifest_sha256": "",
        "current_version_path": "", "resolved_is_current": "", "resolution_method": METHOD_UNRESOLVED, "resolution_note": "",
    }
    current = start
    visited = set()
    # every hop consumes one lock entry and visited stops a loop, so the entry count plus the final version lookup bounds the walk
    bound = sum(len(document["files"]) for document in maps) + 1
    for _hop in range(bound):
        if current.as_posix() in visited:
            record["resolution_note"] = f"source links loop back to {current}"
            break
        visited.add(current.as_posix())
        link = _lock_entry_for(current, maps)
        if link is not None:
            document, relative, entry = link
            record["chain"].append({"document": document["document"], "document_sha256": document["sha256"], "root": document["root"], "path": relative, "sha256": entry["sha256"], "source": entry["source"], "source_sha256": entry["source_sha256"]})
            current = Path(entry["source"])
            continue
        version_dir = next((candidate for candidate in (current, *current.parents) if (candidate / PUBLICATION_MANIFEST).is_file()), None)
        if version_dir is None:
            record["resolution_note"] = f"no lock document lists {current} and no ancestor holds {PUBLICATION_MANIFEST}"
            break
        manifest = version_dir / PUBLICATION_MANIFEST
        record.update({"resolved_path": current.as_posix(), "version_path": version_dir.as_posix(), "manifest_path": manifest.as_posix(), "resolution_method": METHOD_LOCK_CHAIN})
        with open(manifest, "rb") as fh:
            record["manifest_sha256"] = hashlib.file_digest(fh, "sha256").hexdigest()
        pointer = version_dir.parent.parent / CURRENT_POINTER
        if pointer.exists() or pointer.is_symlink():
            record["current_version_path"] = Path(os.path.realpath(pointer)).as_posix()
            record["resolved_is_current"] = record["current_version_path"] == Path(os.path.realpath(version_dir)).as_posix()
        record["resolution_note"] = f"{len(record['chain'])} lock hop(s) to the published version"
        break
    else:
        record["resolution_note"] = f"walk ended after {bound} step(s) and {len(record['chain'])} lock hop(s) at {current} without reaching {PUBLICATION_MANIFEST}"
    print(f"published_version start={start} hops={len(record['chain'])} method={record['resolution_method']} version_path={record['version_path'] or 'none'} manifest_sha256={record['manifest_sha256'][:16] or 'none'} is_current={record['resolved_is_current']}", flush=True)
    return record


def manifest_field(manifest: dict, name: str, default=None):
    """We read one named field of a run manifest through its key path, returning DEFAULT when the base did not write it."""
    if name not in MANIFEST_FIELDS:
        raise KeyError(f"manifest field {name!r} is not one of {sorted(MANIFEST_FIELDS)}")
    return _get_path(manifest or {}, MANIFEST_FIELDS[name], default)


def config_field(config: dict, name: str, default=None):
    """We read one named field of a resolved run config through the manifest table without its config prefix, returning DEFAULT when the base did not write it."""
    if name not in CONFIG_FIELDS:
        raise KeyError(f"config field {name!r} is not one of {list(CONFIG_FIELDS)}")
    return _get_path(config or {}, MANIFEST_FIELDS[name][1:], default)


def status_field(status: dict, name: str, default=None):
    """We read one named key of a run's status.json, returning DEFAULT when the base did not write it."""
    if name not in STATUS_FIELDS:
        raise KeyError(f"status field {name!r} is not one of {sorted(STATUS_FIELDS)}")
    if not isinstance(status, dict):
        return default
    return status.get(STATUS_FIELDS[name], default)


def episode_seed(launcher_seed: int, episode_id: int) -> int:
    """We return the seed the base resets episode EPISODE_ID with when no flight experiment is loaded."""
    return int(launcher_seed) + int(episode_id) - FIRST_EPISODE_ID


def archived_steps(max_steps: int, capture_every: int, interval) -> list[int]:
    """We list the control steps whose frame pair the base archives in one episode at archive INTERVAL, none when the save mode archives nothing."""
    if interval is None:
        return []
    # agent1.md section 4.2: capture runs at on_step_start for control steps 0 .. max_steps-1, so the step equal to max_steps never renders; an episode stopped at its coverage target passes its flown steps N and captures at 0 .. N-1
    return [step for step in range(0, int(max_steps), int(capture_every)) if step % int(interval) == 0]


def stop_on_target(dimensions) -> bool:
    """We tell whether a plan's DIMENSIONS record pins stop_on_coverage_target on; a record without the key, or no record, as in a plan built before the dimension existed, flies the whole step budget."""
    items = dimensions.get("items") if isinstance(dimensions, dict) else None
    entry = items.get(STOP_DIMENSION_KEY) if isinstance(items, dict) else None
    return isinstance(entry, dict) and entry.get("value") is True


def flown_steps(rows, max_steps: int, stop_on: bool) -> tuple[dict[int, int], list[str]]:
    """We return the control steps each episode row flew, keyed by episode id, with one named problem per row that departs from the stop rule: max_steps unless STOP_ON and the row ended at mission_success, then its own steps, which must lie in 1 .. max_steps-1 with a finite time to the coverage target no later than its duration; a row that breaks the rule is held to max_steps."""
    planned = int(max_steps)
    flown: dict[int, int] = {}
    problems: list[str] = []
    for row in rows or []:
        text = row.get("episode_id")
        try:
            episode = int(text)
        except (TypeError, ValueError):
            problems.append(f"episode row with episode_id {text!r}, expected an integer")
            continue
        if episode in flown:
            problems.append(f"episode {episode} has more than one episode row")
            continue
        flown[episode] = planned
        reason = row.get("termination_reason")
        if reason != STOP_END_REASON:
            continue
        if not stop_on:
            problems.append(f"episode {episode} ended {STOP_END_REASON} at steps {row.get('steps')!r} although the plan pins {STOP_DIMENSION_KEY} off, so the base stopped a flight the plan asked to fly its whole {planned} steps")
            continue
        try:
            steps = int(row.get("steps"))
        except (TypeError, ValueError):
            problems.append(f"episode {episode} ended {STOP_END_REASON} with steps {row.get('steps')!r}, expected an integer")
            continue
        duration, reached = _finite_or_nan(row.get("duration_s")), _finite_or_nan(row.get("time_to_coverage_target_s"))
        if not 1 <= steps < planned:
            problems.append(f"episode {episode} ended {STOP_END_REASON} at steps {steps}, expected 1 .. {planned - 1}: a target reached on the last step of the budget ends as timeout")
        elif not (math.isfinite(reached) and math.isfinite(duration)) or reached > duration:
            problems.append(f"episode {episode} ended {STOP_END_REASON} at steps {steps} with time_to_coverage_target_s {row.get('time_to_coverage_target_s')!r} and duration_s {row.get('duration_s')!r}, expected a finite time no later than the duration")
        else:
            flown[episode] = steps
    stopped = {episode: steps for episode, steps in flown.items() if steps != planned}
    print(f"flown_steps stop_on={stop_on} max_steps={planned} episodes={len(flown)} stopped={stopped} problems={len(problems)}", flush=True)
    return flown, problems


def _finite_or_nan(text) -> float:
    """We read one cell as a float, NaN when it is empty or unreadable, so a missing value is judged and never guessed."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def archived_step_dirs(storage_root) -> list[Path]:
    """We list every episode_*/step_* archive folder under STORAGE_ROOT, flat or under mode_N, skipping hidden folders such as the live cache, in episode then step order."""
    root = Path(storage_root)
    found: list[Path] = []
    if not root.is_dir():
        return found
    for dirpath, dirnames, _filenames in os.walk(root, followlinks=True):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(ARCHIVE_HIDDEN_PREFIX))
        here = Path(dirpath)
        if ARCHIVE_EPISODE_DIR.match(here.name):
            found.extend(here / d for d in dirnames if ARCHIVE_STEP_DIR.match(d))
    return sorted(found, key=lambda p: (p.parent.as_posix(), int(ARCHIVE_STEP_DIR.match(p.name).group(1))))


def harness_columns(header, roles: dict, reserved=()) -> dict[str, str]:
    """We map each launcher column to the name the harness tables carry it under: a role's alias under the role name, a column a RESERVED harness column already takes under LAUNCHER_COLUMN_PREFIX and any other as written, refusing a mapping that writes one name twice."""
    columns = list(header)
    resolved = resolve_roles(columns, roles)
    renames = {column: role for role, column in resolved.items() if column != role}
    taken = set(reserved)
    mapping = {}
    for column in columns:
        name = renames.get(column, column)
        mapping[column] = f"{LAUNCHER_COLUMN_PREFIX}{name}" if name in taken else name
    written = list(mapping.values())
    clashes = sorted({name for name in written if written.count(name) > 1} | (set(written) & taken))
    if clashes:
        raise ValueError(f"harness_columns: the launcher header of {len(columns)} columns writes {clashes} twice or onto the harness prefix {sorted(taken)} after renaming roles {renames} and prefixing reserved names with {LAUNCHER_COLUMN_PREFIX!r}; detected header {columns}")
    moved = {column: name for column, name in mapping.items() if column != name}
    if moved:
        print(f"harness_columns renamed={moved} columns={len(columns)}", flush=True)
    return mapping


def harness_header(header, roles: dict, reserved=()) -> list[str]:
    """We return the column names the harness tables carry a launcher HEADER under, in launcher order."""
    mapping = harness_columns(header, roles, reserved)
    return [mapping[column] for column in header]


def condition_capabilities(profile: dict) -> dict:
    """We read from a probe profile whether the base's run-config defaults carry the survey field, which survey mode they default to, which condition flags its parser offers and what each run-config dimension defaults to, the facts the plan base block records."""
    defaults = profile.get(RUN_CONFIG_DEFAULTS_SECTION)
    if not isinstance(defaults, dict) or not isinstance(defaults.get("fields"), list):
        raise ValueError(f"profile of {profile.get('base_root')} has no {RUN_CONFIG_DEFAULTS_SECTION} section with the run-config default fields; detected {defaults!r}; the probe reads them through {ROLES['run_config']['defaults_call']}() of the run_config role")
    flags = profile.get("flags") or {}
    offered = [name for _key, names, _kind, _neutral in CONDITION_FLAGS for name in names if name in flags]
    survey_offered = SURVEY_MODE_FIELD in defaults["fields"]
    return {
        "survey_mode_offered": survey_offered,
        "survey_mode_base_default": defaults.get(SURVEY_MODE_FIELD) if survey_offered else None,
        "condition_flags_offered": offered,
        "dimension_defaults": defaults.get("dimensions"),
    }


def resolve_conditions(capabilities: dict, survey_mode: str, values: dict, root) -> tuple[dict, dict[str, str]]:
    """We derive the survey pin and the condition flags every arm passes from the CAPABILITIES a base offers, passing each offered flag at its value, omitting a neutral one the base lacks, and returning the record with one named problem per item whose value the base at ROOT cannot fly."""
    problems: dict[str, str] = {}
    offered = set(capabilities["condition_flags_offered"])
    survey_offered = capabilities["survey_mode_offered"] is True
    if survey_offered:
        survey = {"value": survey_mode, "route": SURVEY_ROUTE_SET, "offered": True, "base_default": capabilities.get("survey_mode_base_default"), "edit": f"{SURVEY_MODE_FIELD}={json.dumps(survey_mode)}"}
    else:
        survey = {"value": survey_mode, "route": SURVEY_ROUTE_INHERENT, "offered": False, "base_default": None, "edit": None}
        if survey_mode != SURVEY_MODE_INHERENT:
            problems[SURVEY_MODE_FIELD] = f"R2P_SURVEY_MODE={survey_mode!r} needs the run-config field {SURVEY_MODE_FIELD!r}, which the base at {root} does not offer (its run-config defaults lack it), so that base flies the inherent {SURVEY_MODE_INHERENT!r} navigation only; set R2P_SURVEY_MODE={SURVEY_MODE_INHERENT} or plan against a base whose run config offers {SURVEY_MODE_FIELD}"
    flags = {}
    for key, names, kind, neutral in CONDITION_FLAGS:
        value = values.get(key, neutral)
        flag = (names[0] if value else names[-1]) if kind == "bool" else names[0]
        available = flag in offered
        passed = value is not None and available
        items = ([flag] if kind == "bool" else [flag, str(value)]) if passed else []
        flags[key] = {"value": value, "neutral": neutral, "flag": flag, "offered": available, "passed": passed, "argv": items}
        if value != neutral and not available:
            problems[key] = f"R2P_{key.upper()}={value!r} differs from the neutral {neutral!r} and needs the launcher flag {flag}, which the base at {root} does not offer; a neutral value is omitted on such a base, any other value is refused because the base would fly without it"
    record = {SURVEY_MODE_FIELD: survey, "flags": flags, "non_neutral": [key for key in CONDITION_KEYS if flags[key]["value"] != flags[key]["neutral"]]}
    return record, problems


def dimension_defaults(config) -> dict:
    """We read the value every CONFIG_DIMENSIONS path holds in a run-config document, the base's own defaults in the probe, as offered with its value or not offered."""
    out = {}
    for key, path, _neutral in CONFIG_DIMENSIONS:
        present, value = dimension_value(config, path)
        out[key] = {"offered": present, "value": value}
    return out


def dimension_value(config, path: str) -> tuple[bool, object]:
    """We read the dotted PATH of a resolved run-config document and say whether it is present, with its value or None."""
    value = _get_path(config if isinstance(config, dict) else {}, tuple(path.split(".")), _ABSENT)
    return (False, None) if value is _ABSENT else (True, value)


def resolve_dimensions(defaults, edits, root) -> tuple[dict, dict[str, str]]:
    """We derive the value every arm must fly for each CONFIG_DIMENSIONS field from the base DEFAULTS the probe read and the R2P_CONFIG_SET EDITS, the neutral pin unless an edit names that exact path, returning the record and one named problem per field the base at ROOT cannot fly as planned."""
    problems: dict[str, str] = {}
    if not isinstance(defaults, dict):
        raise ValueError(f"the base at {root} reports no run-config dimension defaults, detected {defaults!r}; the probe reads them from {ROLES['run_config']['defaults_call']}() of the run_config role")
    by_field = {str(field): value for field, value in (edits or [])}
    items = {}
    for key, path, neutral in CONFIG_DIMENSIONS:
        found = defaults.get(key) or {}
        offered = found.get("offered") is True
        parents = sorted(field for field in by_field if path.startswith(f"{field}."))
        edited = path in by_field
        value = by_field[path] if edited else neutral
        items[key] = {"path": path, "neutral": neutral, "value": value, "source": DIMENSION_SOURCE_CONFIG_SET if edited else DIMENSION_SOURCE_NEUTRAL, "offered": offered, "base_default": found.get("value") if offered else None}
        if parents:
            problems[key] = f"R2P_CONFIG_SET edits {parents}, which replaces the section holding {path}; edit {path} itself so the plan can hold the resolved config to the value asked for"
        elif edited and not offered:
            problems[key] = f"R2P_CONFIG_SET edits {path}={value!r}, a field the run config of the base at {root} does not offer, so that base flies its inherent neutral behaviour only"
        elif offered and not edited and found.get("value") != neutral:
            problems[key] = f"the base at {root} defaults {path} to {found.get('value')!r}, detected against the neutral {neutral!r} the harness pins; ask for that value through R2P_CONFIG_SET='{path}={json.dumps(found.get('value'))}' so the scenario names it, or restore the base default"
    record = {"items": items, "non_neutral": [key for key in DIMENSION_KEYS if items[key]["value"] != items[key]["neutral"]]}
    return record, problems


def dimension_findings(profile: dict, settings: dict) -> list[Finding]:
    """We check every CONFIG_DIMENSIONS field the scenario SETTINGS plan against the base defaults the profile shows, one finding each: pass when the base flies the planned value, absent for a field the base lacks while neutral, fail otherwise."""
    defaults = (profile.get(RUN_CONFIG_DEFAULTS_SECTION) or {}).get("dimensions")
    edits = settings.get("config_set") or []
    try:
        record, problems = resolve_dimensions(defaults, edits, profile.get("base_root"))
    except ValueError as exc:
        return [Finding("dimension", "fail", str(exc), f"the {RUN_CONFIG_DEFAULTS_SECTION}.dimensions profile section", "base_probe run_config_defaults")]
    findings = []
    for key, entry in record["items"].items():
        status = "fail" if key in problems else ("pass" if entry["offered"] else "absent")
        detected = {name: entry[name] for name in ("value", "source", "offered", "base_default")}
        findings.append(Finding(f"dimension:{key}", status, detected, f"{entry['path']} at the neutral {entry['neutral']!r} or at an R2P_CONFIG_SET edit of that path", problems.get(key) or "base.CONFIG_DIMENSIONS"))
    return findings


def dimension_checks(manifest: dict, dimensions: dict) -> dict:
    """We hold the CONFIG_DIMENSIONS fields a run manifest records under its resolved config to the planned DIMENSIONS, matched or differs for a recorded value, missing for an offered field the manifest lacks, and, for a field the base does not offer and did not write, the planned value against the neutral the base flew as its inherent behaviour (rule DIMENSION_RULE_INHERENT)."""
    checks = {}
    for key, entry in dimensions["items"].items():
        path = (MANIFEST_CONFIG_KEY, *entry["path"].split("."))
        detected = _get_path(manifest or {}, path, _ABSENT)
        if detected is _ABSENT and entry["offered"] is not True:
            # a base without the field, or a manifest written before it existed, flew the neutral value; only a plan asking for another value differs
            status = CONDITION_MATCHED if entry["value"] == entry["neutral"] else CONDITION_DIFFERS
            checks[key] = {"field": ".".join(path), "planned": entry["value"], "detected": None, "rule": DIMENSION_RULE_INHERENT, "inherent": entry["neutral"], "passed": False, "status": status}
            continue
        checks[key] = _condition_verdict(entry["value"], detected, "equal", ".".join(path), entry["offered"] is True)
    return checks


def condition_argv(conditions: dict) -> list[str]:
    """We list the condition flag items a conditions record passes, in the order of CONDITION_FLAGS."""
    return [item for key in CONDITION_KEYS for item in conditions["flags"][key]["argv"]]


def condition_checks(manifest: dict, conditions: dict) -> dict:
    """We hold the survey mode and the mission condition fields a run manifest records to the planned CONDITIONS, giving per item the planned and detected values and matched, differs, missing when the arm passed the item but the manifest does not record it, or not_recorded when the arm did not pass it and the base wrote no such field."""
    checks = {}
    survey = conditions[SURVEY_MODE_FIELD]
    detected = _get_path(manifest or {}, MANIFEST_FIELDS["survey_mode"], _ABSENT)
    checks[SURVEY_MODE_FIELD] = _condition_verdict(survey["value"], detected, "equal", ".".join(MANIFEST_FIELDS["survey_mode"]), survey["route"] == SURVEY_ROUTE_SET)
    for key, (path, rule) in CONDITION_MISSION_CHECKS.items():
        entry = conditions["flags"][key]
        checks[key] = _condition_verdict(entry["value"], _get_path(manifest or {}, path, _ABSENT), rule, ".".join(path), entry["passed"] is True)
    return checks


def manifest_base_root(manifest: dict):
    """We read the base root a run manifest records through the launcher's --scene-usd default, returning None when the recorded path does not end in BASE_ROOT_ANCHOR."""
    recorded = manifest_field(manifest or {}, "arguments_scene_usd")
    if not isinstance(recorded, str) or not recorded.startswith("/"):
        return None
    parts = Path(recorded).parts
    if len(parts) <= len(BASE_ROOT_ANCHOR) or parts[-len(BASE_ROOT_ANCHOR):] != BASE_ROOT_ANCHOR:
        return None
    return Path(*parts[:-len(BASE_ROOT_ANCHOR)]).as_posix()


def base_relative(path, roots) -> tuple[str | None, str | None]:
    """We return PATH relative to the first of ROOTS it lies under, as written or with symlinks resolved on either side, with the root that matched, or None twice."""
    if not isinstance(path, str) or not path:
        return None, None
    candidates = (Path(path), Path(os.path.realpath(path)))
    for root in roots:
        if not root:
            continue
        for top in (Path(str(root)), Path(os.path.realpath(str(root)))):
            for candidate in candidates:
                try:
                    relative = candidate.relative_to(top)
                except ValueError:
                    continue
                if relative.parts:
                    return relative.as_posix(), str(root)
    return None, None


def path_suffix_matches(path, relative) -> bool:
    """We say whether PATH ends with every component of the base-relative path RELATIVE."""
    if not isinstance(path, str) or not path or not relative:
        return False
    tail = Path(relative).parts
    return Path(path).parts[-len(tail):] == tail


def _tree_entries(digest, label: str) -> dict:
    """We return the per-file entry map of a tree_digest result, refusing a summary or any other shape with the keys detected and the key expected."""
    entries = digest.get(TREE_ENTRIES_KEY) if isinstance(digest, dict) else None
    if not isinstance(entries, dict):
        detected = sorted(digest) if isinstance(digest, dict) else type(digest).__name__
        raise ValueError(f"tree_diff: the {label} digest has no {TREE_ENTRIES_KEY!r} mapping; detected keys {detected}, expected a tree_digest result whose {TREE_ENTRIES_KEY!r} maps each relative path to its sha256; a summary such as sha256 and files, or tree_sha256 and tree_files, cannot name the differing paths, so the plan must keep the entries or a sidecar of them")
    return entries


def _condition_verdict(planned, detected, rule: str, field: str, passed: bool) -> dict:
    """We judge one recorded condition field against its planned value: equal for a value, present for a switch whose record exists exactly when it is on, and an absent field as missing when the arm PASSED the item, since a base that took the flag or edit must record what it flew."""
    if detected is _ABSENT:
        return {"field": field, "planned": planned, "detected": None, "rule": rule, "passed": passed, "status": CONDITION_MISSING if passed else CONDITION_NOT_RECORDED}
    if rule == "present":
        matched = (detected is not None) == bool(planned)
        shown = None if detected is None else "present"
    else:
        matched = detected == planned
        shown = detected
    return {"field": field, "planned": planned, "detected": shown, "rule": rule, "passed": passed, "status": CONDITION_MATCHED if matched else CONDITION_DIFFERS}


def _optional_status(role: str, failed_imports: dict) -> str:
    """We grade a missing optional capability as absent, or as fail when its module exists but broke on import."""
    return "fail" if role in failed_imports else "absent"


def _role_findings(header, roles: dict, label: str, schema_version) -> list[Finding]:
    """We turn role resolution against a probed column list into one finding per role."""
    present = set(header)
    findings = []
    for role, aliases in roles.items():
        hits = [alias for alias in aliases if alias in present]
        status = "pass" if len(hits) == 1 else "fail"
        findings.append(Finding(f"{label}:{role}", status, hits, list(aliases), f"{schema_version} with {len(header)} columns"))
    return findings


def _session_snapshot(metrics: Path) -> dict:
    """We read the session state for a close record, keeping a link the base would refuse as an error entry instead of raising."""
    try:
        return session_state(metrics)
    except ValueError as exc:
        return {"linked": True, "state": None, "close_requested": None, "error": str(exc)}


def _require_outputs(out: dict, require) -> dict:
    """We refuse an output map that lacks any REQUIRED entry, naming what was found and the notes."""
    missing = [name for name in require if out.get(name) is None]
    if missing:
        raise FileNotFoundError(f"output_map: {out['metrics']} lacks {missing}; found {out['found']}; notes {out['notes']}")
    return out


def _locate(recorded, metrics: Path, run_dir: Path, kind: str, notes: list, label: str, sibling: bool = False):
    """We take a recorded path when it exists inside this run directory, else the same basename here for a moved or copied attempt, returning the path and how it was found."""
    check = Path.is_file if kind == "file" else Path.is_dir
    if not recorded:
        return None, "missing"
    given = Path(str(recorded))
    local = (run_dir if sibling else metrics) / given.name
    inside = _within(given, run_dir)
    if check(given) and inside:
        return given, "manifest"
    if check(local):
        if check(given):
            notes.append(f"{label} names {given}, outside this run directory {run_dir}; using {local}")
        return local, "basename"
    if check(given):
        notes.append(f"{label} names {given}, outside this run directory {run_dir}, and {local} is absent; using the recorded path")
        return given, "manifest_outside"
    notes.append(f"{label} names {given}, which is absent" + ("" if local == given else f", and {local} is absent"))
    return None, "missing"


def _within(path: Path, root: Path) -> bool:
    """We say whether PATH lies under ROOT as given or as resolved."""
    for candidate_root in {root, root.resolve()}:
        for candidate in {path, path.resolve()}:
            if candidate == candidate_root or candidate_root in candidate.parents:
                return True
    return False


def _lock_entry_for(path: Path, maps: list[dict]):
    """We return the lock document, relative path and entry that list PATH under their root, trying the path as given and as resolved."""
    for document in maps:
        root = Path(document["root"])
        for candidate in (path, path.resolve()):
            for candidate_root in (root, root.resolve()):
                try:
                    relative = candidate.relative_to(candidate_root).as_posix()
                except ValueError:
                    continue
                entry = document["files"].get(relative)
                if entry is not None:
                    return document, relative, entry
    return None


def _tokenize(value, replacements, patterns=()):
    """We apply the token replacements, then the regular-expression PATTERNS, to every string and key of a JSON value."""
    if isinstance(value, dict):
        return {_tokenize(key, replacements, patterns): _tokenize(item, replacements, patterns) for key, item in value.items()}
    if isinstance(value, list):
        return [_tokenize(item, replacements, patterns) for item in value]
    if isinstance(value, str):
        for old, new in replacements:
            value = value.replace(old, new)
        for pattern, new in patterns:
            value = pattern.sub(new, value)
        return value
    return value


def _drop_path(doc: dict, path) -> dict:
    """We return DOC without the value at key PATH, copying only the dicts along the path, and DOC itself when the path is absent."""
    if not isinstance(doc, dict) or not path or path[0] not in doc:
        return doc
    out = dict(doc)
    if len(path) == 1:
        out.pop(path[0])
    else:
        out[path[0]] = _drop_path(doc[path[0]], path[1:])
    return out


def _set_present_path(doc: dict, path, value) -> dict:
    """We return DOC with the value at key PATH replaced by VALUE, copying only the dicts along the path, and DOC itself when the path is absent."""
    if not isinstance(doc, dict) or not path or path[0] not in doc:
        return doc
    out = dict(doc)
    out[path[0]] = value if len(path) == 1 else _set_present_path(doc[path[0]], path[1:], value)
    return out


def _get_path(doc, path, default):
    """We walk a key path through nested dicts, returning DEFAULT when any key is absent."""
    current = doc
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _read_json(path: Path):
    """We read a JSON file, returning None when it is absent or not yet complete on disk."""
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _root_path(base_root) -> Path:
    """We accept a BaseRoot or a path and return the path."""
    return base_root.path if isinstance(base_root, BaseRoot) else Path(base_root)


def poll_interval_s() -> float:
    """We read the supervision poll interval every harness wait loop shares and refuse a value that is not positive."""
    value = knob_float(POLL_KNOB, POLL_DEFAULT_S)
    if value <= 0:
        raise ValueError(f"{POLL_KNOB}={value} must be positive; documented default {POLL_DEFAULT_S}")
    return value


def progress_print_interval_s() -> float:
    """We read how often a supervision loop prints its progress line and refuse a negative value; zero prints at every poll."""
    value = knob_float(PROGRESS_PRINT_KNOB, PROGRESS_PRINT_DEFAULT_S)
    if value < 0:
        raise ValueError(f"{PROGRESS_PRINT_KNOB}={value} must be non-negative; documented default {PROGRESS_PRINT_DEFAULT_S}")
    return value


def _supervised_run(argv, cwd, env: dict, log_path: Path, stall_s: float, label: str) -> dict:
    """We run one short base process with its output echoed and logged, and after STALL_S without a new output byte we probe its liveness and end its process group."""
    poll_s = poll_interval_s()
    print_s = progress_print_interval_s()
    printed = None
    grace_s = knob_float("R2P_KILL_GRACE_S", 60.0)
    tail_lines = knob_int("R2P_LOG_TAIL_LINES", 20)
    if grace_s < 0 or tail_lines < 1:
        raise ValueError(f"R2P_KILL_GRACE_S={grace_s} must be non-negative and R2P_LOG_TAIL_LINES={tail_lines} at least 1")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started, started_mono = _utc_now(), time.monotonic()
    state = {"last": started_mono, "bytes": 0, "lines": 0, "tail": collections.deque(maxlen=tail_lines)}
    print(f"{label} launch argv={[str(item) for item in argv]} cwd={cwd} log={log_path} stall_window_s={stall_s} poll_s={poll_s} progress_print_s={print_s}", flush=True)
    stalled, liveness, signals = False, None, []
    with open(log_path, "ab") as log:
        proc = subprocess.Popen([str(item) for item in argv], cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        reader = threading.Thread(target=_pump_output, args=(proc, log, state, label), daemon=True)
        reader.start()
        while True:
            try:
                proc.wait(timeout=min(poll_s, stall_s))
                break
            except subprocess.TimeoutExpired:
                pass
            now = time.monotonic()
            idle_s = now - state["last"]
            if printed is None or now - printed >= print_s or idle_s > stall_s:
                print(f"{label} progress pid={proc.pid} elapsed_s={now - started_mono:.1f} output_lines={state['lines']} output_bytes={state['bytes']} idle_s={idle_s:.1f} stall_window_s={stall_s}", flush=True)
                printed = now
            if idle_s > stall_s:
                liveness = _process_liveness(proc.pid, idle_s, log_path)
                print(f"{label} liveness pid={proc.pid} alive={proc.poll() is None} state={liveness['state']} cpu_s={liveness['cpu_s']} idle_s={idle_s:.1f} stall_window_s={stall_s} log_bytes={liveness['log_bytes']}", flush=True)
                if proc.poll() is None:
                    stalled = True
                    signals = _end_group(proc, grace_s, label)
                break
        reader.join(timeout=grace_s)
        if reader.is_alive():
            print(f"{label} notice output pipe still held open after exit by a descendant of pid {proc.pid}; tail may be incomplete", flush=True)
    elapsed = round(time.monotonic() - started_mono, 3)
    result = {
        "label": label, "argv": [str(item) for item in argv], "cwd": str(cwd), "log": str(log_path), "pid": proc.pid,
        "exit_status": proc.returncode, "started_utc": started, "ended_utc": _utc_now(), "elapsed_s": elapsed,
        "stall_window_s": stall_s, "poll_s": poll_s, "stalled": stalled, "liveness": liveness, "signals": signals,
        "output_bytes": state["bytes"], "output_lines": state["lines"], "output_tail": list(state["tail"]),
    }
    print(f"{label} finished pid={proc.pid} exit_status={proc.returncode} stalled={stalled} elapsed_s={elapsed} output_lines={state['lines']}", flush=True)
    return result


def _pump_output(proc: subprocess.Popen, log, state: dict, label: str) -> None:
    """We copy each output line of PROC to the log and our own output, stamping the last time a byte arrived."""
    for raw in iter(proc.stdout.readline, b""):
        log.write(raw)
        log.flush()
        text = raw.decode("utf-8", errors="replace").rstrip("\n").replace("\t", " ")
        state["last"] = time.monotonic()
        state["bytes"] += len(raw)
        state["lines"] += 1
        state["tail"].append(text)
        print(f"{label} output {text}", flush=True)
    proc.stdout.close()


def _process_liveness(pid: int, idle_s: float, log_path: Path) -> dict:
    """We read the process state and CPU seconds from /proc and the log size before any termination."""
    stat_path = Path("/proc") / str(pid) / "stat"
    state, cpu_s = None, None
    try:
        text = stat_path.read_text(encoding="utf-8", errors="replace")
        fields = text.rpartition(")")[2].split()
        state = fields[0]
        cpu_s = round((int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK"), 2)
    except (OSError, IndexError, ValueError):
        pass
    return {"pid": pid, "state": state, "cpu_s": cpu_s, "idle_s": round(idle_s, 1), "log_bytes": log_path.stat().st_size if log_path.exists() else None, "probed_utc": _utc_now()}


def _end_group(proc: subprocess.Popen, grace_s: float, label: str) -> list[str]:
    """We send SIGTERM to the process group, wait the grace knob, then SIGKILL whatever remains."""
    sent = []
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if proc.poll() is not None:
            break
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        sent.append(sig.name)
        print(f"{label} terminate pid={proc.pid} signal={sig.name} grace_s={grace_s}", flush=True)
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            continue
    if proc.poll() is None:
        # a process that outlives SIGKILL and the grace window sits in uninterruptible sleep, so we record its liveness and leave the outcome unknown instead of waiting without a bound
        stat = _process_liveness(proc.pid, 0.0, Path(os.devnull))
        sent.append("unreaped")
        print(f"{label} notice pid={proc.pid} still present after {sent} and grace_s={grace_s}: state={stat['state']} cpu_s={stat['cpu_s']}; outcome unknown, not waited on further", flush=True)
    return sent


def _utc_now() -> str:
    """We stamp UTC in the form the plan uses."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
