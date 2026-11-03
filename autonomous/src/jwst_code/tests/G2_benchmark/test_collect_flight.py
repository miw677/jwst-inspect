"""The collection wrapper: request checks, region flow, flight command, stop, watchdogs, checks and publication."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from autonomous.behavior_cloning.p5_region_checks import RegionFlow, validate_region_flow
from autonomous.evaluation.artifact_io import atomic_json, read_json
from G2_benchmark.capture import collect_flight
from G2_benchmark.capture.collect_flight import (
    capture_flow, child_environment, collection_plan, flight_command, run_collection, step_estimate,
)
from G2_benchmark.capture.source_index import file_sha256, load_source
from tests.G2_benchmark.capture_fixtures import CAPTURE_RUN_ID, write_flight


RUN_ID = "seed1013_L0"
PACKAGE = Path(collect_flight.__file__).resolve().parents[2]
# The real Linux-only cache reservation and git/file provenance, kept before the autouse fixture replaces them.
HOLD_KIT_CACHE, PACKAGE_REVISION = collect_flight._hold_kit_cache, collect_flight._package_revision


class CacheSlots:
    """Stand-in for the abstract-socket reservation: one holder per Kit cache slot."""

    def __init__(self):
        self.held = set()

    def hold(self, slot):
        if slot in self.held:
            raise RuntimeError(f"Kit cache slot {slot} is held by another collection flight")
        self.held.add(slot)
        return SimpleNamespace(close=lambda: self.held.discard(slot))


@pytest.fixture(autouse=True)
def cache_slots(monkeypatch):
    """No polling delay, no git call, in-process cache slots; a Slurm GPU job by environment."""
    slots = CacheSlots()
    monkeypatch.setattr(collect_flight, "POLL_SECONDS", 0)
    monkeypatch.setattr(collect_flight, "_package_revision", lambda: {"git_head": "test"})
    monkeypatch.setattr(collect_flight, "_hold_kit_cache", slots.hold)
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "interactive")
    return slots


def _plan(tmp_path, *arguments):
    parsed = SimpleNamespace(run_id=RUN_ID, seed=1013, regions=None, total=False, max_steps=16000,
                             kit_cache_slot="default", captures_root=tmp_path / "captures", source_export=True)
    for name, value in zip(arguments[::2], arguments[1::2]):
        setattr(parsed, name, value)
    return collection_plan(parsed)


# ========================================================================================================
# REQUEST: REGION FLOW, BUDGET AND REFUSALS
# ========================================================================================================
def test_three_region_flow_sends_each_region_after_the_previous_completion_hover():
    flow = capture_flow(RUN_ID, ["mli", "solar_array", "mirror"])
    assert validate_region_flow(flow) == flow and set(flow) == {"schema", "name", "initial_regions", "stages"}
    assert flow["initial_regions"] == ["mli"]
    driven, sent = RegionFlow(flow), []
    task, step = 1, 0
    for _ in range(3):
        driven.observe({"step": step + 9, "hover_completed_event": True})
        command = driven.next_command(step + 10, {"phase": "hover", "inspection_task_status": "completed",
                                                  "inspection_task_id": task})
        if command is None:
            break
        sent.append(command[1]["regions"])
        driven.acknowledge(step + 11, True)
        task += 1
        assert driven.next_command(step + 12, {"phase": "inspect", "inspection_task_status": "active",
                                               "inspection_task_id": task}) is None
        step += 100
    assert sent == [["solar_array"], ["mirror"]]
    assert driven.done and driven.receipt()["done"] is True


def test_step_estimate_uses_the_larger_figure_and_adds_hovers():
    assert step_estimate(["mirror"]) == 779 + 500
    assert step_estimate(["solar_array", "mirror", "mli"]) == 3709 + 779 + 7870 + 2 * 60 + 500
    assert step_estimate(["bus", "antenna", "sensor"]) == 5430 + 4353 + 3380 + 2 * 60 + 500
    assert set(collect_flight.REGION_STEPS) == set(collect_flight.SEGMENT_REGIONS)


@pytest.mark.parametrize("regions,problem", [
    (["mirror", "hull"], "distinct regions"), (["mirror", "mirror"], "distinct regions"),
    (["mirror", "bus", "sensor", "antenna"], "distinct regions"), (["mli", "structure", "bus"], "more than"),
])
def test_bad_region_requests_are_refused_before_anything_exists(tmp_path, regions, problem):
    with pytest.raises(ValueError, match=problem):
        _plan(tmp_path, "regions", regions)
    with pytest.raises(SystemExit) as stopped:
        collect_flight.main(["--run-id", RUN_ID, "--seed", "1", "--kit-cache-slot", "0", "--dry-run",
                             "--captures-root", str(tmp_path / "captures"), "--regions", *regions])
    assert stopped.value.code == 2 and not (tmp_path / "captures").exists()


def test_existing_run_and_unsafe_run_ids_are_refused(tmp_path):
    (tmp_path / "captures/raw" / RUN_ID).mkdir(parents=True)
    with pytest.raises(ValueError, match="already exists"):
        _plan(tmp_path, "regions", ["mirror"])
    with pytest.raises(ValueError, match="--run-id"):
        _plan(tmp_path, "run_id", "../escape", "regions", ["mirror"])


def test_only_a_total_flight_may_fly_without_the_export(tmp_path):
    """A stale SOURCE_EXPORT=0 must not turn a region flight into an unpublished pass."""
    with pytest.raises(ValueError, match="A/B check of --total"):
        _plan(tmp_path, "regions", ["mirror"], "source_export", False)
    with pytest.raises(SystemExit) as stopped:
        collect_flight.main(["--run-id", RUN_ID, "--seed", "50", "--kit-cache-slot", "1", "--dry-run",
                             "--regions", "mirror", "--no-source-export"])
    assert stopped.value.code == 2
    assert _plan(tmp_path, "total", True, "source_export", False)["source_export"] is False


# ========================================================================================================
# FLIGHT COMMAND AND ENVIRONMENT
# ========================================================================================================
def test_region_command_carries_every_collection_flag_and_the_leased_ports(tmp_path):
    plan = _plan(tmp_path, "regions", ["solar_array", "mirror"])
    command = flight_command(plan, "100.64.0.7", 49105, 48003)
    text = " ".join(command)
    for flag in ("--controller scripted", "--scene-source group1", "--group1-scene-mode jwst",
                 "--inspection-mode segment_total_nbv", "--segment-regions solar_array",
                 "--segment-coverage-target 0.95", "--region-history", "--episodes 1", "--seed 1013",
                 "--max-steps 16000", "--continuous", "--device cpu", "--viz kit", "--livestream 2",
                 "--group2-option B", "--capture", "--capture-archive", "--group2-capture-every 50",
                 "--group2-resolution 2464 2056", "--group2-pt-spp 128", f"--run-id {RUN_ID}", "--no-u2-handoff",
                 "--exit-after-flight"):
        assert flag in text, flag
    for flag, path in (("--out-dir", "metrics"), ("--group2-storage-root", "captures"),
                       ("--group2-source-export", "source_export")):
        assert command[command.index(flag) + 1] == str(plan["paths"]["run"] / path)
    assert "--group2-factory-root" not in command and "--run-config" not in command
    kit_args = command[command.index("--kit_args") + 1]
    assert kit_args.split() == [f"--/exts/omni.kit.livestream.app/primaryStream/{name}" for name in (
        "publicIp=100.64.0.7", "signalPort=49105", "streamPort=48003")]
    assert command[command.index("-m") + 1] == "launchers.run_autonomous"


def test_total_and_ab_commands_have_no_flow_and_the_export_is_switchable(tmp_path):
    plan = _plan(tmp_path, "total", True, "max_steps", 600, "source_export", False)
    command = flight_command(plan, "100.64.0.7", 1, 2)
    assert command[command.index("--inspection-mode") + 1] == "total_nbv" and "--segment-regions" not in command
    assert "--group2-source-export" not in command and "--exit-after-flight" in command
    assert command[command.index("--max-steps") + 1] == "600" and plan["flow"] is None
    assert plan["step_estimate"] is None
    assert "JWST_REGION_FLOW" not in child_environment({"JWST_REGION_FLOW": "/stray/flow.json"}, plan)


@pytest.mark.parametrize("slot,cache", [("default", None), (2, "g2_capture_2")])
def test_child_environment_drops_stray_hooks_and_sets_only_its_flow_and_cache(tmp_path, slot, cache):
    plan = _plan(tmp_path, "regions", ["mirror"], "kit_cache_slot", slot)
    stray = {"JWST_BC_CASE_REQUEST": "case.json", "JWST_REGION_FLOW": "/other/flow.json", "KEEP": "1",
             "GROUP2_MANUAL_STORAGE_ROOT": "/other", "KIT_PORTABLE_ROOT": "/stray/cache", "ENABLE_CAMERAS": "1",
             "HEADLESS": "1", "LIVESTREAM": "1", "XR": "1"}
    environment = child_environment(stray, plan)
    assert environment["JWST_REGION_FLOW"] == str(plan["paths"]["flow"]) and environment["KEEP"] == "1"
    assert not {"JWST_BC_CASE_REQUEST", "GROUP2_MANUAL_STORAGE_ROOT", "ENABLE_CAMERAS", "HEADLESS", "LIVESTREAM",
                "XR"} & set(environment)
    if cache is None:
        assert "KIT_PORTABLE_ROOT" not in environment
    else:
        assert environment["KIT_PORTABLE_ROOT"].replace("\\", "/").endswith(f".cache/jwst_inspect/{cache}")


def test_dry_run_prints_the_plan_and_creates_nothing(tmp_path, capsys):
    assert collect_flight.main(["--run-id", RUN_ID, "--seed", "1001", "--kit-cache-slot", "default", "--dry-run",
                                "--regions", "mirror", "--max-steps", "1500",
                                "--captures-root", str(tmp_path / "captures")]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["step_estimate"] == 1279 and "--exit-after-flight" in printed["argv"]
    assert not (tmp_path / "captures").exists()


def _launcher_arguments(command):
    """Parse a flight command as run_autonomous.main does, with stand-ins for the AppLauncher options it passes."""
    from launchers.run_autonomous import build_parser

    parser = build_parser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--viz", default="none")
    parser.add_argument("--livestream", type=int, default=-1)
    parser.add_argument("--kit_args", default="")
    return parser.parse_args(command[command.index("launchers.run_autonomous") + 1:])


@pytest.mark.parametrize("mode", ["regions", "total"])
def test_the_flight_command_resolves_to_a_launch_the_export_accepts(tmp_path, mode):
    """A renamed or dropped launcher flag would otherwise only show up natively, after Kit started."""
    from interface.run_config import apply_to_args
    from G2_benchmark.capture.flight_export import require_export_settings

    plan = (_plan(tmp_path, "regions", ["solar_array", "mirror"]) if mode == "regions" else
            _plan(tmp_path, "total", True, "max_steps", 600))
    args = _launcher_arguments(flight_command(plan, "100.64.0.7", 49105, 48003))
    config = apply_to_args(args)
    require_export_settings(args, config)
    assert config["stream"] is True and args.livestream == 2 and args.viz == "kit" and args.device == "cpu"
    assert {key: config["capture"][key] for key in ("enabled", "archive", "option", "cadence_steps", "pt_spp",
                                                     "resolution")} == {
        "enabled": True, "archive": True, "option": "optionB", "cadence_steps": 50, "pt_spp": 128,
        "resolution": [2464, 2056]}
    assert args.group2_factory_root == config["capture"]["factory_root"] != ""      # the default snapshot Factory
    assert (config["scene"], config["group1_scene_mode"], config["controller"]) == ("group1", "jwst", "scripted")
    assert (args.episodes, args.seed, args.max_steps) == (1, 1013, plan["max_steps"])
    assert config["continuous"] is True and config["region_history_enabled"] is True and config["u2_handoff"] is False
    assert (args.exit_after_flight, args.group2_source_export) == (True, str(plan["paths"]["export"]))
    assert (args.out_dir, args.group2_storage_root) == (str(plan["paths"]["metrics"]), str(plan["paths"]["captures"]))
    if mode == "regions":
        assert config["inspection_mode"] == "segment_total_nbv" and config["segment_regions"] == ["solar_array"]
        assert config["segment_coverage_target"] == 0.95
    else:
        assert config["inspection_mode"] == "total_nbv"


# ========================================================================================================
# THE SBATCH ENTRY POINT: ENVIRONMENT TO WRAPPER ARGUMENTS (real bash, fake srun)
# ========================================================================================================
def _bash():
    git = shutil.which("git")
    bundled = Path(git).parent.parent / "bin/bash.exe" if git else Path("missing")
    bash = str(bundled) if bundled.is_file() else shutil.which("bash")
    if not bash or "WindowsApps" in bash:
        pytest.skip("Bash is unavailable")
    return bash


def _submit(tmp_path, **settings):
    """Run capture_flight.sbatch with a fake srun; return (exit status, wrapper argv, stderr)."""
    project, lab, fake_bin = tmp_path / "project", tmp_path / "lab", tmp_path / "fake_bin"
    (project / "G2_benchmark/capture").mkdir(parents=True, exist_ok=True)
    (project / "G2_benchmark/capture/collect_flight.py").write_text("", encoding="utf-8")
    (lab / "env_isaaclab/bin").mkdir(parents=True, exist_ok=True)
    (lab / "env_isaaclab/bin/activate").write_text("", encoding="utf-8")
    fake_bin.mkdir(exist_ok=True)
    (fake_bin / "srun").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$G3_ARGV_LOG"\n',
                                   encoding="utf-8", newline="\n")
    log = tmp_path / "argv.txt"
    log.unlink(missing_ok=True)
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("SLURM_", "SBATCH_", "SRUN_")) and key not in (
                       "RUN_ID", "SEED", "REGIONS", "TOTAL", "MAX_STEPS", "CAPTURES_ROOT", "SOURCE_EXPORT",
                       "KIT_CACHE_SLOT")}
    environment.update(SLURM_JOB_ID="local-shell-test", SLURM_SUBMIT_DIR=project.as_posix(),
                       ISAACLAB_ROOT=lab.as_posix(), G3_FAKE_BIN=fake_bin.as_posix(), G3_ARGV_LOG=log.as_posix(),
                       G3_LAUNCHER=(PACKAGE / "G2_benchmark/sbatch/capture_flight.sbatch").as_posix(), **settings)
    prefix = ('for key in G3_FAKE_BIN G3_ARGV_LOG G3_LAUNCHER SLURM_SUBMIT_DIR ISAACLAB_ROOT; '
              'do export "$key=$(cygpath -u "${!key}")"; done; ') if os.name == "nt" else ""
    result = subprocess.run([_bash(), "-c", prefix + 'chmod +x "$G3_FAKE_BIN/srun"; '
                             'export PATH="$G3_FAKE_BIN:$PATH"; exec bash "$G3_LAUNCHER"'],
                            cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=60)
    argv = log.read_text(encoding="utf-8").splitlines() if log.is_file() else None
    return result.returncode, argv, result.stderr


def test_the_sbatch_maps_its_settings_and_refuses_stale_or_mixed_modes(tmp_path):
    common = {"RUN_ID": "seed50_ab", "SEED": "50", "KIT_CACHE_SLOT": "1"}
    code, argv, error = _submit(tmp_path, **common, TOTAL="1", MAX_STEPS="600", SOURCE_EXPORT="0")
    assert code == 0, error
    assert argv[argv.index("-m") + 1] == "G2_benchmark.capture.collect_flight"
    assert argv[argv.index("-m") + 2:] == ["--run-id", "seed50_ab", "--seed", "50", "--kit-cache-slot", "1",
                                           "--total", "--max-steps", "600", "--no-source-export"]
    code, argv, error = _submit(tmp_path, **common, REGIONS="bus antenna sensor")
    assert code == 0, error
    assert argv[argv.index("--regions"):] == ["--regions", "bus", "antenna", "sensor"]
    for settings in ({"REGIONS": "mirror", "TOTAL": "1"}, {}, {"REGIONS": "mirror", "SOURCE_EXPORT": "0"},
                     {"TOTAL": "1", "SOURCE_EXPORT": "no"}):
        code, argv, error = _submit(tmp_path, **common, **settings)
        assert code == 64 and argv is None, (settings, error)


# ========================================================================================================
# THE WATCHED FLIGHT: A SCRIPTED STAND-IN FOR THE ISAAC PROCESS
# ========================================================================================================
class Flight:
    """Stand-in child: each poll runs the next scripted action; an action returning an int exits with it.

    A wrapper that keeps polling after the script ran out (a missed stop or watchdog) fails instead of hanging.
    """

    def __init__(self, actions):
        self.actions, self.returncode, self.terminated, self.killed = list(actions), None, False, False

    def poll(self):
        if self.returncode is None:
            if not self.actions:
                self.returncode = 99
                raise AssertionError("the wrapper kept polling a flight whose script had ended")
            code = self.actions.pop(0)()
            if isinstance(code, int):
                self.returncode = code
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def terminate(self):
        self.terminated, self.returncode = True, -15

    def kill(self):
        self.killed, self.returncode = True, -9


class Lease:
    signal_port, media_port, closed = 49105, 48003, False

    def close(self):
        self.closed = True


def _fly(plan, actions, monkeypatch=None, requests=None):
    """Run the wrapper on a scripted flight; return (exit code, collection.json, launch, lease)."""
    launched, lease = {}, Lease()
    if requests is not None:
        original = collect_flight.FlightControl.request
        monkeypatch.setattr(collect_flight.FlightControl, "request", staticmethod(
            lambda root, command, **values: requests.append(command) or original(root, command, **values)))

    def popen(command, *, cwd, env, preexec_fn):
        launched.update(command=command, env=env, preexec_fn=preexec_fn)
        return Flight(actions)

    code = run_collection(plan, lease_factory=lambda: lease, host_resolver=lambda: "100.64.0.7", popen=popen)
    return code, read_json(plan["paths"]["collection"]), launched, lease


def _flown(plan, **options):
    """Action: the flight writes its metrics, archive and export, still running."""
    def action():
        write_flight(plan["captures_root"], plan["run_id"], state="running", export=plan["source_export"], **options)
    return action


def _status(plan, state):
    def action():
        status = read_json(plan["paths"]["metrics"] / "status.json")
        atomic_json(plan["paths"]["metrics"] / "status.json", {**status, "state": state})
    return action


def _receipt(plan, **receipt):
    return lambda: atomic_json(plan["paths"]["metrics"] / "region_flow_receipt.json",
                               {"flow": "g2_capture", "done": False, "failure": None, "commands": [], **receipt})


def _stop_then_exit(plan):
    """Action: the flight saw the Stop request, saved as stopped and exits 0."""
    def action():
        assert read_json(plan["paths"]["metrics"] / "control.json")["command"] == "stop"
        _status(plan, "stopped")()
        return 0
    return action


def test_flow_done_stops_once_then_the_checked_export_is_published(tmp_path, monkeypatch):
    plan = _plan(tmp_path, "regions", ["mirror"], "max_steps", 1500)
    requests = []
    code, record, launched, lease = _fly(plan, [_flown(plan), _receipt(plan, done=True), _stop_then_exit(plan)],
                                         monkeypatch, requests)
    source = plan["captures_root"] / "sources" / CAPTURE_RUN_ID
    assert code == 0 and requests == ["stop"] and lease.closed
    assert record["state"] == "published" and record["published"] == str(source)
    assert record["stop"]["reason"] == "region_flow_done" and record["exit_code"] == 0
    assert record["checks"]["counts"] == {"automatic_frames": 2, "archived_steps": 2, "pairs_csv_rows": 2,
                                          "source_rows": 2}
    assert record["checks"]["source"]["lighting_matches_l0"] is False
    assert record["checks"]["flight"]["termination_reason"] == "manual_stop"
    assert record["flow"]["done"] is True and record["stream"]["signal_port"] == 49105
    assert len(load_source(source)[1]) == 2 and not any((plan["paths"]["export"]).iterdir())
    assert read_json(plan["paths"]["flow"]) == plan["flow"]
    assert launched["env"]["JWST_REGION_FLOW"] == str(plan["paths"]["flow"])
    assert launched["preexec_fn"] is collect_flight._ignore_slurm_warning and record["signal"] is None


def test_the_wrapper_publishes_what_the_exporter_itself_wrote(tmp_path):
    """With pxr, write_flight exports through FlightSourceExport on a live stage, as the native hook does."""
    pytest.importorskip("pxr")
    plan = _plan(tmp_path, "regions", ["mirror"], "max_steps", 1500)
    code, record, _, _ = _fly(plan, [_flown(plan), _status(plan, "completed"), lambda: 0])
    manifest = load_source(plan["captures_root"] / "sources" / CAPTURE_RUN_ID)[0]
    assert code == 0 and record["state"] == "published" and record["checks"]["source"]["passed"]
    assert manifest["exporter"]["module"] == "G2_benchmark.capture.flight_export"
    assert manifest["render_settings"]["pathtracing_spp"] == 128 and manifest["material_variant_selections"]


def test_a_flow_driver_overwrite_of_control_json_gets_the_stop_again(tmp_path, monkeypatch):
    plan = _plan(tmp_path, "regions", ["mirror"], "max_steps", 1500)
    requests = []

    def overwrite():
        atomic_json(plan["paths"]["metrics"] / "control.json", {"command": "resume", "flight_request": {"id": "x"}})

    code, record, _, _ = _fly(plan, [_flown(plan), _receipt(plan, failure="no acknowledgement"), overwrite,
                                     _stop_then_exit(plan)], monkeypatch, requests)
    assert requests == ["stop", "stop"] and record["stop"]["reason"] == "region_flow_failed"
    assert code == 0 and record["state"] == "published"


def test_a_slurm_signal_only_latches_until_the_record_is_final_and_the_saved_flight_still_publishes(
        tmp_path, monkeypatch):
    """Before metrics/ exists the handler must not raise; during the checks it must not end the wrapper."""
    plan = _plan(tmp_path, "regions", ["mirror"], "max_steps", 1500)
    before, handlers = signal.getsignal(signal.SIGTERM), []

    def signal_during_startup():
        handlers.append(signal.getsignal(signal.SIGTERM))
        handlers[0](signal.SIGTERM, None)                                  # Isaac has not created metrics/ yet
        assert not plan["paths"]["metrics"].exists()

    checks = collect_flight.flight_checks

    def signal_during_checks(planned):
        handler = signal.getsignal(signal.SIGTERM)
        assert handler is handlers[0]
        handler(signal.SIGTERM, None)
        return checks(planned)

    monkeypatch.setattr(collect_flight, "flight_checks", signal_during_checks)
    code, record, _, _ = _fly(plan, [signal_during_startup, _flown(plan), _stop_then_exit(plan)])
    assert record["stop"]["reason"] == "signal SIGTERM" and code == 0 and record["state"] == "published"
    assert record["signal"] == "SIGTERM" and signal.getsignal(signal.SIGTERM) is before   # restored at the end


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="POSIX signals")
def test_isaac_starts_with_the_slurm_warning_ignored():
    # an inherited ignore may print as the bare number 1, so compare with SIG_IGN instead of its name
    shown = subprocess.run([sys.executable, "-c",
                            "import signal; print(signal.getsignal(signal.SIGUSR1) == signal.SIG_IGN)"],
                           preexec_fn=collect_flight._ignore_slurm_warning, capture_output=True, text=True, check=True)
    assert shown.stdout.strip() == "True"


def test_a_flow_failure_after_the_flight_left_running_is_not_recorded_as_a_stop(tmp_path, monkeypatch):
    """A flight that ran to its budget ends with an unfinished flow; the wrapper did not stop it."""
    plan = _plan(tmp_path, "regions", ["mirror"], "max_steps", 1500)
    requests = []
    code, record, _, _ = _fly(plan, [_flown(plan), _status(plan, "completed"),
                                     _receipt(plan, failure="The flight ended at flow stage done"), lambda: 0],
                              monkeypatch, requests)
    assert code == 0 and record["state"] == "published" and record["stop"] is None and requests == []
    assert record["flow"]["failure"] and not (plan["paths"]["metrics"] / "control.json").exists()


def test_a_failed_flight_publishes_nothing(tmp_path):
    plan = _plan(tmp_path, "regions", ["mirror"], "max_steps", 1500)
    code, record, _, _ = _fly(plan, [_flown(plan), lambda: 1])
    assert code == 1 and record["state"] == "failed" and record["exit_code"] == 1 and "checks" not in record
    assert not (plan["captures_root"] / "sources").exists() and (plan["paths"]["export"] / CAPTURE_RUN_ID).is_dir()


def test_a_flight_that_saved_no_frame_is_not_published(tmp_path):
    plan = _plan(tmp_path, "regions", ["mirror"], "max_steps", 1500)
    code, record, _, _ = _fly(plan, [_flown(plan, frames=0), _status(plan, "stopped"), lambda: 0])
    assert code == 1 and record["state"] == "failed"
    assert "no automatic frame was captured" in record["checks"]["failures"]
    assert not (plan["captures_root"] / "sources").exists()


def test_an_export_whose_index_check_fails_is_not_published(tmp_path):
    plan = _plan(tmp_path, "regions", ["mirror"], "max_steps", 1500)

    def lose_an_archived_image():
        next(plan["paths"]["captures"].glob("cadence_50/episode_*/step_00000050/rgb_pt.png")).unlink()
        _status(plan, "stopped")()
        return 0

    code, record, _, _ = _fly(plan, [_flown(plan), lose_an_archived_image])
    assert code == 1 and record["checks"]["source"]["checks"]["index"]["status"] == "failed"
    assert not (plan["captures_root"] / "sources").exists()


def test_a_manual_photo_row_does_not_change_the_automatic_frame_count(tmp_path):
    plan = _plan(tmp_path, "regions", ["mirror"], "max_steps", 1500)
    code, record, _, _ = _fly(plan, [_flown(plan, manual_photo=True), _status(plan, "completed"), lambda: 0])
    assert code == 0 and record["checks"]["counts"]["automatic_frames"] == 2 and record["state"] == "published"


def test_ab_mode_flies_to_the_budget_records_metric_hashes_and_publishes_nothing(tmp_path):
    plan = _plan(tmp_path, "total", True, "max_steps", 600, "source_export", False)
    code, record, launched, _ = _fly(plan, [_flown(plan), _status(plan, "completed"), lambda: 0])
    metrics = plan["paths"]["metrics"]
    assert code == 0 and record["state"] == "passed" and record["published"] is None and record["stop"] is None
    assert record["mode"] == "total" and record["flow"] is None and "JWST_REGION_FLOW" not in launched["env"]
    assert record["metrics_sha256"] == {name: file_sha256(metrics / name) for name in ("telemetry.csv",
                                                                                         "episodes.csv")}
    assert not plan["paths"]["flow"].exists() and not (plan["captures_root"] / "sources").exists()


def test_watchdogs_terminate_a_flight_that_never_runs_or_stops_producing_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(collect_flight, "STARTUP_TIMEOUT_S", 0.05)
    plan = _plan(tmp_path, "regions", ["mirror"], "max_steps", 1500)
    code, record, _, _ = _fly(plan, [lambda: None] * 20000)
    assert code == 1 and record["exit_code"] == -15 and "not running" in record["watchdog"]
    assert "checks" not in record and record["state"] == "failed"

    monkeypatch.setattr(collect_flight, "FRAME_TIMEOUT_S", 0.05)
    plan = _plan(tmp_path, "run_id", "seed1014_L0", "regions", ["mirror"], "max_steps", 1500)
    code, record, _, _ = _fly(plan, [_flown(plan), *[lambda: None] * 20000])
    assert code == 1 and "no new frame" in record["watchdog"] and not (plan["captures_root"] / "sources").exists()


def test_the_close_watchdog_terminates_isaac_hanging_after_its_final_status(tmp_path, monkeypatch):
    monkeypatch.setattr(collect_flight, "CLOSE_TIMEOUT_S", 0.05)
    plan = _plan(tmp_path, "regions", ["mirror"], "max_steps", 1500)
    code, record, _, _ = _fly(plan, [_flown(plan), _status(plan, "completed"), *[lambda: None] * 20000])
    assert code == 1 and record["exit_code"] == -15 and "after status.json said completed" in record["watchdog"]
    assert "checks" not in record and not (plan["captures_root"] / "sources").exists()
    assert (plan["paths"]["export"] / CAPTURE_RUN_ID).is_dir()          # kept under raw/ for review


def test_a_busy_kit_cache_slot_is_refused_before_anything_exists(tmp_path, cache_slots):
    plan = _plan(tmp_path, "regions", ["mirror"], "max_steps", 1500, "kit_cache_slot", 2)
    held = cache_slots.hold(2)
    with pytest.raises(RuntimeError, match="slot 2 is held"):
        run_collection(plan, lease_factory=Lease, host_resolver=lambda: "", popen=None)
    assert not plan["paths"]["run"].exists()
    held.close()
    code, _, _, _ = _fly(plan, [_flown(plan), _status(plan, "completed"), lambda: 0])
    assert code == 0 and not cache_slots.held                          # released after the flight


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux abstract sockets")
def test_the_kit_cache_reservation_is_exclusive_per_slot():
    first = HOLD_KIT_CACHE("pytest-slot")
    try:
        with pytest.raises(RuntimeError, match="held by another"):
            HOLD_KIT_CACHE("pytest-slot")
        HOLD_KIT_CACHE("pytest-other").close()
    finally:
        first.close()
    HOLD_KIT_CACHE("pytest-slot").close()


def test_the_package_revision_hashes_the_g2_code_that_flies(monkeypatch):
    def no_git(*_arguments, **_options):
        raise OSError("git is not installed")

    monkeypatch.setattr(collect_flight.subprocess, "run", no_git)
    revision = PACKAGE_REVISION()
    assert revision["git_head"] is None and revision["git_changed_files"] is None
    code = revision["g2_benchmark_sha256"]
    for name in ("G2_benchmark/capture/collect_flight.py", "G2_benchmark/capture/flight_export.py",
                 "G2_benchmark/capture/source_index.py", "G2_benchmark/raster/light_keys.py"):
        assert code[name] == file_sha256(PACKAGE / name)


def test_the_wrapper_runs_only_inside_its_gpu_job(tmp_path, monkeypatch):
    plan = _plan(tmp_path, "regions", ["mirror"], "max_steps", 1500)
    monkeypatch.setenv("SLURM_JOB_PARTITION", "cpu")
    with pytest.raises(RuntimeError, match="GPU Slurm job"):
        run_collection(plan, lease_factory=Lease, host_resolver=lambda: "", popen=None)
    monkeypatch.delenv("SLURM_JOB_ID")
    with pytest.raises(RuntimeError, match="GPU Slurm job"):
        run_collection(plan, lease_factory=Lease, host_resolver=lambda: "", popen=None)
    assert not plan["paths"]["run"].exists()
