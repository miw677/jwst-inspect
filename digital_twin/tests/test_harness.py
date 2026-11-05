"""Unit tests for the dtlib harness: parameter resolution, run identity, reporting, allocation and container steps."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import readable  # missing and untraversable paths both read as not mounted

from dtlib import acceptance, allocation, config, container, report, run


def write_config(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "week_test.yaml"
    path.write_text(body, encoding="utf-8")
    return path


class TestRegistry:
    def test_default_wins_when_nothing_overrides(self, tmp_path: Path) -> None:
        registry = config.Registry("week_test", write_config(tmp_path, "knobs: {}\n"), environ={})
        assert registry("FRAMES", 12, int) == 12
        assert registry.rows()[0]["source"] in ("default", "default_test")

    def test_file_beats_default_and_env_beats_file(self, tmp_path: Path) -> None:
        path = write_config(tmp_path, "knobs:\n  FRAMES:\n    value: 20\n    units: frames\n")
        from_file = config.Registry("week_test", path, environ={})
        assert from_file("FRAMES", 12, int) == 20

        from_env = config.Registry("week_test", path, environ={"DT_FRAMES": "31"})
        assert from_env("FRAMES", 12, int) == 31
        assert from_env.rows()[0]["source"] == "env"

    def test_test_alternative_outranks_the_file_value_in_test_mode(self, tmp_path: Path) -> None:
        path = write_config(tmp_path, "knobs:\n  FRAMES:\n    value: 20\n  FRAMES_TEST:\n    value: 2\n")
        registry = config.Registry("week_test", path, environ={"DT_RUN_MODE": "test"})
        assert registry("FRAMES", 12, int, test=registry("FRAMES_TEST", 3, int)) == 2
        full = config.Registry("week_test", path, environ={})
        assert full("FRAMES", 12, int, test=full("FRAMES_TEST", 3, int)) == 20

    def test_default_run_mode_is_full_on_full_data(self, tmp_path: Path) -> None:
        registry = config.Registry("week_test", write_config(tmp_path, "knobs: {}\n"), environ={})
        assert registry.run_mode == "full"

    def test_test_mode_uses_the_named_reduced_parameter(self, tmp_path: Path) -> None:
        registry = config.Registry("week_test", write_config(tmp_path, "knobs: {}\n"), environ={"DT_RUN_MODE": "test"})
        assert registry.run_mode == "test"
        assert registry("FRAMES", 120, int, test=4) == 4

    def test_unknown_run_mode_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="RUN_MODE"):
            config.Registry("week_test", write_config(tmp_path, "knobs: {}\n"), environ={"DT_RUN_MODE": "turbo"})

    def test_freeze_blocks_later_registration(self, tmp_path: Path) -> None:
        registry = config.Registry("week_test", write_config(tmp_path, "knobs: {}\n"), environ={})
        registry("FRAMES", 12, int)
        registry.freeze()
        with pytest.raises(RuntimeError, match="after the registry froze"):
            registry("LATE", 1, int)

    def test_duplicate_registration_is_refused(self, tmp_path: Path) -> None:
        registry = config.Registry("week_test", write_config(tmp_path, "knobs: {}\n"), environ={})
        registry("FRAMES", 12, int)
        with pytest.raises(RuntimeError, match="twice"):
            registry("FRAMES", 13, int)

    def test_hash_changes_when_a_value_changes(self, tmp_path: Path) -> None:
        first = config.Registry("week_test", write_config(tmp_path, "knobs: {}\n"), environ={})
        first("FRAMES", 12, int)
        second = config.Registry("week_test", write_config(tmp_path, "knobs: {}\n"), environ={"DT_FRAMES": "13"})
        second("FRAMES", 12, int)
        assert first.config_hash != second.config_hash

    def test_a_later_layer_overrides_an_earlier_one_and_names_itself(self, tmp_path: Path) -> None:
        common = tmp_path / "common.yaml"
        common.write_text("knobs:\n  FRAMES:\n    value: 10\n  VIEWS:\n    value: 4\n", encoding="utf-8")
        experiment = tmp_path / "experiment.yaml"
        experiment.write_text("knobs:\n  FRAMES:\n    value: 24\n", encoding="utf-8")
        registry = config.Registry("layer_probe", [common, experiment], environ={})
        assert registry("FRAMES", 1, int) == 24
        assert registry("VIEWS", 1, int) == 4
        sources = {row["knob"]: row["source"] for row in registry.rows()}
        assert sources["FRAMES"] == "file:experiment.yaml"
        assert sources["VIEWS"] == "file:common.yaml"
        assert "layers" in registry.to_yaml()


class TestReport:
    def test_status_vocabulary_is_closed(self) -> None:
        stage = report.start("T", a=1)
        with pytest.raises(ValueError, match="unknown status"):
            stage.done("FINE")

    def test_fields_render_units_and_thousands(self) -> None:
        assert "rows=128,420" in report.fields(rows=128420)
        assert "ratio=0.3333" in report.fields(ratio=1 / 3)

    def test_phase_lines_carry_values(self, capsys: pytest.CaptureFixture[str]) -> None:
        stage = report.start("LOAD", source="a.parquet", columns=37)
        stage.step(file=1, of=3)
        stage.done("MEASURED", rows=10)
        out = capsys.readouterr().out
        assert "[LOAD start] source=a.parquet columns=37" in out
        assert "[LOAD step] file=1 of=3" in out
        assert "status=MEASURED" in out


class TestRun:
    def test_seed_reports_what_it_could_not_seed(self) -> None:
        seeded = run.seed_everything()
        assert seeded["random"] == "50"
        assert "cupy" in seeded

    def test_run_directory_names_the_mode_and_writes_the_resolved_config(self, tmp_path: Path) -> None:
        job = run.Run.open("week_09", tmp_path, "abc123", run_mode="test", resolved_config_yaml="week: week_09\n")
        assert job.root.name.endswith("_week_09_test")
        assert (job.root / "reports" / "resolved_config.yaml").read_text(encoding="utf-8") == "week: week_09\n"
        assert job.identity()["run_mode"] == "test"

    def test_run_identity_records_the_scheduler_allocation(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SLURM_JOB_ID", "1234")
        monkeypatch.setenv("SLURM_STEP_ID", "batch")
        monkeypatch.setenv("SLURM_SHARDS_ON_NODE", "32")
        identity = run.Run.open("week_09", tmp_path, "abc123").identity()
        assert {key: identity[key] for key in ("slurm_job_id", "slurm_step_id", "slurm_shards")} == {
            "slurm_job_id": "1234",
            "slurm_step_id": "batch",
            "slurm_shards": "32",
        }

    def test_latest_picks_the_newest_completed_run_carrying_the_artifact(self, tmp_path: Path) -> None:
        older = tmp_path / "20260801T000000Z_week_09_full"
        newer_incomplete = tmp_path / "20260802T000000Z_week_09_full"
        newest_test = tmp_path / "20260803T000000Z_week_09_test"
        for root, summary in ((older, {"run_mode": "full", "acceptance_green": True}), (newest_test, {"run_mode": "test", "acceptance_green": False})):
            (root / "reports").mkdir(parents=True)
            (root / "reports" / "run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
            (root / "reports" / "thing.json").write_text("{}", encoding="utf-8")
        (newer_incomplete / "reports").mkdir(parents=True)
        (newer_incomplete / "reports" / "thing.json").write_text("{}", encoding="utf-8")
        assert run.Run.latest(tmp_path, "week_09", "reports/thing.json", modes=("full",)) == older / "reports" / "thing.json"
        assert run.Run.latest(tmp_path, "week_09", "reports/thing.json", modes=("test", "full")) == newest_test / "reports" / "thing.json"
        assert run.Run.latest(tmp_path, "week_09", "reports/thing.json", modes=("test", "full"), require_green=True) == older / "reports" / "thing.json"
        with pytest.raises(FileNotFoundError, match="scanned=1"):
            run.Run.latest(tmp_path, "week_09", "reports/absent.json", modes=("full",))

    def test_stage_id_endings_that_collide_with_the_mode_suffix_are_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="_full or _test"):
            run.Run.open("week_test", tmp_path, "abc123")
        with pytest.raises(ValueError, match="_full or _test"):
            run.Run.open("stage_full", tmp_path, "abc123")

    def test_artifact_registration_rejects_missing_and_empty(self, tmp_path: Path) -> None:
        job = run.Run.open("stage_probe", tmp_path, "abc123")
        missing = tmp_path / "nope.json"
        with pytest.raises(FileNotFoundError):
            job.register(missing, role="report")
        empty = tmp_path / "empty.json"
        empty.touch()
        with pytest.raises(OSError, match="empty"):
            job.register(empty, role="report")

    def test_write_json_is_atomic_and_carries_identity(self, tmp_path: Path) -> None:
        job = run.Run.open("stage_probe", tmp_path, "abc123")
        path = job.write_json(job.dir("reports") / "r.json", {"measured": 7})
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["config_hash"] == "abc123"
        assert payload["stage"] == "stage_probe"
        assert payload["measured"] == 7
        assert not path.with_suffix(".json.tmp").exists()
        assert job.manifest_rows()[0]["sha256"]

    @readable.needs_records
    def test_plan_baseline_verifies_the_frozen_revision(self) -> None:
        record = Path("/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/plans/plan_revision.json")
        if not record.exists():
            pytest.skip("plan revision record absent on this host")
        identity = run.assert_plan_baseline(record)
        assert identity["sha256"] == json.loads(record.read_text(encoding="utf-8"))["sha256"]

    def test_plan_baseline_fails_on_a_mismatched_hash(self, tmp_path: Path) -> None:
        plan = tmp_path / "plan.md"
        plan.write_text("content", encoding="utf-8")
        record = tmp_path / "rev.json"
        record.write_text(json.dumps({"revision": 9, "path": str(plan), "sha256": "0" * 64}), encoding="utf-8")
        with pytest.raises(ValueError, match="plan baseline mismatch"):
            run.assert_plan_baseline(record)


class TestAllocation:
    def test_shard_env_supplies_the_live_slice_size(self) -> None:
        shard = allocation.read_shard_env()
        if not shard:
            pytest.skip("site shard env absent on this host")
        assert int(shard["GPU_SHARD_BUDGET_MIB"]) > 0
        assert int(shard["GPU_SHARD_COUNT"]) > 0

    def test_detect_reports_unscheduled_without_a_job(self) -> None:
        got = allocation.detect(environ={})
        assert not got.in_allocation
        assert got.source == "unscheduled"
        assert got.budget_mib == 0

    def test_detect_multiplies_shards_by_the_live_slice_size(self, tmp_path: Path) -> None:
        shard = tmp_path / "gpu-shard.env"
        shard.write_text("GPU_SHARD_BUDGET_MIB=2930\nGPU_SHARD_COUNT=32\n", encoding="utf-8")
        got = allocation.detect(environ={"SLURM_JOB_ID": "42", "SLURM_SHARDS_ON_NODE": "4"}, shard_env_path=shard)
        assert got.budget_mib == 4 * 2930
        assert got.in_allocation

    def test_require_refuses_without_an_allocation(self) -> None:
        got = allocation.detect(environ={})
        with pytest.raises(allocation.AllocationError, match="holds none"):
            allocation.require(got, 8000, what="a render")

    def test_require_names_the_deficit_and_the_covering_profile(self, tmp_path: Path) -> None:
        shard = tmp_path / "gpu-shard.env"
        shard.write_text("GPU_SHARD_BUDGET_MIB=2930\nGPU_SHARD_COUNT=32\nGPU_SHARD_MAX_PER_JOB=4\n", encoding="utf-8")
        got = allocation.detect(environ={"SLURM_JOB_ID": "42", "SLURM_SHARDS_ON_NODE": "2"}, shard_env_path=shard)
        with pytest.raises(allocation.AllocationError, match="deficit_mib"):
            allocation.require(got, 11000, what="a 1080p render set")

    def test_require_passes_within_budget(self, tmp_path: Path) -> None:
        shard = tmp_path / "gpu-shard.env"
        shard.write_text("GPU_SHARD_BUDGET_MIB=2930\n", encoding="utf-8")
        got = allocation.detect(environ={"SLURM_JOB_ID": "42", "SLURM_SHARDS_ON_NODE": "4"}, shard_env_path=shard)
        allocation.require(got, 7735, what="the measured Phase 1 peak")

    def test_profile_names_the_tier_that_covers_a_requirement(self) -> None:
        assert "3_slices" in allocation.profile_for(7735, 2930)
        assert "bigslice" in allocation.profile_for(40000, 2930)

    def test_module_offers_no_submit_path(self) -> None:
        exported = dir(allocation)
        assert not [name for name in exported if "submit" in name.lower() or "sbatch" in name.lower()]


class TestContainerStep:
    def test_step_command_targets_the_parent_allocation(self, tmp_path: Path) -> None:
        image = tmp_path / "img.sqsh"
        image.touch()
        command = container.build_step_command(["nvidia-smi", "-L"], job_id="4242", image=image)
        assert command[:2] == ["srun", "--overlap"]
        assert "--jobid=4242" in command
        assert f"--container-image={image}" in command
        assert command[-2:] == ["nvidia-smi", "-L"]
        env_flag = next(part for part in command if part.startswith("--container-env="))
        assert "OMNI_KIT_ACCEPT_EULA=Y" in env_flag
        assert "ACCEPT_EULA=Y" in env_flag
        assert "PRIVACY_CONSENT=Y" in env_flag
        assert f"HOME={container.omniverse_home('default')}" in env_flag
        mounts_flag = next(part for part in command if part.startswith("--container-mounts="))
        assert f"{container.eula_accepted_file()}:{container.EULA_ACCEPTED_CONTAINER}" in mounts_flag

    def test_concurrent_programs_receive_distinct_home_and_cache_paths(self, tmp_path: Path) -> None:
        image = tmp_path / "img.sqsh"
        image.touch()
        first = container.build_step_command(["true"], job_id="1", image=image, cache_name="capture_a")
        second = container.build_step_command(["true"], job_id="1", image=image, cache_name="capture_b")
        assert f"HOME={container.omniverse_home('capture_a')}" in next(part for part in first if part.startswith("--container-env="))
        assert f"HOME={container.omniverse_home('capture_b')}" in next(part for part in second if part.startswith("--container-env="))
        assert first != second

    def test_step_command_refuses_resource_flags(self, tmp_path: Path) -> None:
        image = tmp_path / "img.sqsh"
        image.touch()
        for flag in ("--gres=shard:4", "-p", "--qos=burst", "--time=01:00:00"):
            with pytest.raises(container.ContainerError, match="request"):
                container.build_step_command(["true"], job_id="1", image=image, extra_srun=[flag])

    def test_step_command_needs_a_parent_job(self, tmp_path: Path) -> None:
        image = tmp_path / "img.sqsh"
        image.touch()
        with pytest.raises(container.ContainerError, match="SLURM_JOB_ID"):
            container.build_step_command(["true"], job_id="", image=image)

    def test_step_command_needs_the_image_present(self, tmp_path: Path) -> None:
        with pytest.raises(container.ContainerError, match="image absent"):
            container.build_step_command(["true"], job_id="1", image=tmp_path / "gone.sqsh")

    def test_consent_refuses_a_no_token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "N")
        with pytest.raises(container.ContainerError, match="OMNI_KIT_ACCEPT_EULA"):
            container.container_env_flag()

    def test_eula_marker_is_bound_when_caller_supplies_mounts(self, tmp_path: Path) -> None:
        image = tmp_path / "img.sqsh"
        image.touch()
        command = container.build_step_command(["true"], job_id="1", image=image, mounts=((tmp_path, tmp_path),))
        mounts_flag = next(part for part in command if part.startswith("--container-mounts="))
        assert f"{container.eula_accepted_file()}:{container.EULA_ACCEPTED_CONTAINER}" in mounts_flag

    def test_consumer_mounts_narrow_the_data_trees_and_keep_the_step_mounts(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        wide, shared = tmp_path / "data", tmp_path / "data" / "shared"
        shared.mkdir(parents=True)
        weights = tmp_path / "nvoptix.bin"
        weights.touch()
        monkeypatch.setattr(container, "MOUNT_ROOTS", (wide,))
        monkeypatch.setattr(container, "OPTIX_WEIGHTS", weights)
        mounts = container.consumer_mounts((shared,), "receiving_load")
        sources = [src for src, _ in mounts]
        assert wide not in sources and sources[0] == shared
        assert (weights, weights) in mounts and (container.kit_cache_dir("receiving_load"), container.KIT_CACHE_MOUNT) in mounts
        with pytest.raises(container.ContainerError, match="absent"):
            container.consumer_mounts((tmp_path / "gone",), "receiving_load")

    def test_fatal_output_kills_a_wedged_step(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # A fatal line followed by a hang (the job 3514 renderer failure mode) must terminate promptly, not wait out the timeout.
        script = ["bash", "-c", "echo warming; echo '[Fatal] [omni.rtx] Out of resource descriptors!'; sleep 300"]
        monkeypatch.setattr(container, "build_step_command", lambda _argv, **_: script)
        monkeypatch.setattr(container, "FATAL_RETRIES", 0)
        result = container.run_step(["ignored"], log_path=tmp_path / "step.log", job_id="1", mounts=((tmp_path, tmp_path),), timeout_s=120.0, check=False)
        assert not result.ok
        assert result.elapsed_s < 60.0
        assert any("[Fatal]" in line for line in result.tail)

    def test_fatal_output_retries_once_and_recovers(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        flag = tmp_path / "second_attempt"
        script = ["bash", "-c", f"if [ -e {flag} ]; then echo recovered; exit 0; fi; touch {flag}; echo '[Fatal] transient'; sleep 300"]
        monkeypatch.setattr(container, "build_step_command", lambda _argv, **_: script)
        monkeypatch.setattr(container, "FATAL_RETRIES", 1)
        result = container.run_step(["ignored"], log_path=tmp_path / "step.log", job_id="1", mounts=((tmp_path, tmp_path),), timeout_s=120.0, check=True)
        assert result.ok
        assert (tmp_path / "step.log.fatal1").exists()
        assert "recovered" in (tmp_path / "step.log").read_text(encoding="utf-8")


class TestAcceptance:
    def test_blocked_is_not_a_pass(self) -> None:
        sheet = acceptance.Sheet("week_test")
        sheet.record("A", "first", passed=True, measured="n=1", evidence="p")
        sheet.record("B", "second", passed=None, measured="unmeasured", evidence="none")
        assert not sheet.green
        assert sheet.counts == {"PASS": 1, "FAIL": 0, "BLOCKED": 1}

    def test_empty_sheet_is_not_green(self) -> None:
        assert not acceptance.Sheet("week_test").green

    def test_floor_refuses_a_weaker_bar(self) -> None:
        floors = {"coverage": {"floor": 1.0, "direction": "min"}, "clip": {"floor": 0.2, "direction": "max", "exempt_modes": ["test"]}}
        assert acceptance.enforce_floor("coverage", 1.0, floors)["status"] == "ok"
        with pytest.raises(ValueError, match="weaker than the ratified floor"):
            acceptance.enforce_floor("coverage", 0.9, floors)
        assert acceptance.enforce_floor("clip", 0.1, floors)["status"] == "ok"
        with pytest.raises(ValueError, match="weaker"):
            acceptance.enforce_floor("clip", 0.3, floors)
        assert acceptance.enforce_floor("clip", 0.3, floors, run_mode="test")["status"] == "exempt"
        with pytest.raises(KeyError):
            acceptance.enforce_floor("unknown", 1.0, floors)

    def test_floor_map_checks_every_declared_knob(self, tmp_path: Path) -> None:
        mapping = tmp_path / "map.yaml"
        mapping.write_text("knobs:\n  SEGMENTS: SEGMENTS_REQUIRED\n  LIMITS: TOL\n  ABSENT: SEGMENTS_REQUIRED\n", encoding="utf-8")
        floors = {"SEGMENTS_REQUIRED": {"floor": 18, "direction": "min"}, "TOL": {"floor": 0.1, "direction": "max"}}
        rows = acceptance.enforce_floors({"SEGMENTS": 18, "LIMITS": ["a=0.05", "b=0.02"]}, floors, run_mode="full", mapping_path=mapping)
        assert [r["knob"] for r in rows] == ["SEGMENTS", "LIMITS", "LIMITS"]
        with pytest.raises(ValueError):
            acceptance.enforce_floors({"SEGMENTS": 17}, floors, run_mode="full", mapping_path=mapping)

    def test_ratified_policy_loads_by_floor_name(self) -> None:
        floors = acceptance.load_floors()
        if not floors:
            pytest.skip("bar policy absent on this host")
        assert "SEGMENTS_REQUIRED" in floors and floors["SEGMENTS_REQUIRED"]["floor"] == 18
