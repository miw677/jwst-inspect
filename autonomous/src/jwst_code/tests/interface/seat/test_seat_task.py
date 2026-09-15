"""Tests corresponding to interface/seat/seat_task.py."""

import asyncio
import builtins
from contextlib import contextmanager
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
from unittest.mock import AsyncMock, Mock

import pytest

from interface.seat import seat_task as seat_runtime


@pytest.fixture
def prepared_specification(tmp_path, monkeypatch):
    """Prepare a small valid workspace without copying source or starting Isaac."""
    workspace = tmp_path / "team-a/member/run-id"
    project, output = workspace / "source", workspace / "metrics"
    project.mkdir(parents=True)
    output.mkdir()
    config = output / "config.json"
    config.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(seat_runtime, "__file__", str(project / "interface/seat/seat_task.py"))
    monkeypatch.setattr(builtins, seat_runtime._TASK_NAME, None, raising=False)
    return dict(project=str(project), config=str(config), output=str(output), run_id="run_id", seat="team-a")


@pytest.fixture
def resident_runtime(monkeypatch):
    """Replace resident engine and process operations with observable local doubles."""
    events = []
    app = SimpleNamespace(next_update_async=AsyncMock())
    omni, kit, kit_app = ModuleType("omni"), ModuleType("omni.kit"), ModuleType("omni.kit.app")
    omni.kit, kit.app = kit, kit_app
    kit_app.get_app = Mock(return_value=app)
    adapter = ModuleType("interface.isaac.isaac_simulation_adapter")
    adapter.run_isaac_simulation_async = AsyncMock(return_value={"state": "completed"})
    for name, module in [("omni", omni), ("omni.kit", kit), ("omni.kit.app", kit_app),
                         ("interface.isaac.isaac_simulation_adapter", adapter)]:
        monkeypatch.setitem(sys.modules, name, module)

    @contextmanager
    def protect(label):
        """Record context entry/exit even if the simulated flight raises."""
        events.append(("enter", label))
        try:
            yield
        finally:
            events.append(("exit", label))

    def suspend_domes():
        """Provide the temporary scene-light guard without reading a USD stage."""
        return protect("domes")

    def adapt_warp():
        """Provide the temporary Warp guard without importing Warp."""
        return protect("warp")

    arguments = SimpleNamespace(backend="isaac_physx_seat", device="cuda:0")
    build_arguments = Mock(return_value=arguments)
    prepare_physics = Mock()
    change_directory = Mock()
    monkeypatch.setattr(seat_runtime, "_build_runtime_arguments", build_arguments)
    monkeypatch.setattr(seat_runtime, "_prepare_gpu_physics", prepare_physics)
    monkeypatch.setattr(seat_runtime, "_suspend_preloaded_domes", suspend_domes)
    monkeypatch.setattr(seat_runtime, "_adapt_warp_launch", adapt_warp)
    monkeypatch.setattr(seat_runtime, "os", SimpleNamespace(chdir=change_directory, replace=seat_runtime.os.replace))
    return SimpleNamespace(app=app, simulate=adapter.run_isaac_simulation_async, events=events,
                           arguments=arguments, build_arguments=build_arguments, prepare_physics=prepare_physics,
                           change_directory=change_directory)


def test_runtime_accepts_only_image_paths_for_its_prepared_workspace(tmp_path, monkeypatch):
    """Accept current/legacy image layouts while refusing paths outside the prepared workspace."""
    workspace = tmp_path/'auto/member-a/run-id'
    project = workspace/'source'
    project.mkdir(parents=True)
    output = workspace/'group1'
    output.mkdir()
    config = output/'config.json'
    config.write_text('{}')
    monkeypatch.setattr(seat_runtime, '__file__', str(project/'interface/seat/seat_task.py'))
    spec = {'project': str(project), 'output': str(output), 'config': str(config),
            'run_id': 'run_group1', 'seat': 'auto',
            'group2_storage_root': str(workspace/'group2_capture'),
            'group2_retention_root': str(workspace.parent)}
    assert seat_runtime._validate_specification(spec) == spec
    for key, value in [('group2_storage_root', str(tmp_path/'foreign/group2_capture')),
                       ('group2_retention_root', str(tmp_path)),
                       ('group2_storage_root', 'relative/group2_capture')]:
        with pytest.raises(ValueError, match='image'):
            seat_runtime._validate_specification(dict(spec, **{key: value}))
    partial = dict(spec)
    partial.pop('group2_retention_root')
    with pytest.raises(ValueError, match='image'):
        seat_runtime._validate_specification(partial)
    legacy = {k: v for k, v in spec.items() if not k.startswith('group2_')}
    assert seat_runtime._validate_specification(legacy) == legacy

def test_warm_seat_unwraps_proxy_arrays_before_warp_launch(monkeypatch):
    """Adapt proxy arrays for the resident launch function and restore it after success or failure."""
    calls = []

    class ProxyArray:
        def __init__(self, value):
            """Store the underlying Warp value used by the test proxy."""
            self.warp = value

    def original(*args, **kwargs):
        """Record unwrapped kernel arguments and return a fixture result."""
        calls.append((args, kwargs))
        return "launched"

    fake_warp = SimpleNamespace(launch=original)
    fake_isaaclab_warp = SimpleNamespace(ProxyArray=ProxyArray)
    monkeypatch.setitem(__import__("sys").modules, "warp", fake_warp)
    monkeypatch.setitem(__import__("sys").modules, "isaaclab.utils.warp", fake_isaaclab_warp)

    with seat_runtime._adapt_warp_launch():
        result = fake_warp.launch("kernel", 1, inputs=[ProxyArray("input")],
                                 outputs=[ProxyArray("output")], device="cuda:0")

    assert result == "launched"
    assert calls[0][1]["inputs"] == ["input"]
    assert calls[0][1]["outputs"] == ["output"]
    assert fake_warp.launch is original
    with pytest.raises(RuntimeError, match="flight failed"):
        with seat_runtime._adapt_warp_launch():
            raise RuntimeError("flight failed")
    assert fake_warp.launch is original

def test_warm_seat_replaces_mcp_cpu_physics_view(monkeypatch):
    """Invalidate CPU tensors before GPU setup and live Carb settings initialization."""
    calls = []

    class SimulationManager:
        @classmethod
        def invalidate_physics(cls):
            """Record stale physics invalidation without calling Isaac."""
            calls.append(("invalidate",))

        @classmethod
        def setup_simulation(cls, **kwargs):
            """Record the assigned-device configuration without allocating a GPU."""
            calls.append(("setup", kwargs))

    isaacsim = ModuleType("isaacsim")
    core = ModuleType("isaacsim.core")
    simulation_manager = ModuleType("isaacsim.core.simulation_manager")
    simulation_manager.SimulationManager = SimulationManager
    monkeypatch.setitem(sys.modules, "isaacsim", isaacsim)
    monkeypatch.setitem(sys.modules, "isaacsim.core", core)
    monkeypatch.setitem(sys.modules, "isaacsim.core.simulation_manager", simulation_manager)
    settings_manager = ModuleType("isaaclab.app.settings_manager")
    settings_manager.initialize_carb_settings = lambda: calls.append(("live_settings",))
    monkeypatch.setitem(sys.modules, "isaaclab.app.settings_manager", settings_manager)

    seat_runtime._prepare_gpu_physics()

    assert calls == [("invalidate",), ("setup", {"device": "cuda:0"}), ("live_settings",)]

def test_preloaded_domes_allow_session_layer_cleanup(monkeypatch):
    """Finish safely when native environment teardown deletes the saved session-layer prim specs."""
    pytest.importorskip("pxr")
    from pxr import Usd, UsdLux

    stage = Usd.Stage.CreateInMemory()
    UsdLux.DomeLight.Define(stage, "/StockDome")
    layer = stage.GetSessionLayer()
    fake_usd = SimpleNamespace(get_context=lambda: SimpleNamespace(get_stage=lambda: stage))
    monkeypatch.setitem(sys.modules, "omni", SimpleNamespace(usd=fake_usd))
    monkeypatch.setitem(sys.modules, "omni.usd", fake_usd)

    with seat_runtime._suspend_preloaded_domes():
        saved_spec = layer.GetPrimAtPath("/StockDome")
        assert not stage.GetPrimAtPath("/StockDome").IsActive()
        layer.Clear()
        assert not saved_spec

    assert stage.GetPrimAtPath("/StockDome").IsActive()
    assert not layer.GetPrimAtPath("/StockDome")


@pytest.mark.parametrize("fail", [False, True])
def test_preloaded_domes_restore_session_opinions_and_preserve_new_scene(monkeypatch, fail):
    """Restore original dome activation opinions while retaining lights loaded during the flight."""
    pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdLux, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    for path in ("/StockDome", "/EnabledDome", "/DisabledDome"):
        UsdLux.DomeLight.Define(stage, path)
    UsdLux.DistantLight.Define(stage, "/Sun")
    UsdGeom.Xform.Define(stage, "/Target")
    session = stage.GetSessionLayer()
    Sdf.CreatePrimInLayer(session, "/EnabledDome").SetInfo("active", True)
    Sdf.CreatePrimInLayer(session, "/DisabledDome").SetInfo("active", False)
    source_before = stage.GetRootLayer().ExportToString()
    edit_target = stage.GetEditTarget().GetLayer()
    fake_usd = SimpleNamespace(get_context=lambda: SimpleNamespace(get_stage=lambda: stage))
    monkeypatch.setitem(sys.modules, "omni", SimpleNamespace(usd=fake_usd))
    monkeypatch.setitem(sys.modules, "omni.usd", fake_usd)

    def run():
        """Exercise the protected light changes and optional failure before restoration."""
        with seat_runtime._suspend_preloaded_domes():
            assert not stage.GetPrimAtPath("/StockDome").IsActive()
            assert not stage.GetPrimAtPath("/EnabledDome").IsActive()
            assert stage.GetPrimAtPath("/Sun").IsActive()
            assert stage.GetPrimAtPath("/Target").IsActive()
            assert stage.GetEditTarget().GetLayer() == edit_target
            # A scene loaded after entry owns its own active background.
            with Usd.EditContext(stage, session):
                UsdLux.DomeLight.Define(stage, "/NewScene/StarDome")
            assert stage.GetPrimAtPath("/NewScene/StarDome").IsActive()
            if fail:
                raise RuntimeError("flight failure")

    if fail:
        with pytest.raises(RuntimeError, match="flight failure"):
            run()
    else:
        run()
    assert stage.GetPrimAtPath("/StockDome").IsActive()
    assert not session.GetPrimAtPath("/StockDome").HasInfo("active")
    assert session.GetPrimAtPath("/EnabledDome").GetInfo("active") is True
    assert session.GetPrimAtPath("/DisabledDome").GetInfo("active") is False
    assert stage.GetPrimAtPath("/NewScene/StarDome").IsActive()
    assert stage.GetRootLayer().ExportToString() == source_before


@pytest.mark.parametrize("result,expected_state", [
    ({"state": "completed"}, "completed"), ({"state": "stopped"}, "stopped"),
    ({"state": ""}, "completed"), ({}, "completed"), (None, "completed"),
])
def test_schedule_runs_one_flight_and_clears_ownership(prepared_specification, resident_runtime, result, expected_state):
    """Schedule a real local coroutine through the public entry, then check outcome and resource restoration."""
    spec, runtime = prepared_specification, resident_runtime
    runtime.simulate.return_value = result
    marker = Path(spec["output"]) / "seat_runtime.json"

    async def execute():
        """Observe the scheduled marker before allowing the flight coroutine to run."""
        assert seat_runtime.schedule(spec) == {"state": "scheduled", "seat": "team-a", "run_id": "run_id"}
        task = getattr(builtins, seat_runtime._TASK_NAME)
        assert json.loads(marker.read_text(encoding="utf-8"))["state"] == "scheduled"
        assert not task.done()
        await task
        assert task.done()

    asyncio.run(execute())
    assert json.loads(marker.read_text(encoding="utf-8"))["state"] == expected_state
    assert getattr(builtins, seat_runtime._TASK_NAME) is None
    runtime.app.next_update_async.assert_awaited_once()
    runtime.build_arguments.assert_called_once_with(spec)
    runtime.prepare_physics.assert_called_once_with()
    runtime.simulate.assert_awaited_once_with(runtime.arguments)
    assert runtime.events == [("enter", "domes"), ("enter", "warp"), ("exit", "warp"), ("exit", "domes")]
    assert runtime.change_directory.call_args_list[0].args == (spec["project"],)
    assert runtime.change_directory.call_args_list[-1].args == (Path.cwd(),)


def test_schedule_refuses_active_task_without_writing_or_dispatching(prepared_specification, monkeypatch):
    """Keep the active task and avoid duplicate runtime markers or coroutines."""
    current = Mock()
    current.done.return_value = False
    monkeypatch.setattr(builtins, seat_runtime._TASK_NAME, current)
    ensure_future = Mock()
    monkeypatch.setattr(seat_runtime.asyncio, "ensure_future", ensure_future)
    with pytest.raises(RuntimeError, match="already has an active"):
        seat_runtime.schedule(prepared_specification)
    ensure_future.assert_not_called()
    assert getattr(builtins, seat_runtime._TASK_NAME) is current
    assert not (Path(prepared_specification["output"]) / "seat_runtime.json").exists()


@pytest.mark.parametrize("initial_state", [None, "invalid-json", "running", "completed", "stopped", "failed", "cancelled", "interrupted"])
def test_runtime_failure_preserves_saved_results_and_terminal_status(prepared_specification, resident_runtime, initial_state):
    """Record the error without losing partial telemetry or overwriting an already-terminal flight result."""
    spec, runtime = prepared_specification, resident_runtime
    status_path = Path(spec["output"]) / "status.json"
    original = dict(state=initial_state, saved_rows=17, latest={"step": 17}, summaries=[{"episode": 1}])
    if initial_state == "invalid-json":
        status_path.write_text("{", encoding="utf-8")
    elif initial_state is not None:
        status_path.write_text(json.dumps(original), encoding="utf-8")
    runtime.simulate.side_effect = RuntimeError("flight failed")
    asyncio.run(seat_runtime._run_flight(spec))
    marker = json.loads((Path(spec["output"]) / "seat_runtime.json").read_text(encoding="utf-8"))
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert marker["state"] == "failed" and marker["error"] == "RuntimeError: flight failed"
    assert "RuntimeError: flight failed" in marker["traceback"]
    if initial_state in {"completed", "stopped", "failed", "cancelled", "interrupted"}:
        assert status == original
    else:
        assert status["state"] == "failed" and status["error"] == marker["error"]
        assert status["saved_rows"] == (17 if initial_state == "running" else 0)
        assert status["summaries"] == ([{"episode": 1}] if initial_state == "running" else [])
    assert runtime.events[-2:] == [("exit", "warp"), ("exit", "domes")]
    assert getattr(builtins, seat_runtime._TASK_NAME) is None


@pytest.mark.parametrize("stage", ["update", "arguments", "physics", "simulation-cancel"])
def test_early_failure_or_cancellation_still_releases_local_task(prepared_specification, resident_runtime, stage):
    """Preserve failure status and task cleanup across preparation errors and coroutine cancellation."""
    spec, runtime = prepared_specification, resident_runtime
    operation = {"update": runtime.app.next_update_async, "arguments": runtime.build_arguments,
                 "physics": runtime.prepare_physics, "simulation-cancel": runtime.simulate}[stage]
    operation.side_effect = asyncio.CancelledError() if stage == "simulation-cancel" else RuntimeError(stage)
    asyncio.run(seat_runtime._run_flight(spec))
    marker = json.loads((Path(spec["output"]) / "seat_runtime.json").read_text(encoding="utf-8"))
    assert marker["state"] == "failed"
    assert getattr(builtins, seat_runtime._TASK_NAME) is None
    assert runtime.change_directory.call_args_list[-1].args == (Path.cwd(),)
    if stage != "simulation-cancel":
        runtime.simulate.assert_not_awaited()


def test_directory_restore_failure_does_not_leave_task_owned(prepared_specification, resident_runtime, monkeypatch):
    """Clear the builtins task reference even when returning to the previous directory fails."""
    monkeypatch.setattr(builtins, seat_runtime._TASK_NAME, object())
    resident_runtime.change_directory.side_effect = [None, OSError("directory disappeared")]
    with pytest.raises(OSError, match="directory disappeared"):
        asyncio.run(seat_runtime._run_flight(prepared_specification))
    assert getattr(builtins, seat_runtime._TASK_NAME) is None


@pytest.mark.parametrize("field,value", [
    ("project", "relative"), ("config", "relative"), ("output", "relative"),
    ("run_id", "bad/id"), ("seat", "bad/seat"),
])
def test_specification_rejects_invalid_paths_and_identity(prepared_specification, field, value):
    """Reject malformed workspace inputs before scheduling or loading runtime dependencies."""
    with pytest.raises(ValueError):
        seat_runtime._validate_specification({**prepared_specification, field: value})


def test_runtime_paths_keep_project_first_and_lab_sites_sorted(tmp_path, monkeypatch):
    """Register the prepared source before sorted Lab package paths without loading their contents."""
    project, lab = tmp_path / "source", tmp_path / "lab"
    candidates = [lab / "env_isaaclab/lib" / version / "site-packages" for version in ["python3.12", "python3.11"]]
    for path in candidates:
        path.mkdir(parents=True)
    monkeypatch.setenv("ISAACLAB_ROOT", str(lab))
    monkeypatch.setattr(sys, "path", list(sys.path))
    add_site = Mock()
    monkeypatch.setattr(seat_runtime.site, "addsitedir", add_site)
    seat_runtime._add_runtime_paths(project)
    assert sys.path[0] == str(project)
    assert [call.args[0] for call in add_site.call_args_list] == [str(path) for path in sorted(candidates)]
