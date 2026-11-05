"""The Kit application configuration, its startup contract, and the clean-start accounting.

Three things are checked here, none of which need a GPU or a container.

The generated application file: section 5.9 declares the extensions and settings once and generates
`interface/dt_p1_phase1.kit` from that table, so the file and the settings each contained step reads back cannot
disagree about which setting they mean. The generation is exercised with the notebook's own cell and the result is
parsed as TOML, because a file Carbonite cannot read is an application that does not start.

The startup module: `src/kit_app.py` is what every contained step calls instead of constructing `SimulationApp`
itself. Its contract is that a missing required extension fails the launch naming it, a missing optional one is
summarised and survived, and a setting Kit does not hold as declared fails the launch. That is tested against a
stubbed Kit, since the interesting cases are the failures and none of them are reachable on a working container.

The accounting: `kit_scan_line` is what turns a child's output into the counts the clean-start bar reads, so the
Kit log formats it must recognise are pinned to real lines from the previous run's log.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
import tomllib
import types
from pathlib import Path

import pytest

import nbsource


@pytest.fixture(scope="module")
def app_cell(tmp_path_factory):
    """The notebook's section 5.9 cell, executed against stub run directories, and what it produced."""
    source = nbsource.cell_containing('KIT_APP_EXTENSIONS = [')[1]
    root = tmp_path_factory.mktemp("kit59")
    (root / "interface").mkdir()
    (root / "src").mkdir()
    written = {}

    def write_text(path, text, **kwargs):
        Path(path).write_text(text)
        written[Path(path).name] = text

    namespace = {
        "json": json, "Path": Path, "RUN_ID": "20260808T000000Z_test",
        "DIR_INTERFACE": root / "interface", "DIR_SRC": root / "src",
        "KIT_CONTRACT_PATH": root / "interface" / "kit_contract.json",
        "KIT_EXPERIENCE": "authored", "KIT_REPORT_PREFIX": "kit_app_report: ",
        "KIT_APP_VERSION": nbsource.knob_default("KIT_APP_VERSION"),
        "KIT_EXTENSION_FOLDERS": nbsource.knob_default("KIT_EXTENSION_FOLDERS"),
        "KIT_BASE_EXPERIENCE": nbsource.knob_default("KIT_BASE_EXPERIENCE"),
        "KIT_REQUIRED_EXTENSIONS": nbsource.knob_default("KIT_REQUIRED_EXTENSIONS"),
        "KIT_OPTIONAL_EXTENSIONS": "omni.kit.material.library", "KIT_ERROR_SOURCE_ALLOWLIST": "",
        # The contract carries the per-iteration sample count into the container, because the launch config is
        # written before a stage is open and that is the only moment the count can be set.
        "RENDER_SAMPLES_PER_ITERATION": nbsource.knob_default("RENDER_SAMPLES_PER_ITERATION"),
        "RENDER_SPP_WRAP": nbsource.knob_default("RENDER_SPP_WRAP"),
        "KIT_APP_SCRIPT": nbsource.embedded_script("KIT_APP_SCRIPT")[1],
        "utc_now": lambda: "2026-08-08T00:00:00Z", "sha256_file": lambda path: "a" * 64,
        "TEL": types.SimpleNamespace(set_phase=lambda phase: None),
        "atomic_write_text": write_text, "write_container_script": write_text,
        "dframe": lambda name, rows: types.SimpleNamespace(to_pandas=lambda: __import__("pandas").DataFrame(rows)),
        "display": lambda *args: None,
    }
    exec(compile(source, "<notebook 5.9>", "exec"), namespace)
    return namespace, written


def test_the_application_file_parses_as_toml_with_the_nesting_it_declares(app_cell):
    """A .kit file is TOML, and the dotted keys must land where Carbonite will look for them.

    A key like `exts."omni.usd".locking.onClose` has to become one level named `omni.usd`, not two named `omni`
    and `usd`; and the extension search folders have to survive as an array under app.exts.folders, because an
    application that cannot find /isaac-sim/exts does not start at all.
    """
    _, written = app_cell
    parsed = tomllib.loads(written["dt_p1_phase1.kit"])
    settings = parsed["settings"]
    assert parsed["package"]["title"] == "JWST Digital Twin Phase 1"
    assert settings["app"]["useFabricSceneDelegate"] is True
    assert settings["app"]["settings"]["fabricDefaultStageFrameHistoryCount"] == 3
    assert settings["exts"]["omni.usd"]["locking"]["onClose"] is False
    assert settings["exts"]["omni.kit.renderer.core"]["present"]["enabled"] is False
    assert settings["rtx-transient"]["dlssg"]["enabled"] is False
    assert settings["persistent"]["omni"]["replicator"]["captureOnPlay"] is True


def test_the_extension_folders_are_absolute_because_the_app_is_not_in_the_stock_apps_directory(app_cell):
    """The stock experience can write ${app}/../exts; a generated one cannot.

    ${app} is the directory holding the .kit file, which is /isaac-sim/apps for the stock experience and the run's
    interface directory for this one. Carrying the stock text over made Kit search <run>/exts, create four empty
    folders there, and refuse to start with "No versions of isaacsim.core.api that satisfies". The folders are
    absolute container paths, and extsDeprecated is among them because that is where the Isaac core extensions live.
    """
    namespace, written = app_cell
    folders = tomllib.loads(written["dt_p1_phase1.kit"])["settings"]["app"]["exts"]["folders"]["++"]
    assert folders == namespace["KIT_EXTENSION_FOLDER_LIST"]
    assert all(folder.startswith("/isaac-sim/") for folder in folders), \
        f"a relative or ${{app}}-relative folder resolves against the run tree rather than the container: {folders}"
    assert {"/isaac-sim/exts", "/isaac-sim/extscache", "/isaac-sim/extsDeprecated"} <= set(folders)
    assert namespace["kit_contract"]["extension_folders"] == folders, \
        "src/kit_app.py checks these exist before startup, so the contract has to carry them"


def test_the_file_system_watcher_is_off_and_asserted_because_its_failure_is_an_error_record(app_cell):
    """Kit watches every extension folder for edits, and this cluster's inotify limit makes that watch fail.

    The failure arrives as an error-severity record on every launch, which is a standing population the clean-start
    bar would have to tolerate. Nothing in a batch measurement edits an extension mid-run, so the watches are off.
    """
    namespace, written = app_cell
    assert tomllib.loads(written["dt_p1_phase1.kit"])["settings"]["app"]["extensions"]["fsWatcherEnabled"] is False
    assert "/app/extensions/fsWatcherEnabled" in {s["path"] for s in namespace["kit_contract"]["settings_expected"]}, \
        "a watcher that came back on would restore the error record, so the setting is read back at every startup"


def test_the_application_derives_from_the_stock_base_experience_rather_than_assembling_a_render_path(app_cell):
    """The base experience is the first dependency, and it is first for a reason that is not cosmetic.

    An earlier version of this cell listed the render path itself and was a quarter the size. It started, enabled
    every extension it declared and held every asserted setting, and every annotator read returned a zero-length
    buffer: omni.replicator decides a render has landed by watching the synthetic-data post-process dispatcher,
    and in a hand-assembled application that node advances once per app.update() whether or not anything was
    rendered, so the wait returned before the first frame existed. Deriving puts that wiring back.

    First, not merely present: Kit applies a dependency's settings before the depending application's, so the
    settings table below overrides the base experience's rather than the other way round.
    """
    namespace, written = app_cell
    base = namespace["KIT_BASE_EXPERIENCE"]
    dependencies = tomllib.loads(written["dt_p1_phase1.kit"])["dependencies"]
    assert base in dependencies, "the application derives from the stock experience, so it depends on it"
    assert next(iter(dependencies)) == base, \
        "the base experience is declared first so that this run's settings are applied after its own, not before"
    assert base in namespace["KIT_REQUIRED_LIST"], \
        "a launch that resolved the file but not the base experience renders nothing and says nothing about it"
    for needed in ("omni.replicator.core", "omni.hydra.rtx", "omni.syntheticdata", "omni.physx",
                   "isaacsim.core.simulation_manager", "isaacsim.core.experimental.prims"):
        assert needed in dependencies, f"{needed} is what a Phase 1 step measures through, so it is named and not inherited by luck"
    assert namespace["kit_contract"]["base_experience"] == base, \
        "every launch report records which experience it derived from, beside the file it was generated into"


def test_no_step_enables_a_deprecated_isaac_extension_because_its_shim_needs_torch(app_cell):
    """isaacsim.core.api and isaacsim.core.prims are deprecated in 6.0 and their shim imports torch.

    The container does not ship torch, and the shim's absent-torch path logs an error record and then ends the
    process with status zero and no report, which is why the physics step had never produced one. The supported
    surfaces are named instead, everywhere: in the application's dependencies, in what a step requires on top of
    them, and in what the contained scripts import.
    """
    namespace, _ = app_cell
    deprecated = ("isaacsim.core.api", "isaacsim.core.prims", "isaacsim.core.utils", "omni.isaac.core_archive")
    declared = {extension for extension, _ in namespace["KIT_APP_EXTENSIONS"]}
    assert not declared & set(deprecated), f"deprecated Isaac extension(s) declared: {sorted(declared & set(deprecated))}"
    for name in ("PHYSICS_TIER2_SCRIPT", "BRDF_PROBE", "CAPTURE_SCRIPT", "LATENCY_PROBE", "SWEEP_SCRIPT",
                 "RADIOMETRY_SCRIPT", "KIT_APP_SCRIPT"):
        body = nbsource.embedded_script(name)[1]
        for extension in deprecated:
            assert f"from {extension}" not in body and f"import {extension}" not in body, \
                f"{name} imports the deprecated {extension}, which ends the process without a report in this container"
    physics = nbsource.embedded_script("PHYSICS_TIER2_SCRIPT")[1]
    assert "isaacsim.core.simulation_manager" in physics and "isaacsim.core.experimental.prims" in physics, \
        "the physics step steps the scene and reads the body through the supported surfaces"


def test_every_declared_setting_is_justified_and_resolves_to_one_path(app_cell):
    """Two settings that resolve to one Carbonite path would silently make one of them dead."""
    namespace, _ = app_cell
    settings = namespace["KIT_APP_SETTINGS"]
    paths = [namespace["kit_setting_path"](s["key"]) for s in settings]
    assert len(paths) == len(set(paths))
    assert all(s["why"] for s in settings)
    assert all(path.startswith("/") and "//" not in path for path in paths)


def test_the_asserted_settings_are_the_ones_that_change_a_frame(app_cell):
    """The asserted subset is the argument that a smaller application still renders the same thing.

    Each of these changes either what a frame contains, what a unit means, or whether a timed frame finished, so
    a reduced application that drifted on one of them would invalidate the render measurements rather than fail.
    """
    namespace, _ = app_cell
    asserted = {s["path"] for s in namespace["kit_contract"]["settings_expected"]}
    assert asserted == {
        "/app/extensions/fsWatcherEnabled",
        "/app/useFabricSceneDelegate", "/app/settings/fabricDefaultStageFrameHistoryCount", "/app/asyncRendering",
        "/rtx/hydra/mdlMaterialWarmup", "/rtx-transient/dlssg/enabled", "/omni/replicator/asyncRendering",
        "/persistent/app/stage/upAxis", "/persistent/simulation/defaultMetersPerUnit",
        "/persistent/omni/replicator/captureOnPlay"}
    assert len(namespace["kit_contract"]["settings_declared"]) > len(asserted), \
        "the declared table is broader than the asserted subset; every setting the file writes is recorded"


@pytest.mark.parametrize("key,path", [
    ("app.name", "/app/name"),
    ('exts."omni.usd".locking.onClose', "/exts/omni.usd/locking/onClose"),
    ('exts."omni.kit.renderer.core".present.enabled', "/exts/omni.kit.renderer.core/present/enabled"),
    ("rtx-transient.dlssg.enabled", "/rtx-transient/dlssg/enabled"),
    ("persistent.omni.replicator.captureOnPlay", "/persistent/omni/replicator/captureOnPlay"),
])
def test_the_settings_path_derivation_honours_quoted_segments(app_cell, key, path):
    """The dots inside a quoted segment are part of an extension's name, not path separators."""
    namespace, _ = app_cell
    assert namespace["kit_setting_path"](key) == path


def test_a_malformed_settings_key_is_rejected_rather_than_silently_wrong(app_cell):
    """An unterminated quote or an empty segment yields a path nothing reads, which would make a readback vacuous."""
    namespace, _ = app_cell
    for bad in ('exts."omni.usd.locking', "app..name", "app.", ".app"):
        with pytest.raises(AssertionError):
            namespace["kit_setting_path"](bad)


def test_toml_values_round_trip_through_a_real_parser(app_cell):
    """Booleans must not become the strings "True", and floats must not become integers."""
    namespace, _ = app_cell
    literal = namespace["kit_toml_value"]
    for value in (True, False, 3, 1.0, 0.35, "Z", ["${app}", "${app}/../exts"]):
        assert tomllib.loads(f"v = {literal(value)}")["v"] == value
    assert literal(True) == "true" and literal(1.0) == "1.0"


@pytest.fixture
def kit_app(tmp_path, monkeypatch):
    """`src/kit_app.py` imported against a stubbed Kit, with knobs for what the stub reports.

    Returns (module, stub). The stub decides which extensions are enabled and what the settings hold, which is how
    the failure paths are reachable without a container.
    """
    contract = {
        "run_id": "TESTRUN", "experience": str(tmp_path / "dt_p1_phase1.kit"), "experience_sha256": "b" * 64,
        "experience_source": "authored", "report_prefix": "kit_app_report: ",
        "required_extensions": ["omni.hydra.rtx", "omni.replicator.core"],
        "optional_extensions": ["omni.kit.material.library"], "extension_folders": [str(tmp_path)],
        "settings_expected": [{"path": "/app/useFabricSceneDelegate", "key": "app.useFabricSceneDelegate", "value": True},
                              {"path": "/persistent/simulation/defaultMetersPerUnit", "key": "persistent.simulation.defaultMetersPerUnit", "value": 1.0},
                              {"path": "/persistent/app/stage/upAxis", "key": "persistent.app.stage.upAxis", "value": "Z"}],
        # The per-iteration sample count and the eight-bit wrap it is held below, measured on this build in jobs
        # 2933 and 2934: a launch started at 256 accumulates none and every annotator returns zeros.
        "samples_per_iteration": 128, "spp_wrap": 256,
    }
    contract_path = tmp_path / "kit_contract.json"
    contract_path.write_text(json.dumps(contract))
    monkeypatch.setenv("DT_P1_KIT_CONTRACT", str(contract_path))

    stub = types.SimpleNamespace(
        enabled={"omni.hydra.rtx", "omni.replicator.core", "omni.kit.material.library"},
        enableable=set(),
        settings={"/app/useFabricSceneDelegate": True, "/persistent/simulation/defaultMetersPerUnit": 1.0,
                  "/persistent/app/stage/upAxis": "Z"},
        launched=[])

    class Manager:
        def is_extension_enabled(self, extension):
            return extension in stub.enabled

        def set_extension_enabled_immediate(self, extension, value):
            if extension in stub.enableable:
                stub.enabled.add(extension)
                return True
            return False

        def get_extensions(self):
            return [{"id": e, "enabled": True} for e in sorted(stub.enabled)]

    class Settings:
        def get(self, path):
            return stub.settings.get(path)

    isaacsim = types.ModuleType("isaacsim")

    class SimulationApp:
        def __init__(self, launch_config=None, experience=""):
            stub.launched.append((dict(launch_config or {}), experience))

    isaacsim.SimulationApp = SimulationApp
    carb = types.ModuleType("carb")
    carb_settings = types.ModuleType("carb.settings")
    carb_settings.get_settings = lambda: Settings()
    carb.settings = carb_settings
    omni = types.ModuleType("omni")
    omni_kit = types.ModuleType("omni.kit")
    omni_kit_app = types.ModuleType("omni.kit.app")
    omni_kit_app.get_app = lambda: types.SimpleNamespace(get_extension_manager=lambda: Manager())
    omni_kit.app = omni_kit_app
    omni.kit = omni_kit
    for name, module in [("isaacsim", isaacsim), ("carb", carb), ("carb.settings", carb_settings),
                         ("omni", omni), ("omni.kit", omni_kit), ("omni.kit.app", omni_kit_app)]:
        monkeypatch.setitem(sys.modules, name, module)

    path = tmp_path / "kit_app.py"
    path.write_text(nbsource.embedded_script("KIT_APP_SCRIPT")[1])
    spec = importlib.util.spec_from_file_location("notebook_kit_app", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "notebook_kit_app", module)
    spec.loader.exec_module(module)
    return module, stub


def test_a_clean_start_reports_itself_on_one_parseable_line(kit_app, capsys):
    """The host counts and attributes launches from this line, so it has to be one line of valid JSON.

    It is also the line that makes a launch governed: the clean-start bar separates launches this run configured
    from an external tool's own Kit process by whether this report appeared.
    """
    module, stub = kit_app
    app, report = module.start({"renderer": "PathTracing", "width": 512, "height": 512}, "probe_tag")
    printed = capsys.readouterr().out.splitlines()
    reports = [json.loads(line[len("kit_app_report: "):]) for line in printed if line.startswith("kit_app_report: ")]
    assert len(reports) == 1
    assert reports[0] == json.loads(json.dumps(report, sort_keys=True, default=str))
    assert reports[0]["tag"] == "probe_tag"
    assert reports[0]["required_missing"] == [] and reports[0]["settings_drift"] == []
    assert reports[0]["experience_sha256"] == "b" * 64, "the report names the application file it started from"
    assert stub.launched == [({"headless": True, "renderer": "PathTracing", "width": 512, "height": 512,
                               "samples_per_pixel_per_frame": 128},
                              module.CONTRACT["experience"])], \
        "headless and the per-iteration sample count are the defaults, the caller's other keys are passed through, and the experience is the run's rather than Kit's default"


def test_a_caller_asking_for_a_count_the_build_cannot_accumulate_is_held_below_the_wrap(kit_app):
    """A launch started at a multiple of 256 accumulates nothing and every annotator returns zeros.

    Measured on this build in jobs 2933 and 2934: 256, 512 and 768 each returned a frame with every pixel exactly
    zero in 0.15 to 0.24s, while 384 and 640 each cost what 128 costs and 257 cost what 1 costs. The effective
    count is the requested count modulo 256. The total each step renders to is set after startup and is unaffected,
    which job 2935 confirmed by rendering totals of 256, 512 and 768 correctly at 128 per iteration.
    """
    module, stub = kit_app
    _, report = module.start({"renderer": "PathTracing", "samples_per_pixel_per_frame": 256}, "hero_tag")
    held = stub.launched[-1][0]["samples_per_pixel_per_frame"]
    assert held == 128, \
        f"the launch was started at {held} samples per iteration after asking for 256; at the wrap it renders a black frame and reports the count it asked for"
    assert report["samples_per_iteration_requested"] == 256 and report["samples_per_iteration"] == 128, \
        "the report has to carry both counts, or a frame's sample count can only be inferred from the spec that asked for it rather than read from the launch that produced it"


def test_a_caller_asking_for_fewer_than_the_ceiling_keeps_its_own_count(kit_app):
    """Holding the count down is a ceiling, not a floor: a one-sample probe stays a one-sample probe."""
    module, stub = kit_app
    module.start({"renderer": "PathTracing", "samples_per_pixel_per_frame": 1}, "brdf_tag")
    assert stub.launched[-1][0]["samples_per_pixel_per_frame"] == 1, \
        "a step that asks for fewer samples per iteration than the ceiling gets what it asked for; raising it would change what that step measures"


def test_a_contract_from_before_the_wrap_was_measured_is_refused(kit_app, tmp_path, monkeypatch):
    """An older contract carries no ceiling, and a launch under it would take the count the step asked for."""
    module, _ = kit_app
    stale = dict(module.CONTRACT)
    del stale["samples_per_iteration"]
    monkeypatch.setattr(module, "CONTRACT", stale)
    with pytest.raises(AssertionError, match="samples_per_iteration"):
        module.start({"renderer": "PathTracing"}, "stale_contract")


def test_an_extension_folder_the_container_does_not_have_fails_before_kit_starts(kit_app):
    """Kit reports a search folder that does not exist as a missing extension, which is the wrong finding.

    A folder that has moved means the container is not the container the application was written against; an
    extension that is missing means the application asked for something this container never had. Both arrived as
    "No versions of isaacsim.core.api that satisfies" before, which is why the folders are checked here first.
    """
    module, stub = kit_app
    module.CONTRACT["extension_folders"] = module.CONTRACT["extension_folders"] + ["/isaac-sim/extsNotHere"]
    with pytest.raises(AssertionError, match="extsNotHere"):
        module.start({}, "probe_tag")
    assert stub.launched == [], "the check runs before Kit is constructed, so nothing is started to find out"
    module.CONTRACT["extension_folders"] = module.CONTRACT["extension_folders"][:-1]
    _, report = module.start({}, "probe_tag")
    assert report["extension_folders"] == module.CONTRACT["extension_folders"], \
        "every launch records the folders it searched, so a container swap is visible in the report"


def test_a_missing_required_extension_fails_the_launch_naming_it(kit_app):
    """The failure has to name the extension: the alternative is an attribute error minutes later in unrelated code."""
    module, stub = kit_app
    stub.enabled.discard("omni.replicator.core")
    with pytest.raises(AssertionError, match="omni.replicator.core"):
        module.start({}, "probe_tag")


def test_a_step_can_require_extensions_of_its_own(kit_app):
    """The validator needs its extension and no render step does, so requirement is per step as well as per run."""
    module, stub = kit_app
    with pytest.raises(AssertionError, match="omni.asset_validator.core"):
        module.start({}, "asset_validate", require_extra=["omni.asset_validator.core"])
    stub.enableable.add("omni.asset_validator.core")
    _, report = module.start({}, "asset_validate", require_extra=["omni.asset_validator.core"])
    assert "omni.asset_validator.core" in report["required"] and report["required_missing"] == []


def test_a_missing_optional_extension_is_summarised_once_and_survived(kit_app, capsys):
    """This is the line that replaces sixteen repeated tracebacks: one sentence, and the launch continues."""
    module, stub = kit_app
    stub.enabled.discard("omni.kit.material.library")
    _, report = module.start({}, "probe_tag")
    assert report["optional_missing"] == ["omni.kit.material.library"]
    summaries = [line for line in capsys.readouterr().out.splitlines() if "optional extension(s) unavailable" in line]
    assert len(summaries) == 1 and "omni.kit.material.library" in summaries[0]


def test_a_required_extension_is_never_treated_as_optional(kit_app):
    """If a caller names one extension in both lists, requiring it has to win, or the bar means nothing."""
    module, stub = kit_app
    stub.enabled.discard("omni.kit.material.library")
    with pytest.raises(AssertionError, match="omni.kit.material.library"):
        module.start({}, "probe_tag", require_extra=["omni.kit.material.library"])


@pytest.mark.parametrize("path,held", [
    ("/app/useFabricSceneDelegate", False),
    ("/persistent/simulation/defaultMetersPerUnit", 0.01),
    ("/persistent/app/stage/upAxis", "Y"),
    ("/app/useFabricSceneDelegate", None),
])
def test_a_setting_kit_does_not_hold_as_declared_fails_the_launch(kit_app, path, held):
    """Every render measurement assumes the declared values, so a disagreement is the finding, not a note.

    The absent case matters as much as the wrong one: a setting Kit returns None for is a setting the application
    file did not apply, which means the file was not loaded and the launch is not the one that was declared.
    """
    module, stub = kit_app
    stub.settings[path] = held
    with pytest.raises(AssertionError, match="declares are not the settings Kit holds"):
        module.start({}, "probe_tag")


def test_the_readback_compares_numbers_numerically_and_booleans_as_booleans(kit_app):
    """1 is not True and 1.0 is not 1 in Python's type system, but Carbonite may return either for the same setting."""
    module, stub = kit_app
    stub.settings["/persistent/simulation/defaultMetersPerUnit"] = 1
    stub.settings["/app/useFabricSceneDelegate"] = True
    _, report = module.start({}, "probe_tag")
    assert report["settings_drift"] == []
    assert module._differs(1, True) is False and module._differs(0, True) is True
    assert module._differs(1.0 + 1e-12, 1.0) is False and module._differs(1.01, 1.0) is True
    assert module._differs("Z", "Z") is False and module._differs(None, "Z") is True


def test_an_unreadable_extension_count_does_not_fail_a_clean_launch(kit_app, monkeypatch):
    """The count is diagnostic. A bar on it would make an internal Kit API change fail a run that rendered fine."""
    module, stub = kit_app
    import omni.kit.app as stub_app

    monkeypatch.setattr(stub_app, "get_app", lambda: types.SimpleNamespace(
        get_extension_manager=lambda: _ManagerWithoutListing(stub)))
    _, report = module.start({}, "probe_tag")
    assert isinstance(report["extensions_enabled"], str) and "unavailable" in report["extensions_enabled"]
    assert report["required_missing"] == []


class _ManagerWithoutListing:
    """A manager whose extension listing raises, standing in for a future Kit that renamed it."""

    def __init__(self, stub):
        self._stub = stub

    def is_extension_enabled(self, extension):
        return extension in self._stub.enabled

    def set_extension_enabled_immediate(self, extension, value):
        return extension in self._stub.enabled

    def get_extensions(self):
        raise RuntimeError("get_extensions is gone")


@pytest.fixture
def scan():
    """The notebook's `kit_scan_line` with a fresh ledger, as `run_streamed` builds one per child."""
    source = nbsource.block("KIT_LOG_LEDGER = []", "KIT_LOG_LEDGER = []", "\ndef run_streamed")
    namespace = {"re": __import__("re"), "json": json, "DIR_LOGS": Path("/tmp"), "KIT_ERROR_SAMPLES": 3}
    exec(compile(source, "<notebook kit ledger>", "exec"), namespace)
    ledger = {"error_records": 0, "fatal_records": 0, "warning_records": 0, "tracebacks": 0,
              "sources": {}, "samples": [], "reports": [], "unparsed_reports": 0}
    return namespace["kit_scan_line"], ledger


# Real lines from the previous run's log, which is what the counting has to recognise. The first is the Kit format
# with a timestamp and an elapsed-milliseconds field; the second is the same severity arriving through Kit's
# python-stderr bridge, which carries a second bracketed field; the third is a Carbonite plugin.
LOG_LINES = [
    "2026-08-07T19:21:28Z [21,377ms] [Error] [omni.ext._impl.custom_importer] Failed to import python module isaacsim.robot_motion.experimental.motion_generation. Error: cannot import name 'Capsule'",
    "[Error] [omni.kit.app._impl] [py stderr]: ImportError: cannot import name 'Camera' from 'isaacsim.core.experimental.objects'",
    "2026-08-07T19:21:29Z [22,072ms] [Error] [carb.scripting-python.plugin] Exception: Extension python module: 'isaacsim.sensors.rtx' failed to load.",
    "2026-08-07T19:21:20Z [13,001ms] [Warning] [carb] Deprecated setting was read",
    "Traceback (most recent call last):",
    "  Traceback (most recent call last):",
    "probe milestone kit_initialized 1786000000.0",
]


def test_the_scanner_recognises_the_log_formats_the_container_actually_writes(scan):
    """Pinned to real lines: a format the scanner does not recognise is an error the bar cannot see."""
    scan_line, ledger = scan
    for line in LOG_LINES:
        scan_line(ledger, line)
    assert ledger["error_records"] == 3
    assert ledger["warning_records"] == 1
    assert ledger["tracebacks"] == 2, "an indented traceback header is still a traceback"
    assert set(ledger["sources"]) == {"omni.ext._impl.custom_importer", "omni.kit.app._impl", "carb.scripting-python.plugin"}
    assert ledger["fatal_records"] == 0


def test_error_severity_records_are_attributed_and_sampled_by_distinct_source(scan):
    """A count says how much; the sample says what. One sample per source, so a flood cannot crowd out a new one."""
    scan_line, ledger = scan
    for _ in range(50):
        for line in LOG_LINES[:3]:
            scan_line(ledger, line)
    assert ledger["error_records"] == 150
    assert ledger["sources"]["omni.ext._impl.custom_importer"] == 50
    assert len(ledger["samples"]) == 3
    assert len({s["source"] for s in ledger["samples"]}) == 3


def test_a_fatal_record_counts_beside_the_errors(scan):
    """A fatal is an error that also ended the process; both are error severity to the bar."""
    scan_line, ledger = scan
    scan_line(ledger, "2026-08-07T19:21:28Z [21,377ms] [Fatal] [carb.crashreporter] the process is going down")
    assert ledger["fatal_records"] == 1 and ledger["error_records"] == 0
    assert ledger["sources"] == {"carb.crashreporter": 1}


def test_a_startup_report_is_collected_and_a_broken_one_is_counted_not_swallowed(scan):
    """A report that does not parse is the difference between a launch nobody configured and one nobody could read."""
    scan_line, ledger = scan
    scan_line(ledger, "kit_app_report: " + json.dumps({"tag": "probe", "startup_s": 12.5, "optional_missing": []}))
    scan_line(ledger, "kit_app_report: {not json")
    assert [r["tag"] for r in ledger["reports"]] == ["probe"]
    assert ledger["unparsed_reports"] == 1
    assert ledger["error_records"] == 0, "the report line is not itself a Kit record"


def test_the_scanner_ignores_ordinary_progress_output(scan):
    """The probe and capture steps print a line per frame; none of it may look like a Kit error."""
    scan_line, ledger = scan
    for line in ["probe scene_check_model_a cold_launch frame 3/12", "capture lane0 frame 7/40",
                 "physics_smoke: colliders cooked [12.4s]", "sweep block 0 spp 64 frame 1/8",
                 "asset_validate: stage 2/4 [Error]"]:
        scan_line(ledger, line)
    assert ledger["error_records"] == 0 and ledger["warning_records"] == 0 and ledger["tracebacks"] == 0


def test_the_application_version_is_semver_because_kit_parses_it_as_semver(app_cell):
    """A run id in `[package.version]` made Kit refuse the extension outright, so the run identity moved elsewhere."""
    _, written = app_cell
    text = written["dt_p1_phase1.kit"]
    version = re.search(r'^version = "([^"]+)"', text, re.M).group(1)
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.\-]+)?", version), \
        f"[package.version] must be semver or Kit will not load the experience; got {version!r}"
    assert "20260808T000000Z_test" in text, "the run identity still has to be in the file, in a field Kit does not parse"
    assert re.search(r'^description = ".*20260808T000000Z_test.*"', text, re.M), "the run id belongs in the description"


def _probe_settle(script_name, names, env):
    """Compile the named top-level functions out of one embedded container script into `env`."""
    tree = ast.parse(nbsource.embedded_script(script_name)[1])
    wanted = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(wanted) == len(names), f"{script_name} does not define {sorted(set(names) - {n.name for n in wanted})}"
    exec(compile(ast.Module(body=wanted, type_ignores=[]), f"<{script_name}>", "exec"), env)
    return env


@pytest.fixture
def settle():
    """The BRDF probe's readiness helpers over a scripted sequence of annotator buffers."""
    import numpy as np

    frames, log = [], []
    env = {"np": np, "SETTLE_MAX_STEPS": 6, "FLOOR_MAX": 1e-6, "settle_log": log,
           "spec": {"probe_light_intensity": 3000.0}, "LIGHT_ANGLE": 0.53,
           "step": lambda: None}

    class _Annotator:
        """Hands back the next scripted buffer each time the pass reads it."""

        def get_data(self):
            return frames.pop(0) if frames else np.zeros((0,), dtype=np.float32)

    _probe_settle("BRDF_PROBE", ["delivered", "hdr_of", "settle_lit"], env)
    return env, frames, log, _Annotator()


def test_a_render_product_that_has_not_been_written_yet_is_waited_for(settle):
    """A cold shader cache hands back no buffer for the first frames, which is not a defect but a wait.

    Every render container now mounts a shader cache that outlives it, so each probe pays one genuinely cold
    compile on its first launch on a host. The probe read that state as a crossed annotator and failed the step,
    which is the wrong verdict about the right observation.
    """
    import numpy as np

    env, frames, log, annotator = settle
    empty, lit = np.zeros((0,), dtype=np.float32), np.full((8, 8, 4), 0.5, dtype=np.float32)
    frames.extend([empty, empty, lit, lit])
    frame, taken = env["settle_lit"](annotator, 8, "sphere")

    assert frame.shape == (8, 8, 3) and float(frame.max()) == 0.5
    assert taken == 3, "the frame that first carried light is the third, and the two before it were unwritten"
    assert log[-1]["frames_without_a_buffer"] == 2, "what the cold cache cost has to be in the record"


def test_a_buffer_at_the_wrong_resolution_is_still_a_crossed_annotator(settle):
    """The two products differ in resolution, so this is the check that catches a swap, and waiting cannot fix it."""
    import numpy as np

    env, frames, _, annotator = settle
    frames.append(np.full((16, 16, 4), 0.5, dtype=np.float32))
    with pytest.raises(AssertionError, match="not reading the product it was attached to"):
        env["settle_lit"](annotator, 8, "sphere")


def test_a_product_that_never_delivers_fails_saying_how_many_frames_carried_no_buffer(settle):
    """The failure has to distinguish a renderer that never started from a pass authored with no light in it."""
    env, _, _, annotator = settle
    with pytest.raises(AssertionError, match=r"6 consecutive frames \(6 of them with no buffer written at all"):
        env["settle_lit"](annotator, 8, "sphere")


def test_the_radiometric_probe_waits_for_its_plate_buffer_and_records_the_wait():
    """The same readiness rule in the probe whose every frame is a measurement.

    This one had no settle loop at all: it sliced the colour channels straight off whatever the annotator returned,
    so an unwritten buffer was an IndexError inside the fit rather than a wait, and the whole launch was lost.
    """
    import numpy as np

    reads, waits = [], []
    empty, lit = np.zeros((0,), dtype=np.float32), np.full((8, 8, 4), 0.25, dtype=np.float32)
    reads.extend([empty, empty, lit])
    env = {"np": np, "spec": {"settle_max_steps": 4, "res": 8}, "settle_frames": waits,
           "rep": types.SimpleNamespace(orchestrator=types.SimpleNamespace(
               step=lambda **kwargs: None, wait_until_complete=lambda: None)),
           "hdr": types.SimpleNamespace(get_data=lambda: reads.pop(0) if reads else empty)}
    _probe_settle("RADIOMETRY_SCRIPT", ["render"], env)

    frame = env["render"]()
    assert frame.shape == (8, 8, 3) and frame.dtype == np.float64
    assert waits == [3], "how many accumulated frames the buffer took belongs in the record beside the measurement"

    reads.append(np.full((16, 16, 4), 0.25, dtype=np.float32))
    with pytest.raises(AssertionError, match="not reading the product it was attached to"):
        env["render"]()
    with pytest.raises(AssertionError, match="wrote no buffer in 4 accumulated frame"):
        env["render"]()


def test_no_warp_kernel_is_declared_in_a_cell_the_checkpoint_magic_executes():
    """A checkpointed cell body is exec'd, and Warp will not build a kernel whose source is not in a file.

    The magic compiles the body from a string so that no line of a step is re-indented by its guard, which means
    the body has no source file. Warp needs one and says so: "Directly evaluating Warp code defined as a string
    using exec() is not supported". Kernels are declared in `src/warp_geometry.py`, which is also what archives
    them with the run that launched them.
    """
    kernels = [index for index, _kind, source in nbsource.cells() if "@wp.kernel" in source]
    module_cell, _ = nbsource.cell_containing("GEOMETRY_KERNELS_SCRIPT = ")
    assert kernels == [module_cell], \
        f"@wp.kernel appears in cell(s) {[c for c in kernels if c != module_cell]}; kernels belong in the archived module"
    module = nbsource.embedded_script("GEOMETRY_KERNELS_SCRIPT")[1]
    for name in ("face_area_and_normal", "normal_validity", "weld_candidates", "ray_first_hit"):
        assert f"def {name}(" in module, f"{name} is launched from the notebook and has to be declared in the module"
    _, collider_cell = nbsource.cell_containing("collider levels of detail authored")
    assert "wp.launch(warp_geometry_mod.ray_first_hit" in collider_cell, \
        "the collider reference launches the module's ray query, which is the only copy of it that can be built"


def test_the_readiness_gate_scores_brightness_without_truncating_it():
    """An integer truncation of the brightest channel scores a dim frame as an unlit one, forever.

    The capture script's sibling gate has always compared as a float. The latency probe's did not, and the first
    launch to reach it held a fixed view for sixty frames with streaming idle, returned the same digest every
    time, and counted none of them.
    """
    probe = nbsource.embedded_script("LATENCY_PROBE")[1]
    assert "int(frame[..., :3].max()) > 0" not in probe, \
        "the readiness gate truncates the brightness it tests, so any frame under one scores as unlit"
    assert 'brightest = float(np.asarray(frame[..., :3]).max()) if frame.size else 0.0' in probe, \
        "the gate has to measure the brightness it decides on"
    assert '"brightest": brightest' in probe, \
        "and record it, or the next failure of this kind is again a verdict with no measurement behind it"


def test_a_probe_that_dies_before_its_record_exits_non_zero():
    """Kit logs an exception out of module level and shuts down with status zero, which reads as success."""
    probe = nbsource.embedded_script("LATENCY_PROBE")[1]
    assert "atexit.register(_exit_with_truth)" in probe and "PROBE_COMPLETED = False" in probe, \
        "nothing makes the probe's exit status disagree with a failure that Kit swallowed"
    record_write = probe.index('os.replace(tmp, spec["record_path"])')
    assert probe.index("PROBE_COMPLETED = True") > record_write, \
        "the completion flag has to be set after the record is on disk, not before it"
    assert "import atexit" in probe and "import sys" in probe, \
        "the exit hook needs its imports at the top of the script the container runs"


def test_the_readiness_failure_names_which_of_its_three_ways_it_failed():
    """A frame that never lights, one that never settles and one that settles too early need different work."""
    probe = nbsource.embedded_script("LATENCY_PROBE")[1]
    gate = probe[probe.index("def wait_for_residency"):]
    for evidence in ("no frame carried any light", "the pixels settled before the assets did",
                     "the pixels never stopped changing at a held view"):
        assert evidence in gate, f"the readiness failure cannot say {evidence!r}, so it will assert the likeliest cause again"


def test_no_render_product_reaches_the_path_tracer_without_rendering_in_real_time_first():
    """A render product path-traces exactly zero until it has completed one real-time frame.

    Measured by `assets/render_aov_diag.sh` on the launch that failed: under PathTracing the rgb, LdrColor and
    HdrColor annotators of one product all came back full size and full of zeros while the depth and normal
    annotators of that same product carried the asset, and under RaytracedLighting every one of them carried it.
    Sample counts, subframe counts and the denoiser were varied and changed nothing. One real-time step through
    the product fixes it, and the condition is per product rather than per process: a product created after
    another has path-traced light is black again until it too has been stepped.

    The probe creates three products on purpose, so every one of the three creations is checked here.
    """
    probe = nbsource.embedded_script("LATENCY_PROBE")[1]
    creations = [index for index in range(len(probe)) if probe.startswith("rp, rgb_annot, hdr_annot = make_products()", index)]
    assert len(creations) == 3, \
        f"the probe creates {len(creations)} render product(s); this test knows about the readiness, launch and steady ones"
    for index in creations:
        following = probe[index:index + 400]
        assert "prime_for_path_tracing(" in following, \
            ("a render product is created and handed straight to the path tracer here, which writes nothing into "
             f"a product that has not rendered in real time first: ...{' '.join(following[:200].split())}...")
    assert "def prime_for_path_tracing" in probe and "rep.settings.set_render_rtx_realtime()" in probe, \
        "priming has to actually render in real time; applying the recipe by another name would not"


def test_the_first_path_traced_frame_of_a_primed_product_has_to_carry_light():
    """The defect is silent: a full-size buffer of zeros, a completed step, and no Kit record at all.

    Without a bar at the first path-traced frame it surfaces four minutes later as a readiness gate that timed
    out, which is a symptom of it and points at the wrong thing. The launch's first accumulation is the frame
    that has to say so, because it is the first path-traced frame of the launch's own product.
    """
    probe = nbsource.embedded_script("LATENCY_PROBE")[1]
    assert "def require_light" in probe, "nothing checks that the path tracer resumed writing after priming"
    assert 'require_light(first_frame, "the launch\'s first accumulation", launch_product_generation)' in probe, \
        "the launch's first accumulation is not checked, so a black cold frame would be timed and recorded as one"
    assert '"priming": {"products": priming_log' in probe, \
        "the record has to carry the real-time frames that preceded the launch's first accumulation"


def test_the_priming_bound_is_a_knob_the_probe_is_given():
    """Like every other number the probes obey, including the ones measured rather than chosen."""
    probe = nbsource.embedded_script("LATENCY_PROBE")[1]
    assert '"prime_max_steps"' in probe, "the probe carries no bound on priming, so it would define its own"
    assert 'spec["prime_max_steps"]' in probe, "the bound has to be read from the spec rather than defaulted"
    _, knobs = nbsource.cell_containing("RENDER_PRIME_MAX_STEPS = knob(")
    assert "RENDER_PRIME_MAX_STEPS" in knobs, "the bound is not a knob, so it is not in the frozen configuration"
    # Three launchers hand out a spec and all three create render products, so all three have to prime them.
    handed = [index for index, source in nbsource.code_cells() if '"prime_max_steps": RENDER_PRIME_MAX_STEPS' in source]
    assert len(handed) == 3, f"{len(handed)} of the three launchers pass the priming bound, so one builds products it cannot prime"
    for script, config in (("CAPTURE_SCRIPT", "CFG"), ("SWEEP_SCRIPT", "spec")):
        source = nbsource.embedded_script(script)[1]
        assert "def prime_for_path_tracing" in source and f'{config}["prime_max_steps"]' in source, \
            f"{script} does not prime the products it creates from its own bound, and a path tracer writes nothing into an unprimed one"
