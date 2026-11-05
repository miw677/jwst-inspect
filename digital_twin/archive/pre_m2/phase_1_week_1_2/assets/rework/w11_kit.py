#!/usr/bin/env python3
"""W11: a minimal Kit application, declared extension lists, and a clean-start bar.

The run log carries about 1,600 error-severity Kit records and 144 tracebacks. They reduce to one root cause with
four downstream symptoms, repeated once per Kit startup: the Jupyter kernel exports
MPLBACKEND=module://matplotlib_inline.backend_inline, the container inherits it, matplotlib refuses the value at
import, and that kills isaacsim.core.experimental.objects, which cascades into Capsule, Camera,
SUPPORTED_LIDAR_CONFIGS and Trajectory import failures in four Isaac extensions no step here uses.

Three changes, in order of what they fix:

1. The leaked variable is cleared where every contained step is launched, so the cascade cannot start.
2. The steps start Kit from an application configuration this run authors, holding the extensions rendering,
   capture, validation and physics actually need instead of the stock experience's full robotics stack. The
   settings that govern render results are declared in the same table the file is generated from and read back
   out of Carbonite after startup, so "fewer extensions, same renders" is measured rather than asserted.
3. Every launch declares which extensions it requires and which it can do without. A missing required extension
   fails the launch naming it; missing optional ones are summarised in one line. The error-severity records and
   tracebacks each launch emitted are counted where every child's output already passes, and a clean-start bar
   reads the total.
"""


def _knobs(nb):
    """The Kit application knobs, beside the validator knobs they generalise."""
    nb.sub(
        '''VALIDATOR_EXTENSIONS = knob("VALIDATOR_EXTENSIONS", "omni.asset_validator.core", source_note="comma-separated Kit extensions the validation app enables before stage analysis; the app aborts if one cannot be enabled")''',
        '''VALIDATOR_EXTENSIONS = knob("VALIDATOR_EXTENSIONS", "omni.asset_validator.core", source_note="comma-separated Kit extensions the validation app enables before stage analysis; the app aborts if one cannot be enabled")
# Kit application knobs. Every contained step starts from one application configuration this run authors, and
# these are the four decisions that configuration makes: which file to start from, what must be enabled, what may
# be missing, and how much error-severity output a start may produce and still count as clean.
KIT_APP_VERSION = knob("KIT_APP_VERSION", "1.0.0", source_note="version of the generated dt_p1_minimal.kit experience. Kit parses this as semver and refuses the extension outright when it is not, which is what a run id in this field cost one submission; the run identity travels in the file's description, its contract and its registry row")
KIT_EXPERIENCE = knob("KIT_EXPERIENCE", "authored", source_note="authored starts every step from interface/dt_p1_minimal.kit, written by section 5.9 from the declared extension and settings tables; any other value is used as a path verbatim, which is the one-knob way back to the stock /isaac-sim/apps/isaacsim.exp.base.python.kit for a comparison or a bisect")
KIT_REQUIRED_EXTENSIONS = knob("KIT_REQUIRED_EXTENSIONS", "omni.hydra.rtx,omni.replicator.core,omni.syntheticdata,omni.usd,omni.warp.core,omni.kit.loop-isaac", source_note="extensions every contained step is verified to have enabled before it measures anything: the RTX delegate, the render-product and annotator layer, the annotator graph, the USD context, Warp, and the deterministic run loop. A step that cannot enable one of these fails at startup naming it, because the alternative is an assertion failure minutes later inside whichever call needed it first")
KIT_OPTIONAL_EXTENSIONS = knob("KIT_OPTIONAL_EXTENSIONS", "omni.kit.material.library", source_note="extensions a step enables if the container has them and continues without if it does not; their absence is summarised in one line per launch rather than a traceback each. The material library is here because isaacsim.core.api itself declares it optional and only the OmniGlass authoring path reads it, which nothing in Phase 1 does")
KIT_ERROR_RECORDS_MAX = knob("KIT_ERROR_RECORDS_MAX", 0, int, units="records", source_note="error-severity or fatal-severity Kit log records tolerated across every governed launch of the run, outside the source allowlist below. Zero: an error-severity record is Kit saying something failed, and a run that ships with a known population of them has no way to notice a new one")
KIT_TRACEBACKS_MAX = knob("KIT_TRACEBACKS_MAX", 0, int, units="tracebacks", source_note="Python tracebacks tolerated in the output of governed launches; counted separately from log records because one failed extension import produces one traceback and several records, and the two numbers say different things about what broke")
KIT_ERROR_SOURCE_ALLOWLIST = knob("KIT_ERROR_SOURCE_ALLOWLIST", "", source_note="comma-separated Kit log sources (the bracketed origin in an [Error] [source] record) whose error-severity records do not count against the clean-start bar. Empty by design: the five extension-import failures this list would have held are fixed rather than allowlisted, and an entry here is a standing exemption that has to be argued for in the source note")
KIT_ERROR_SAMPLES = knob("KIT_ERROR_SAMPLES", 6, int, units="records", source_note="distinct error-severity sources sampled verbatim per launch into the clean-start report, so a failure names what it saw instead of only how much of it there was")''')

    nb.sub(
        '''                               "physics_dynamics=physics_dynamics_pass;"''',
        '''                               "physics_dynamics=physics_dynamics_pass;"
                               "kit_clean_start=kit_clean_start_pass;"''')
    nb.sub(
        '''ECHO_NOISE_REGEX = knob("ECHO_NOISE_REGEX", r"\\[Warning\\] \\[(?:carb|omni\\.|gpu\\.foundation)|\\[Error\\] \\[omni\\.ext\\.plugin\\]|Failed to startup python extension", source_note="child log lines matching this pattern are counted by the heartbeat instead of echoed (benign container startup noise would otherwise flood cell outputs); they remain verbatim in the log file")''',
        '''ECHO_NOISE_REGEX = knob("ECHO_NOISE_REGEX", r"\\[Warning\\] \\[(?:carb|omni\\.|gpu\\.foundation)", source_note="child log lines matching this pattern are counted by the heartbeat instead of echoed (benign container startup warnings would otherwise flood cell outputs); they remain verbatim in the log file. Error-severity records were suppressed from view here too until the clean-start bar in section 9.8 made their expected count zero: a display filter over the exact records a bar now forbids would hide the one thing worth seeing")''')


def _staging(nb):
    """The contract path, declared beside the run directories it lives in."""
    nb.sub(
        '''DIR_SRC = RUN_ROOT / "src"''',
        '''DIR_SRC = RUN_ROOT / "src"
# The Kit startup contract: one file, written in section 5.9, read by every contained step. The path is fixed here
# rather than passed through each step's own job JSON because gpu_step_cmd exports it into every container, which
# is what keeps a new contained step from having to remember to plumb it.
KIT_CONTRACT_PATH = DIR_INTERFACE / "kit_contract.json"''')


LEDGER = '''
# Kit writes its diagnostics to stdout, and every contained step's stdout arrives here, so this is the one place
# that sees every record any launch of this run emitted. Counting them here rather than inside each step is what
# lets the clean-start bar in section 9.8 cover launches that fail before their own reporting code runs, and what
# lets it cover the external render tool, whose Kit process this notebook does not configure.
KIT_LOG_LEDGER = []
KIT_LAUNCH_LOG = DIR_LOGS / "kit_launches.jsonl"
KIT_REPORT_PREFIX = "kit_app_report: "
_KIT_RECORD_RE = re.compile(r"\\[(Error|Fatal|Warning)\\]\\s+\\[([^\\]]+)\\]")

def kit_scan_line(ledger, line):
    """Record what one line of a child's output says about the health of the Kit application that wrote it."""
    if line.startswith(KIT_REPORT_PREFIX):
        try:
            ledger["reports"].append(json.loads(line[len(KIT_REPORT_PREFIX):]))
        except json.JSONDecodeError:
            ledger["unparsed_reports"] += 1
        return
    if line.lstrip().startswith("Traceback (most recent call last)"):
        ledger["tracebacks"] += 1
        return
    found = _KIT_RECORD_RE.search(line)
    if found is None:
        return
    severity, source = found.group(1).lower(), found.group(2)
    ledger[f"{severity}_records"] += 1
    if severity in ("error", "fatal"):
        ledger["sources"][source] = ledger["sources"].get(source, 0) + 1
        if len(ledger["samples"]) < KIT_ERROR_SAMPLES and not any(s["source"] == source for s in ledger["samples"]):
            ledger["samples"].append({"source": source, "line": line.strip()[:400]})

'''


def _ledger(nb):
    """Count Kit's own records where every child's output already passes, and journal one row per launch.

    The journal matters for resume: a step restored from a checkpoint launches nothing, so an in-memory ledger
    would leave a resumed run with no evidence about launches its first attempt measured. The rows are appended
    to a file under the run root, which survives the attempt that wrote them.
    """
    nb.sub("def run_streamed(cmd, timeout_s, env=None", LEDGER.lstrip("\n") + "def run_streamed(cmd, timeout_s, env=None")
    nb.sub(
        '''    lines = []
    def _reader():
        for line in proc.stdout:
            lines.append(line.rstrip())
            if on_line is not None:
                on_line(line.rstrip())
            else:
                logger.info(f"{label}| {line.rstrip()[:200]}")''',
        '''    lines = []
    kit = {"label": label, "attempt": globals().get("RUN_ATTEMPT", 1), "step": globals().get("CURRENT_STEP"),
           "started_utc": utc_now(), "error_records": 0, "fatal_records": 0, "warning_records": 0,
           "tracebacks": 0, "sources": {}, "samples": [], "reports": [], "unparsed_reports": 0}
    def _reader():
        for line in proc.stdout:
            lines.append(line.rstrip())
            kit_scan_line(kit, line.rstrip())
            if on_line is not None:
                on_line(line.rstrip())
            else:
                logger.info(f"{label}| {line.rstrip()[:200]}")''')
    nb.sub(
        '''    note(f"{label}: child exited {proc.returncode} after {round(time.time() - _t_child, 1)}s with {len(lines)} output line(s)" + (", timed out" if timed_out else ""))
    return proc.returncode, lines, timed_out''',
        '''    note(f"{label}: child exited {proc.returncode} after {round(time.time() - _t_child, 1)}s with {len(lines)} output line(s)" + (", timed out" if timed_out else ""))
    kit.update({"exit_code": proc.returncode, "timed_out": timed_out, "output_lines": len(lines),
                "wall_s": round(time.time() - _t_child, 2), "governed": bool(kit["reports"])})
    KIT_LOG_LEDGER.append(kit)
    with open(KIT_LAUNCH_LOG, "a") as _kit_journal:
        _kit_journal.write(json.dumps(kit, default=str) + "\\n")
    if kit["error_records"] or kit["fatal_records"] or kit["tracebacks"]:
        logger.warning(f"{label}: Kit emitted {kit['error_records']} error and {kit['fatal_records']} fatal record(s) and {kit['tracebacks']} traceback(s) from source(s) " + ", ".join(f"{s} x{n}" for s, n in sorted(kit["sources"].items(), key=lambda kv: -kv[1])[:4]))
    return proc.returncode, lines, timed_out''')


def _launch_env(nb):
    """Clear the leaked matplotlib backend and hand every container the startup contract.

    MPLBACKEND is exported by the Jupyter kernel, inherited by the child, and passed into the container. Inside,
    matplotlib rejects the inline backend at import; isaacsim.core.experimental.objects imports
    matplotlib.colors, so it fails; and four Isaac extensions that import from it fail after it. Five failures,
    one variable. It is cleared in the same place the conda and library-path variables are, for the same reason:
    a measurement container must not inherit the host's interactive session.
    """
    nb.sub(
        '''            "bash", "-c", f"unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH LD_LIBRARY_PATH VIRTUAL_ENV; export CUDA_VISIBLE_DEVICES={device_uuid or device_index}; {inner}"]''',
        '''            "bash", "-c", f"unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH LD_LIBRARY_PATH VIRTUAL_ENV MPLBACKEND MPLCONFIGDIR; export CUDA_VISIBLE_DEVICES={device_uuid or device_index}; export DT_P1_KIT_CONTRACT='{KIT_CONTRACT_PATH}'; {inner}"]''')
    nb.sub(
        '''        "bash", "-c", f'unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH LD_LIBRARY_PATH VIRTUAL_ENV; /isaac-sim/python.sh "{capture_script_path}"',''',
        '''        "bash", "-c", f'unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH LD_LIBRARY_PATH VIRTUAL_ENV MPLBACKEND MPLCONFIGDIR; export DT_P1_KIT_CONTRACT="{KIT_CONTRACT_PATH}"; /isaac-sim/python.sh "{capture_script_path}"',''')


KIT_APP_CELL = r'''TEL.set_phase("5.9 kit application")
# The application every contained Kit step starts from, and the contract each one verifies its own start against.
#
# The stock experience (isaacsim.exp.base.python.kit) loads the whole Isaac Sim stack: manipulators, wheeled
# robots, motion generation, lidar and radar sensors, the editor UI and its menus. Nothing in Phase 1 renders,
# captures, validates or simulates through any of that, and four of those extensions were the ones failing to
# import on every startup of the previous run. The application below lists what these steps actually use.
#
# Fewer extensions must not mean different renders, so the settings are not left to whatever the reduced app
# defaults to. The table is the stock experience's own values for everything that reaches the renderer, the
# fabric scene delegate, the material warm-up or the stage's units and up axis; the file is generated from the
# table, and section 5.9's contract makes each contained step read the same settings back out of Carbonite after
# startup and fail on a disagreement. That is what turns "equivalent to the stock app" into a measurement.
KIT_APP_EXTENSIONS = [
    ("omni.hydra.rtx", "the RTX hydra delegate every render product renders through"),
    ("omni.kit.renderer.core", "the renderer and device layer Kit initialises the GPU through"),
    ("omni.replicator.core", "render products, annotators and the orchestrator the probe, capture and sweep steps drive"),
    ("omni.syntheticdata", "the annotator graph behind the rgb, depth and semantic outputs"),
    ("omni.usd", "the USD context every step opens its stage in"),
    ("omni.usd.schema.semantics", "the Semantics schema the capture step reads class labels through"),
    ("omni.kit.usd.mdl", "MDL resolution for the authored OmniPBR tier beside UsdPreviewSurface"),
    ("omni.warp.core", "Warp, which omni.replicator.core and the physics extensions both require"),
    ("isaacsim.simulation_app", "the launcher's own extension, which SimulationApp is the front end of"),
    ("isaacsim.core.api", "the SimulationContext the contained physics step steps the scene with"),
    ("isaacsim.core.utils", "the stage and prim utilities isaacsim.core.api resolves through"),
    ("isaacsim.storage.native", "asset-path resolution for the Isaac extensions"),
    ("omni.isaac.core_archive", "the pinned Python packages the Isaac extensions import"),
    ("omni.kit.loop-isaac", "the deterministic run loop Isaac Sim advances the timeline with"),
    ("omni.physx", "PhysX itself"),
    ("omni.physics.physx", "the physics interface layer above PhysX"),
    ("omni.physics.stageupdate", "the stage-update hook a simulation step runs through"),
    ("omni.physx.tensors", "the tensor API the dynamics step reads body state with"),
    ("omni.physx.commands", "the commands the collider authoring path issues"),
]
# asserted=True means every contained step reads this setting back after startup and fails if Kit does not hold
# the declared value. The asserted set is the settings that change what a frame looks like or what a unit means;
# the rest are declared, generated into the file and recorded in each launch's report without a bar.
KIT_APP_SETTINGS = [
    {"key": "app.name", "value": "JWST-DT-Phase1", "asserted": False, "why": "names this application in Kit's own logs, so a log line can be attributed to it rather than to a stock experience"},
    {"key": "app.version", "value": "6.0.1", "asserted": False, "why": "the Isaac Sim build in CAPTURE_CONTAINER; a mismatch here would mean the container was swapped without the app being revisited"},
    {"key": "app.vulkan", "value": True, "asserted": False, "why": "explicit rather than platform-inferred, as the stock experience does; the RTX shader cache extension is selected on this setting"},
    {"key": "app.settings.persistent", "value": False, "asserted": False, "why": "settings do not persist across runs, so nothing a previous run left in a user settings file can change what this one renders"},
    {"key": "app.useFabricSceneDelegate", "value": True, "asserted": True, "why": "the scene delegate the stock experience renders through; switching it silently changes both frame times and the pixels, which is the single largest way a reduced app could invalidate the benchmark"},
    {"key": "app.settings.fabricDefaultStageFrameHistoryCount", "value": 3, "asserted": True, "why": "omni.syntheticdata needs three frames of fabric history for its annotators; one is a class of empty or stale annotator output that surfaces as a black frame with no error"},
    {"key": "app.asyncRendering", "value": False, "asserted": True, "why": "synchronous rendering, so a frame the probe times is a frame that finished; asynchronous rendering makes every latency number in section 8.3 a lower bound on nothing in particular"},
    {"key": "app.asyncRenderingLowLatency", "value": False, "asserted": False, "why": "the other half of the asynchronous rendering pair, off for the same reason"},
    {"key": "app.gatherRenderResults", "value": True, "asserted": False, "why": "the stock value; prevents cross-render-product artifacts when more than one product is attached, which the material plates and the BRDF probe both do"},
    {"key": "app.content.emptyStageOnStart", "value": True, "asserted": False, "why": "every step opens or authors its own stage, so the app starts on an empty one"},
    {"key": "app.file.ignoreUnsavedStage", "value": True, "asserted": False, "why": "shutdown never blocks on an unsaved-stage prompt in a batch container"},
    {"key": "app.fastShutdown", "value": True, "asserted": False, "why": "the stock value; the process exits without unwinding extensions, which is safe because every artifact is written and flushed before close"},
    {"key": "app.enableDeveloperWarnings", "value": False, "asserted": False, "why": "the stock value; developer warnings are noise about extension authoring, not about this asset"},
    {"key": "app.hangDetector.enabled", "value": True, "asserted": False, "why": "kept on, as the stock experience has it, so a wedged frame is reported rather than absorbed by the step timeout"},
    {"key": "app.hangDetector.timeout", "value": 120, "asserted": False, "why": "the stock timeout; a cold shader compile on this asset runs long but not this long"},
    {"key": "app.runLoops.main.rateLimitEnabled", "value": False, "asserted": False, "why": "no end-of-frame sleep, so a measured frame time is work and not a rate limiter"},
    {"key": "app.runLoops.main.manualModeEnabled", "value": True, "asserted": False, "why": "the step drives the loop; dt is what the caller asked for rather than wall clock"},
    {"key": "app.player.useFixedTimeStepping", "value": False, "asserted": False, "why": "the stock value, paired with manual mode above"},
    {"key": "app.events.qualifiedNames", "value": True, "asserted": False, "why": "the stock value; the carb events 2.0 observation API the replicator orchestrator uses expects it"},
    {"key": "app.renderer.skipWhileMinimized", "value": False, "asserted": False, "why": "there is no window to minimise, and the stock python experience sets it for the same reason"},
    {"key": "app.renderer.sleepMsOnFocus", "value": 0, "asserted": False, "why": "no throttling on focus in a headless container"},
    {"key": "app.renderer.sleepMsOutOfFocus", "value": 0, "asserted": False, "why": "no throttling out of focus either; a throttled frame would be timed as a slow one"},
    {"key": "renderer.asyncInit", "value": True, "asserted": False, "why": "the stock value; the renderer initialises without blocking startup, and the readiness conditions in section 8.3 are what decide when it is actually usable"},
    {"key": "renderer.gpuEnumeration.glInterop.enabled", "value": False, "asserted": False, "why": "the stock value; there is no OpenGL interop to enumerate here and enumerating it costs startup time"},
    {"key": "rtx.hydra.mdlMaterialWarmup", "value": True, "asserted": True, "why": "MDL shaders begin compiling before a delegate exists. The renderer benchmark's cold, cache-warm and steady-state distributions are distributions of exactly this work, so the setting is part of what section 8.3 measures rather than an incidental default"},
    {"key": "rtx.hydra.supportMultiTickRate", "value": True, "asserted": False, "why": "the stock value; harmless with one render product per tick and required if a step ever attaches more"},
    {"key": "rtx.rendering.perSensorTickTlas", "value": True, "asserted": False, "why": "the stock value, paired with multi-tick rendering above"},
    {"key": "rtx.post.dlss.execMode", "value": 0, "asserted": False, "why": "the stock value; no upscaler runs in a path-traced reference render, and its mode is pinned rather than left to a default that could change between builds"},
    {"key": "rtx-transient.dlssg.enabled", "value": False, "asserted": True, "why": "frame generation invents frames between rendered ones. In a synthetic-data pipeline an invented frame is a fabricated measurement, which is why the stock experience disables it and why this one asserts it"},
    {"key": "omni.replicator.asyncRendering", "value": False, "asserted": True, "why": "the replicator half of synchronous rendering: an annotator read must return the frame the step asked for, not whichever one was ready"},
    {"key": "exts.\"omni.kit.renderer.core\".present.enabled", "value": False, "asserted": False, "why": "the stock value; nothing is presented to a surface in a headless container, and presenting is a known multi-GPU stability problem"},
    {"key": "exts.\"omni.usd\".locking.onClose", "value": False, "asserted": False, "why": "the stock value; closing a stage does not take a lock, which is what keeps stage close off the critical path between the lanes"},
    {"key": "foundation.verifyOsVersion.enabled", "value": False, "asserted": False, "why": "the stock value; the OS check reports a supported-platform warning on this cluster image and decides nothing"},
    {"key": "telemetry.enableAnonymousAppName", "value": False, "asserted": False, "why": "off. The stock experience reports anonymous usage telemetry and this application deliberately does not: omni.kit.telemetry is not among its extensions, and a measurement container that opens a network connection nobody asked for is a variable in the run"},
    {"key": "telemetry.enableAnonymousData", "value": False, "asserted": False, "why": "off, for the same reason"},
    {"key": "persistent.app.stage.upAxis", "value": "Z", "asserted": True, "why": "the contract's up axis. Every landmark measurement, every frame and every camera pose in this notebook is expressed in a Z-up stage, and a Y-up default would rotate the observatory rather than fail"},
    {"key": "persistent.simulation.defaultMetersPerUnit", "value": 1.0, "asserted": True, "why": "the contract's unit. The scale study reports metres per unit against this, so a different default would move the answer rather than the question"},
    {"key": "persistent.omni.replicator.captureOnPlay", "value": True, "asserted": True, "why": "the stock default the steps then deliberately turn off through set_capture_on_play(False), so that captures happen when a step asks and not when the timeline moves. Asserting the default here is what makes that later write a real change rather than a no-op"},
    {"key": "persistent.physics.resetOnStop", "value": True, "asserted": False, "why": "the stock value; physics state resets on stop, which is what makes the rest, load and conservation windows independent of each other"},
    {"key": "persistent.physics.visualizationDisplayJoints", "value": False, "asserted": False, "why": "the stock value; no joint visualisation work in a headless physics step"},
    {"key": "persistent.renderer.startupMessageDisplayed", "value": True, "asserted": False, "why": "the stock value; suppresses a first-run popup that has nothing to display to"},
    {"key": "persistent.resourcemonitor.timeBetweenQueries", "value": 100, "asserted": False, "why": "the stock value; the resource monitor polls at a rate that does not compete with the render loop"},
    {"key": "persistent.UJITSO.geometry", "value": False, "asserted": False, "why": "the stock value; the geometry cache stays off so a mesh is processed as authored on every launch, which is what makes the cold and cache-warm launch distributions mean what they say"},
    {"key": "persistent.omnihydra.parallelHydraSprimSync", "value": True, "asserted": False, "why": "the stock value; materials sync in parallel inside Hydra"},
]


def kit_setting_path(key):
    """The Carbonite settings path one .kit settings key writes, honouring quoted segments.

    A key like exts."omni.usd".locking.onClose names four levels, not five: the dot inside the quoted segment is
    part of the extension's name. Splitting on every dot yields /exts/omni/usd/locking/onClose, a path nothing
    writes and nothing reads, and every readback against it would agree with itself and prove nothing. This is
    the whole reason the paths are derived rather than typed twice: the file and the readback cannot disagree
    about which setting they mean.
    """
    parts, current, quote = [], "", ""
    for character in key:
        if quote:
            if character == quote:
                quote = ""
            else:
                current += character
        elif character in "\"'":
            quote = character
        elif character == ".":
            parts.append(current)
            current = ""
        else:
            current += character
    parts.append(current)
    assert not quote, f"settings key {key!r} has an unterminated quoted segment"
    assert all(parts), f"settings key {key!r} has an empty path segment"
    return "/" + "/".join(parts)


def kit_toml_value(value):
    """One declared setting value as the TOML literal Carbonite's own parser reads back."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(kit_toml_value(v) for v in value) + "]"
    return json.dumps(str(value))


# The extension search folders, verbatim from the stock experience. This block is the one part of the file that is
# not generated from the table above: '++' is Carbonite's append-to-array key rather than a setting name, and an
# application that cannot find /isaac-sim/exts does not start at all, so it is carried literally.
KIT_APP_EXT_FOLDERS = """[settings.app.exts.folders]
'++' = [
    "${app}",
    "${app}/../exts",
    "${app}/../extscache",
    "${app}/../extsUser",
    "${app}/../extsDeprecated",
]"""

kit_app_lines = [
    "# Generated by phase1_weeks1_2.ipynb section 5.9. Do not edit: the extension list and every setting below come",
    f"# from KIT_APP_EXTENSIONS and KIT_APP_SETTINGS in that cell, and run {RUN_ID} reads the asserted settings back",
    "# out of Carbonite after startup and fails on a disagreement.",
    "",
    "[package]",
    'title = "JWST Digital Twin Phase 1"',
    f'description = "Minimal Isaac Sim application for the Phase 1 render, capture, validation and physics steps, generated by run {RUN_ID}"',
    # Kit parses this field as semver and refuses the extension when it is anything else, so the run identity lives
    # in the description and in the contract beside it rather than here.
    f'version = "{KIT_APP_VERSION}"',
    'keywords = ["experience", "app", "usd", "isaacsim"]',
    "",
    "[dependencies]",
]
kit_app_lines += [f'"{extension}" = {{}}  # {why}' for extension, why in KIT_APP_EXTENSIONS]
kit_app_lines += ["", "[settings]"]
kit_app_lines += [f'{setting["key"]} = {kit_toml_value(setting["value"])}  # {setting["why"]}' for setting in KIT_APP_SETTINGS]
kit_app_lines += ["", KIT_APP_EXT_FOLDERS, ""]
kit_app_text = "\n".join(kit_app_lines)

_kit_setting_paths = [kit_setting_path(s["key"]) for s in KIT_APP_SETTINGS]
assert len(_kit_setting_paths) == len(set(_kit_setting_paths)), \
    f"two declared settings resolve to one Carbonite path: {sorted({p for p in _kit_setting_paths if _kit_setting_paths.count(p) > 1})}"
assert all(s["why"] for s in KIT_APP_SETTINGS), "every declared setting states why this application sets it"
kit_experience_authored = DIR_INTERFACE / "dt_p1_minimal.kit"
atomic_write_text(kit_experience_authored, kit_app_text, producer="5.9 kit application",
                  note="minimal Kit application configuration: the extensions the render, capture, validation and physics steps use, and the stock experience's render-relevant settings")
KIT_EXPERIENCE_PATH = str(kit_experience_authored) if KIT_EXPERIENCE == "authored" else KIT_EXPERIENCE

# The contract. One file, exported into every container by gpu_step_cmd, read by src/kit_app.py at startup.
KIT_REQUIRED_LIST = [e.strip() for e in KIT_REQUIRED_EXTENSIONS.split(",") if e.strip()]
KIT_OPTIONAL_LIST = [e.strip() for e in KIT_OPTIONAL_EXTENSIONS.split(",") if e.strip()]
KIT_ERROR_SOURCE_LIST = [s.strip() for s in KIT_ERROR_SOURCE_ALLOWLIST.split(",") if s.strip()]
assert not (set(KIT_REQUIRED_LIST) & set(KIT_OPTIONAL_LIST)), \
    f"extension(s) declared both required and optional: {sorted(set(KIT_REQUIRED_LIST) & set(KIT_OPTIONAL_LIST))}; one of the two lists decides what happens when it is missing, and both cannot"
_app_extension_names = {e for e, _ in KIT_APP_EXTENSIONS}
assert set(KIT_REQUIRED_LIST) <= _app_extension_names, \
    f"required extension(s) the application does not depend on: {sorted(set(KIT_REQUIRED_LIST) - _app_extension_names)}; requiring an extension the app never asks for makes the step depend on whatever else happened to pull it in"
kit_contract = {
    "run_id": RUN_ID, "generated_utc": utc_now(), "experience": KIT_EXPERIENCE_PATH,
    "experience_authored": str(kit_experience_authored), "experience_sha256": sha256_file(kit_experience_authored),
    "experience_source": "authored" if KIT_EXPERIENCE == "authored" else "knob override",
    "required_extensions": KIT_REQUIRED_LIST, "optional_extensions": KIT_OPTIONAL_LIST,
    "settings_expected": [{"path": kit_setting_path(s["key"]), "key": s["key"], "value": s["value"]} for s in KIT_APP_SETTINGS if s["asserted"]],
    "settings_declared": [{"path": kit_setting_path(s["key"]), "key": s["key"], "value": s["value"]} for s in KIT_APP_SETTINGS],
    "report_prefix": KIT_REPORT_PREFIX,
}
atomic_write_text(KIT_CONTRACT_PATH, json.dumps(kit_contract, indent=2, default=str), producer="5.9 kit application",
                  sources=[kit_experience_authored], note="Kit startup contract: the application file, the required and optional extension lists, and the settings every contained step reads back")
write_container_script(DIR_SRC / "kit_app.py", KIT_APP_SCRIPT, producer="5.9 kit application",
                       note="the single Kit startup path every contained step uses: one application configuration, declared extension lists, one settings readback")
kit_app_df = dframe("kit_app_settings", [{"setting": kit_setting_path(s["key"]), "value": s["value"], "asserted": s["asserted"]} for s in KIT_APP_SETTINGS])
print(f"5.9 Kit application: {len(KIT_APP_EXTENSIONS)} extension dependencies against the stock experience's 122, "
      f"{len(KIT_APP_SETTINGS)} declared setting(s) of which {sum(1 for s in KIT_APP_SETTINGS if s['asserted'])} are read back and asserted at every startup; "
      f"experience {Path(KIT_EXPERIENCE_PATH).name} ({kit_contract['experience_source']}) sha {kit_contract['experience_sha256'][:16]}; "
      f"required {', '.join(KIT_REQUIRED_LIST)}; optional {', '.join(KIT_OPTIONAL_LIST) or 'none'}")
display(kit_app_df.to_pandas()[kit_app_df.to_pandas()["asserted"]][["setting", "value"]].reset_index(drop=True))
'''



# The body of src/kit_app.py, kept out of the cell text below so the notebook can hold it in an r''' literal while
# the script itself uses ordinary """ docstrings.
KIT_APP_BODY = '''"""Start Kit from this run's declared application configuration and prove the start was clean.

Reads its contract from DT_P1_KIT_CONTRACT, which gpu_step_cmd exports into every container. Nothing here decides
anything about the asset: it decides whether the application this step is about to measure through started the
way the run declared it would.
"""
import json
import os
import time

CONTRACT = json.loads(open(os.environ["DT_P1_KIT_CONTRACT"]).read())
PREFIX = CONTRACT["report_prefix"]


def _differs(held, declared):
    """True when a readback disagrees with a declared value: numbers numerically, booleans as booleans, rest as text."""
    if isinstance(declared, bool) or isinstance(held, bool):
        return bool(held) != bool(declared)
    if isinstance(declared, (int, float)) and isinstance(held, (int, float)):
        return abs(float(held) - float(declared)) > 1e-9
    return str(held) != str(declared)


def start(config, tag, require_extra=(), optional_extra=()):
    """Start the application for one step and return (app, report).

    The required extensions are the ones the step cannot measure anything without. If one is not enabled the
    launch fails here, naming it, instead of failing minutes later inside the first call that needed it. The
    optional ones may be absent, and their absence is summarised in a single line rather than a traceback each,
    which is the difference between a readable run log and the sixteen repeated import cascades this replaces.

    The renderer and the sample count still arrive through the launch config rather than through a settings write
    after startup: opening a stage re-applies the /rtx-defaults branch over /rtx, so a render mode written before
    the stage open is discarded without a diagnostic.
    """
    from isaacsim import SimulationApp

    launch = {"headless": True}
    launch.update(config)
    started = time.time()
    app = SimulationApp(launch, experience=CONTRACT["experience"])
    startup_s = round(time.time() - started, 3)

    import carb.settings
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()

    def enabled(extension):
        return bool(manager.is_extension_enabled(extension)) or bool(manager.set_extension_enabled_immediate(extension, True))

    required = list(dict.fromkeys(list(CONTRACT["required_extensions"]) + list(require_extra)))
    optional = [e for e in dict.fromkeys(list(CONTRACT["optional_extensions"]) + list(optional_extra)) if e not in required]
    required_missing = [e for e in required if not enabled(e)]
    optional_missing = [e for e in optional if not enabled(e)]

    settings = carb.settings.get_settings()
    readback, drift = {}, []
    for expected in CONTRACT["settings_expected"]:
        held = settings.get(expected["path"])
        readback[expected["path"]] = held
        if _differs(held, expected["value"]):
            drift.append(f"{expected['path']} holds {held!r} against the declared {expected['value']!r}")
    try:
        extensions_enabled = sum(1 for e in manager.get_extensions() if e.get("enabled"))
    except Exception as failure:
        extensions_enabled = f"unavailable: {failure}"

    report = {"tag": tag, "experience": CONTRACT["experience"], "experience_sha256": CONTRACT["experience_sha256"],
              "experience_source": CONTRACT["experience_source"], "startup_s": startup_s,
              "extensions_enabled": extensions_enabled, "required": required, "required_missing": required_missing,
              "optional": optional, "optional_missing": optional_missing, "settings_readback": readback,
              "settings_drift": drift, "launch_config": {k: str(v) for k, v in sorted(launch.items())}}
    print(PREFIX + json.dumps(report, sort_keys=True, default=str), flush=True)
    if optional_missing:
        print(f"kit_app {tag}: {len(optional_missing)} optional extension(s) unavailable, continuing without: {', '.join(optional_missing)}", flush=True)
    print(f"kit_app {tag}: started in {startup_s}s from {os.path.basename(CONTRACT['experience'])} with {extensions_enabled} extension(s) enabled, "
          f"{len(required)} required present, {len(CONTRACT['settings_expected'])} setting(s) verified", flush=True)
    assert not required_missing, (
        f"required Kit extension(s) not enabled in this container: {', '.join(required_missing)}. "
        "This step measures through them, so a launch without them would produce numbers about something else")
    assert not drift, (
        "the application settings this run declares are not the settings Kit holds after startup: " + "; ".join(drift) +
        ". Every render measurement in this run assumes the declared values, so the disagreement is the finding")
    return app, report
'''

KIT_APP_SCRIPT_CELL = (
    "# The startup path every contained Kit step takes. It is written once, into this run's src/, and imported by\n"
    "# the probe, capture, sweep, physics, validator, BRDF and radiometry scripts, so the application\n"
    "# configuration, the extension lists and the settings readback have one definition rather than seven that\n"
    "# drift apart. Nothing in it is parameterized by this cell: it reads the contract section 5.9 writes, so the\n"
    "# file is byte-identical between runs whose contract is identical.\n"
    "KIT_APP_SCRIPT = r'''" + KIT_APP_BODY + "'''\n")


def _app_cells(nb):
    """Section 5.9: the generated application file, the startup contract, and the shared startup module."""
    nb.insert_after(
        'class _EchoHandler(logging.Handler):',
        [("markdown", "## 5.9 Minimal Kit Application & Startup Contract\n"
                      "\n"
                      "Task G1-06 support [environment control]. Every contained step starts Isaac Sim from one application "
                      "configuration this run authors, rather than from the stock experience that loads the full robotics and "
                      "editor stack. The extension list is what the render, capture, validation and physics steps use; the "
                      "settings are the stock experience's own values for everything that reaches the renderer, the fabric "
                      "scene delegate, MDL warm-up or the stage's units, so a smaller application cannot quietly become a "
                      "different one. The file is generated from the declared table, and the contract written beside it makes "
                      "each step read the asserted settings back out of Carbonite after startup and fail on a disagreement.\n"),
         ("code", KIT_APP_SCRIPT_CELL),
         ("code", KIT_APP_CELL)])


def _scripts(nb):
    """Route all seven contained Kit launches through the shared startup module."""
    # 7.1.6.1 BRDF calibration probe.
    nb.sub(
        '''from isaacsim import SimulationApp
sim = SimulationApp({"headless": True, "width": int(spec["sphere_res"]), "height": int(spec["sphere_res"]),
                     "renderer": spec["render_mode"], "samples_per_pixel_per_frame": 1})''',
        '''import kit_app
sim, kit_report = kit_app.start({"width": int(spec["sphere_res"]), "height": int(spec["sphere_res"]),
                                 "renderer": spec["render_mode"], "samples_per_pixel_per_frame": 1}, "brdf_probe")''')
    # 7.4.4 radiometric response calibration.
    nb.sub(
        '''from isaacsim import SimulationApp
sim = SimulationApp({"headless": True, "width": int(spec["res"]), "height": int(spec["res"]),
                     "renderer": spec["render_mode"], "samples_per_pixel_per_frame": int(spec["spp"])})''',
        '''import kit_app
sim, kit_report = kit_app.start({"width": int(spec["res"]), "height": int(spec["res"]),
                                 "renderer": spec["render_mode"], "samples_per_pixel_per_frame": int(spec["spp"])}, "radiometric_probe")''')
    # 8.1.7 contained physics measurement.
    nb.sub('''from isaacsim import SimulationApp

JOB = json.loads(open(os.environ["PHYSICS_SMOKE_JOB"]).read())
app = SimulationApp({"headless": True})''',
           '''import kit_app

JOB = json.loads(open(os.environ["PHYSICS_SMOKE_JOB"]).read())
# The simulation context this step steps the scene with lives in isaacsim.core.api, so the step requires it by
# name on top of the run-wide required list rather than trusting that something else pulled it in.
app, kit_report = kit_app.start({}, "physics_dynamics", require_extra=["isaacsim.core.api", "omni.physx.tensors"])''')
    # 8.2.8 Omniverse Asset Validator (Kit lane). This one is written from an f-string, hence the doubled braces.
    nb.sub('''from isaacsim import SimulationApp

JOBS = json.loads(open(os.environ["ASSET_VALIDATE_JOBS"]).read())
app = SimulationApp({{"headless": True, "renderer": {json.dumps(VALIDATOR_RENDERER)}}})

import omni.kit.app

manager = omni.kit.app.get_app().get_extension_manager()
for extension in {json.dumps([e.strip() for e in VALIDATOR_EXTENSIONS.split(",")])}:
    enabled = manager.set_extension_enabled_immediate(extension, True)
    print(f"asset_validate: extension {{extension}} enabled {{enabled}}", flush=True)
    assert enabled, f"cannot enable {{extension}}; the validator is not available in this container"

import omni.asset_validator.core as validator_core''',
           '''import kit_app

JOBS = json.loads(open(os.environ["ASSET_VALIDATE_JOBS"]).read())
# The validator extensions are this step's own requirement rather than the run's: no other step analyses stages,
# and loading the validator into a render container would be extension load time bought for nothing. Declaring
# them here means the launch fails naming the missing extension instead of failing at the first validate call.
app, kit_report = kit_app.start({{"renderer": {json.dumps(VALIDATOR_RENDERER)}}}, "asset_validate",
                                require_extra={json.dumps([e.strip() for e in VALIDATOR_EXTENSIONS.split(",")])})

import omni.asset_validator.core as validator_core''')
    # 8.3.4 latency probe.
    nb.sub('''from isaacsim import SimulationApp
# The profiler backend is chosen here and nowhere later: it is read once at Carbonite startup, so a backend
# set after the application exists is set for nothing. With the nvtx backend selected, Kit's own zones reach the
# trace as well as this script's, which is where the shader-compilation and pipeline-creation evidence comes from.
NVTX_ENABLED = bool(spec["nvtx"])
sim = SimulationApp({"headless": True, "width": int(spec["width"]), "height": int(spec["height"]),
                     "renderer": spec["render_mode"], "samples_per_pixel_per_frame": int(spec["spp"]),
                     **({"profiler_backend": spec["nvtx_backend"]} if NVTX_ENABLED else {})})''',
           '''import kit_app
# The profiler backend is chosen here and nowhere later: it is read once at Carbonite startup, so a backend
# set after the application exists is set for nothing. With the nvtx backend selected, Kit's own zones reach the
# trace as well as this script's, which is where the shader-compilation and pipeline-creation evidence comes from.
NVTX_ENABLED = bool(spec["nvtx"])
sim, kit_report = kit_app.start({"width": int(spec["width"]), "height": int(spec["height"]),
                                 "renderer": spec["render_mode"], "samples_per_pixel_per_frame": int(spec["spp"]),
                                 **({"profiler_backend": spec["nvtx_backend"]} if NVTX_ENABLED else {})},
                                f"latency_probe_{spec['stage']}_{spec['kind']}")''')
    # 9.1.1 capture suite.
    nb.sub('''sim = SimulationApp({"headless": True, "width": _max_w, "height": _max_h, "renderer": CFG["pt_mode"], "samples_per_pixel_per_frame": _max_spp})''',
           '''sim, kit_report = kit_app.start({"width": _max_w, "height": _max_h, "renderer": CFG["pt_mode"], "samples_per_pixel_per_frame": _max_spp},
                                f"capture_{CFG['timings_name']}")''')
    nb.sub('''import subprocess
import threading
import time

from isaacsim import SimulationApp

jobs_spec = json.loads(open(os.environ["CAPTURE_JOBS"]).read())''',
           '''import subprocess
import threading
import time

import kit_app

jobs_spec = json.loads(open(os.environ["CAPTURE_JOBS"]).read())''')
    # 9.1.3 blocked spp sweep.
    nb.sub('''from isaacsim import SimulationApp
sim = SimulationApp({"headless": True, "width": int(spec["width"]), "height": int(spec["height"]),
                     "renderer": spec["render_mode"], "samples_per_pixel_per_frame": max(int(s) for s in spec["spp_list"])})''',
           '''import kit_app
sim, kit_report = kit_app.start({"width": int(spec["width"]), "height": int(spec["height"]),
                                 "renderer": spec["render_mode"], "samples_per_pixel_per_frame": max(int(s) for s in spec["spp_list"])},
                                f"sweep_block_{block}")''')


CLEAN_START_CELL = r'''TEL.set_phase("9.8 kit clean start")
# What every Kit launch of this run said about itself, and whether any of it was an error.
#
# The journal is read from disk rather than from the in-memory ledger because a resumed run launches nothing for
# the steps it restored from a checkpoint: the rows an earlier attempt wrote are the evidence for those steps,
# and each row carries the attempt that produced it. A launch is governed when it emitted a startup report, which
# means it went through src/kit_app.py and this run chose its application configuration and extension lists. The
# external render tool starts its own Kit process from its own experience; its records are reported separately
# rather than folded into a bar over configuration this notebook does not own.
kit_journal_rows = []
if KIT_LAUNCH_LOG.exists():
    for _line in KIT_LAUNCH_LOG.read_text().splitlines():
        if _line.strip():
            kit_journal_rows.append(json.loads(_line))

kit_launch_rows = []
for _entry in kit_journal_rows:
    _reports = _entry.get("reports") or []
    _allowlisted = sum(count for source, count in _entry["sources"].items() if source in KIT_ERROR_SOURCE_LIST)
    kit_launch_rows.append({
        "label": _entry["label"], "attempt": _entry.get("attempt", 1), "step": _entry.get("step"),
        "governed": bool(_entry.get("governed", _reports)), "exit_code": _entry.get("exit_code"),
        "timed_out": bool(_entry.get("timed_out")), "wall_s": _entry.get("wall_s"),
        "tag": _reports[0]["tag"] if _reports else "", "startup_s": _reports[0]["startup_s"] if _reports else None,
        "extensions_enabled": _reports[0]["extensions_enabled"] if _reports else None,
        "experience": Path(_reports[0]["experience"]).name if _reports else "",
        "error_records": _entry["error_records"] + _entry["fatal_records"],
        "allowlisted_records": _allowlisted,
        "unexpected_records": _entry["error_records"] + _entry["fatal_records"] - _allowlisted,
        "warning_records": _entry["warning_records"], "tracebacks": _entry["tracebacks"],
        "optional_missing": sorted({e for r in _reports for e in r["optional_missing"]}),
        "sources": _entry["sources"], "samples": _entry["samples"],
    })

kit_governed_rows = [r for r in kit_launch_rows if r["governed"]]
kit_tool_rows = [r for r in kit_launch_rows if not r["governed"] and (r["error_records"] or r["tracebacks"])]
kit_unexpected_records = int(sum(r["unexpected_records"] for r in kit_governed_rows))
kit_traceback_count = int(sum(r["tracebacks"] for r in kit_governed_rows))
kit_error_sources = {}
for _row in kit_governed_rows:
    for _source, _count in _row["sources"].items():
        if _source not in KIT_ERROR_SOURCE_LIST:
            kit_error_sources[_source] = kit_error_sources.get(_source, 0) + _count
kit_optional_missing = sorted({e for r in kit_governed_rows for e in r["optional_missing"]})
kit_experiences_used = sorted({r["experience"] for r in kit_governed_rows})
kit_startup_seconds = [r["startup_s"] for r in kit_governed_rows if r["startup_s"] is not None]
kit_clean_start_state = ("kit_clean_start_pass"
                         if (kit_governed_rows and kit_unexpected_records <= KIT_ERROR_RECORDS_MAX
                             and kit_traceback_count <= KIT_TRACEBACKS_MAX and len(kit_experiences_used) == 1)
                         else "kit_clean_start_fail")

kit_start_report = {
    "run_id": RUN_ID, "generated_utc": utc_now(), "attempt": globals().get("RUN_ATTEMPT", 1),
    "state": kit_clean_start_state, "contract": str(KIT_CONTRACT_PATH), "journal": str(KIT_LAUNCH_LOG),
    "experience": KIT_EXPERIENCE_PATH, "experience_sha256": kit_contract["experience_sha256"],
    "experience_source": kit_contract["experience_source"], "experiences_seen": kit_experiences_used,
    "extension_dependencies": len(KIT_APP_EXTENSIONS), "required_extensions": KIT_REQUIRED_LIST,
    "optional_extensions": KIT_OPTIONAL_LIST, "optional_missing": kit_optional_missing,
    "settings_asserted": [s["path"] for s in kit_contract["settings_expected"]],
    "bars": {"error_records_max": int(KIT_ERROR_RECORDS_MAX), "tracebacks_max": int(KIT_TRACEBACKS_MAX),
             "source_allowlist": KIT_ERROR_SOURCE_LIST},
    "measured": {"governed_launches": len(kit_governed_rows), "attempts_covered": sorted({r["attempt"] for r in kit_governed_rows}),
                 "unexpected_error_records": kit_unexpected_records, "tracebacks": kit_traceback_count,
                 "warning_records": int(sum(r["warning_records"] for r in kit_governed_rows)),
                 "error_sources": kit_error_sources,
                 "startup_s_median": round(float(np.median(kit_startup_seconds)), 2) if kit_startup_seconds else None,
                 "extensions_enabled": sorted({r["extensions_enabled"] for r in kit_governed_rows if r["extensions_enabled"] is not None}),
                 "samples": [s for r in kit_governed_rows for s in r["samples"]][:int(KIT_ERROR_SAMPLES)]},
    "ungoverned_launches_with_records": [{"label": r["label"], "error_records": r["error_records"], "tracebacks": r["tracebacks"],
                                          "note": "an external tool's own Kit process; this notebook does not choose its application configuration, so its records are reported and not gated"}
                                         for r in kit_tool_rows],
}
kit_start_report_path = DIR_REPORTS / "kit_start.json"
atomic_write_text(kit_start_report_path, json.dumps(kit_start_report, indent=2, default=str),
                  sources=[KIT_CONTRACT_PATH], note="Kit clean-start accounting: per-launch error-severity records, tracebacks and the extension and settings verdicts")
if KIT_LAUNCH_LOG.exists():
    record_artifact(KIT_LAUNCH_LOG, note="one journal row per contained child process, with the Kit records it emitted and the attempt that ran it; no child launches after this section, so the hash recorded here is the final one")
kit_launch_df = dframe("kit_launches", [{k: v for k, v in r.items() if k not in ("sources", "samples")} for r in kit_launch_rows]) if kit_launch_rows else None

assert kit_governed_rows, ("no Kit launch of this run went through src/kit_app.py, so nothing verified the application "
                           "configuration, the extension lists or the settings. Either every contained step was restored from a "
                           f"checkpoint written before section 5.9 existed, or the journal at {KIT_LAUNCH_LOG} was removed")
assert len(kit_experiences_used) == 1, \
    f"the run's launches started from more than one application configuration ({', '.join(kit_experiences_used)}), so no single experience is under test"

print(f"9.8 Kit clean start: {len(kit_governed_rows)} governed launch(es) across attempt(s) {kit_start_report['measured']['attempts_covered']} "
      f"from {kit_experiences_used[0]} with {len(KIT_APP_EXTENSIONS)} declared extension dependencies; "
      f"{kit_unexpected_records} unexpected error-severity record(s) against a ceiling of {KIT_ERROR_RECORDS_MAX} and "
      f"{kit_traceback_count} traceback(s) against {KIT_TRACEBACKS_MAX}; "
      f"median startup {kit_start_report['measured']['startup_s_median']}s; state {kit_clean_start_state}"
      + (f"; sources {', '.join(f'{s} x{n}' for s, n in sorted(kit_error_sources.items(), key=lambda kv: -kv[1])[:4])}" if kit_error_sources else ""))
if kit_launch_df is not None:
    display(kit_launch_df.to_pandas()[["label", "attempt", "tag", "governed", "startup_s", "extensions_enabled", "unexpected_records", "tracebacks", "warning_records", "exit_code"]])
display(Markdown(
    f"**Observation.** {len(kit_governed_rows)} Kit application(s) started through the one configuration this run authors "
    f"(`{kit_experiences_used[0]}`, {len(KIT_APP_EXTENSIONS)} declared extension dependencies against the stock experience's 122), "
    f"each verifying that {', '.join(KIT_REQUIRED_LIST)} were enabled and that {len(kit_contract['settings_expected'])} render-relevant "
    f"settings held their declared values. Across them Kit emitted {kit_unexpected_records} error-severity or fatal record(s) outside the "
    f"allowlist and {kit_traceback_count} traceback(s), against ceilings of {KIT_ERROR_RECORDS_MAX} and {KIT_TRACEBACKS_MAX}. "
    + (f"The remaining sources are {', '.join(f'`{s}` ({n} record(s))' for s, n in sorted(kit_error_sources.items(), key=lambda kv: -kv[1])[:4])}, "
       f"first seen as: {kit_start_report['measured']['samples'][0]['line'][:200] if kit_start_report['measured']['samples'] else 'no sample captured'}. "
       if kit_error_sources else
       "The previous revision's run log carried about 1,600 error-severity records and 144 tracebacks, five distinct extension-import "
       "failures repeated once per startup, all of them downstream of one leaked `MPLBACKEND` variable that the container now clears. ")
    + (f"{len(kit_optional_missing)} optional extension(s) were unavailable and summarised once instead of raising: {', '.join(kit_optional_missing)}. " if kit_optional_missing else
       "Every optional extension was available, so nothing was skipped. ")
    + (f"{len(kit_tool_rows)} launch(es) outside this configuration (the external render tool's own Kit process) carried "
       f"{sum(r['error_records'] for r in kit_tool_rows)} error-severity record(s); they are reported in `kit_start.json` and do not feed the bar, "
       "because this notebook does not choose that process's extensions. " if kit_tool_rows else "")
    + f"Median startup was {kit_start_report['measured']['startup_s_median']}s."))
'''


def _clean_start_cells(nb):
    """Section 9.8: the clean-start accounting, after every Kit launch of the run and before the experiment loop."""
    nb.insert_before(
        'TEL.set_phase("10 experiment loop")',
        [("markdown", "## 9.8 Kit Clean Start\n"
                      "\n"
                      "Task G1-06 support [environment control; quantitative validation]. Every contained child process is "
                      "launched through one runner, so one place sees every log record any Kit application of this run wrote. "
                      "This section reads that journal: how many applications started, from which configuration, how long "
                      "each took, which extensions each verified, and how many error-severity records and tracebacks Kit "
                      "produced. The bar is that the count is zero outside a declared source allowlist which is itself "
                      "empty. The previous revision's log carried about 1,600 error-severity records and 144 tracebacks, "
                      "which reduced to five extension-import failures repeated once per startup, all of them downstream of "
                      "one environment variable the Jupyter kernel leaked into the container.\n"),
         ("code", CLEAN_START_CELL)])


def _layout(nb):
    """The published release layout names the two files a reader would need to reproduce a Kit launch."""
    nb.sub(
        '''    ("runs/<RUN_ID>/interface/", "scene contract draft and semantic labels v1 draft, the published team interface candidates"),
    ("runs/<RUN_ID>/src/", "graduated pipeline stages: convert_textures.py, contract_rules.py, capture_suite.py, package_run.py"),''',
        '''    ("runs/<RUN_ID>/interface/", "scene contract draft and semantic labels v1 draft, the published team interface candidates, and the Kit application configuration every contained step started from (dt_p1_minimal.kit) with the startup contract it was verified against (kit_contract.json)"),
    ("runs/<RUN_ID>/src/", "graduated pipeline stages: kit_app.py, convert_textures.py, contract_rules.py, capture_suite.py, package_run.py"),''')


def _state(nb):
    """Wire kit_clean_start into the measured values, the state graph and the acceptance rows."""
    nb.sub(
        '''    "class_visibility": class_visibility_state,
}''',
        '''    "class_visibility": class_visibility_state,
    "kit_clean_start": kit_clean_start_state,
}''')
    nb.sub(
        '''    {"state": "image_quality", "required": "image_quality_pass", "decided_by": "notebook",''',
        '''    {"state": "kit_clean_start", "required": "kit_clean_start_pass", "decided_by": "notebook", "value": MEASURED_STATE_VALUES["kit_clean_start"], "evidence": f"{len(kit_governed_rows)} governed launch(es) from {kit_experiences_used[0]} ({len(KIT_APP_EXTENSIONS)} declared extension dependencies) verifying {len(KIT_REQUIRED_LIST)} required extension(s) and {len(kit_contract['settings_expected'])} render-relevant setting(s); {kit_unexpected_records} unexpected error-severity record(s) against {KIT_ERROR_RECORDS_MAX} and {kit_traceback_count} traceback(s) against {KIT_TRACEBACKS_MAX}"},
    {"state": "image_quality", "required": "image_quality_pass", "decided_by": "notebook",''')
    nb.sub(
        '''    "backend_dispatch": ["W2-N"], "contract_rules": ["W2-B"],''',
        '''    "backend_dispatch": ["W2-N"], "contract_rules": ["W2-B"], "kit_clean_start": ["W2-R"],''')
    nb.sub(
        '''    {"id": "W2-N", "tier": "evidence_only",''',
        '''    {"id": "W2-R", "tier": "release", "criterion": f"every Kit application starts from the configuration this run declares, with its required extensions enabled and its render-relevant settings holding their declared values, emitting at most {KIT_ERROR_RECORDS_MAX} error-severity log record(s) outside an empty source allowlist and {KIT_TRACEBACKS_MAX} traceback(s)", "plan_ref": "notebook-local addition (review-driven): a run log carrying 1,600 error-severity records and 144 tracebacks cannot be read for a new failure, and an application nobody configured is an uncontrolled variable in every render measurement",
     "evidence": "reports/kit_start.json, interface/dt_p1_minimal.kit, interface/kit_contract.json, outputs/logs/kit_launches.jsonl, src/kit_app.py",
     "measured": f"{len(kit_governed_rows)} governed launch(es) across attempt(s) {kit_start_report['measured']['attempts_covered']} from {kit_experiences_used[0]} with {len(KIT_APP_EXTENSIONS)} declared extension dependencies against the stock experience's 122; {kit_unexpected_records} unexpected error-severity record(s), {kit_traceback_count} traceback(s), {kit_start_report['measured']['warning_records']} warning record(s); median startup {kit_start_report['measured']['startup_s_median']}s; " + (f"remaining sources {', '.join(f'{s} x{n}' for s, n in sorted(kit_error_sources.items(), key=lambda kv: -kv[1])[:4])}" if kit_error_sources else "no error-severity record from any source"),
     "status": "pass" if MEASURED_STATE_VALUES["kit_clean_start"] == "kit_clean_start_pass" else "fail", "owner": "Sarthak"},
    {"id": "W2-N", "tier": "evidence_only",''')


def apply(nb):
    _knobs(nb)
    _staging(nb)
    _ledger(nb)
    _launch_env(nb)
    _app_cells(nb)
    _scripts(nb)
    _clean_start_cells(nb)
    _layout(nb)
    _state(nb)
