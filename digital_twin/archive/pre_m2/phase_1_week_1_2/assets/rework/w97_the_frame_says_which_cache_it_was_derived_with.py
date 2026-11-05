"""Every governed frame records the cache it was derived with, so the cache can be read off the artifact.

When the deployment-path check failed on agreement, the cache was the only input to the frame that no record
named. The specification, the stage, the allocation, the container image, the authored lighting and the
exposure solve were all in the record and all matched, so the cache was where the explanation had to be, and
establishing that it was not took six launches and a bisection that a single recorded line would have made
unnecessary. Ruling a candidate out is worth as much as confirming one and costs the same to record.

So the launcher marks the directory it binds with this run's cache key, the probe reads the mark and reports
what it found -- the key, the run that derived it, whether the directory was empty when the process started,
and how much was in it -- and the deployment-path check asserts the frame it compares was derived either
against this run's own cache or against no cache at all. Those are the two states in which derived data is
accounted for; the check is hygiene rather than the fix for the disagreement, which is a separate defect in
how the renderer shades one material and is not answered here.
"""
from __future__ import annotations

from nbedit import Notebook

MOUNTS_CELL = "def render_mounts(cache, extra=\"\"):"
PROBE_CELL = "LATENCY_PROBE = "
CHECK_CELL = 'render_spec_index_path = DIR_INTERFACE / "render_spec_index.json"'


def _one_cell_names_the_mount_point_the_reader_also_needs(nb: Notebook) -> None:
    """The builder owns where the cache is bound; the probe is told rather than told twice."""
    nb.sub(
        "def render_mounts(cache, extra=\"\"):\n",
        "# Where a contained render finds its cache. The builder has always owned this string; the process inside\n"
        "# now has to read the directory as well as be given it, and a second copy of the path would fail open --\n"
        "# a reader looking at a mount point nothing is bound to finds an empty directory and calls the cache clean.\n"
        "KIT_CACHE_MOUNT = \"/isaac-sim/kit/cache\"\n"
        "\n"
        "def render_mounts(cache, extra=\"\"):\n",
        cell=MOUNTS_CELL,
    )
    nb.sub(
        '    mounts = f"/data:/data,{cache}:/isaac-sim/kit/cache,{OPTIX_CACHE_BIN}:{OPTIX_CACHE_BIN}"\n',
        '    mounts = f"/data:/data,{cache}:{KIT_CACHE_MOUNT},{OPTIX_CACHE_BIN}:{OPTIX_CACHE_BIN}"\n',
        cell=MOUNTS_CELL,
    )


def _the_specification_tells_the_probe_where_to_look(nb: Notebook) -> None:
    nb.sub(
        '        "require_distinct_frames": RENDER_FRAME_DISTINCT, "milestones": LATENCY_MILESTONES,\n',
        '        "require_distinct_frames": RENDER_FRAME_DISTINCT, "milestones": LATENCY_MILESTONES,\n'
        '        "cache_root": KIT_CACHE_MOUNT,\n',
        cell="def probe_spec(",
    )
    nb.sub(
        '                 "nvtx", "nvtx_zones", "nvtx_backend", "ready_stable_frames", "ready_frame_time_tol", "assert_material_settings"):\n',
        '                 "nvtx", "nvtx_zones", "nvtx_backend", "ready_stable_frames", "ready_frame_time_tol", "assert_material_settings",\n'
        '                 "cache_root"):\n',
        cell=PROBE_CELL,
    )


def _the_launcher_marks_the_directory_it_binds(nb: Notebook) -> None:
    nb.sub(
        "    cache = Path(cache)\n"
        "    cache.mkdir(parents=True, exist_ok=True)\n",
        "    cache = Path(cache)\n"
        "    cache.mkdir(parents=True, exist_ok=True)\n"
        "    # What derived the data in here, written where the process that reads the data can see it. The mark is\n"
        "    # how a frame states which cache it came from: the one input that differed between the two halves of the\n"
        "    # render path was the only input no record carried.\n"
        "    (cache / \"dt_p1_cache.json\").write_text(json.dumps(\n"
        "        {\"cache_key\": CACHE_KEY, \"run_id\": RUN_ID, \"directory\": cache.name,\n"
        "         \"sources\": CACHE_KEY_SOURCES,\n"
        "         \"note\": \"derived data here belongs to runs agreeing on these sources; a reader that finds another \"\n"
        "                 \"key is reading conversions made from something else\"}, indent=2))\n",
        cell=MOUNTS_CELL,
    )


def _the_probe_reports_the_cache_it_found(nb: Notebook) -> None:
    nb.sub(
        'print(f"probe start {spec[\'stage\']} {spec[\'kind\']} pid {os.getpid()} device {os.environ.get(\'CUDA_VISIBLE_DEVICES\', \'unset\')}", flush=True)\n',
        "def cache_state(root):\n"
        "    \"\"\"What was already in the shader cache when this process started, and what derived it.\n"
        "\n"
        "    A path-traced frame is a function of the scene and of the conversions the renderer reuses instead of\n"
        "    making again, so a record that omits the second one cannot explain a frame that disagrees with another\n"
        "    frame of the same scene. Empty is the state that needs no explanation.\n"
        "    \"\"\"\n"
        "    state = {\"root\": root, \"exists\": os.path.isdir(root), \"entries\": 0, \"bytes\": 0, \"marked_by\": None}\n"
        "    if not state[\"exists\"]:\n"
        "        return state\n"
        "    for base, _dirs, files in os.walk(root):\n"
        "        for name in files:\n"
        "            if base == root and name == \"dt_p1_cache.json\":\n"
        "                continue\n"
        "            state[\"entries\"] += 1\n"
        "            try:\n"
        "                state[\"bytes\"] += os.path.getsize(os.path.join(base, name))\n"
        "            except OSError:\n"
        "                pass\n"
        "    state[\"empty_at_start\"] = state[\"entries\"] == 0\n"
        "    mark_path = os.path.join(root, \"dt_p1_cache.json\")\n"
        "    if os.path.exists(mark_path):\n"
        "        try:\n"
        "            state[\"marked_by\"] = json.loads(open(mark_path).read())\n"
        "        except ValueError:\n"
        "            state[\"marked_by\"] = {\"unreadable\": True}\n"
        "    return state\n"
        "\n"
        "cache_at_start = cache_state(spec[\"cache_root\"])\n"
        'print(f"probe start {spec[\'stage\']} {spec[\'kind\']} pid {os.getpid()} device {os.environ.get(\'CUDA_VISIBLE_DEVICES\', \'unset\')}", flush=True)\n'
        'print(f"probe cache {cache_at_start[\'root\']}: {cache_at_start[\'entries\']} file(s), '
        '{cache_at_start[\'bytes\'] / 1024**2:.0f} MB, derived by "\n'
        '      f"{(cache_at_start[\'marked_by\'] or {}).get(\'run_id\', \'no run that left a mark\')}", flush=True)\n',
        cell=PROBE_CELL,
    )
    nb.sub(
        '    "environment": environment,\n',
        '    "environment": environment,\n'
        '    "cache": cache_at_start,\n',
        cell=PROBE_CELL,
    )


def _the_deployment_path_is_held_to_the_two_states_that_mean_something(nb: Notebook) -> None:
    nb.sub(
        "    tool_record = json.loads(tool_record_path.read_text())\n",
        "    tool_record = json.loads(tool_record_path.read_text())\n"
        "    # Which cache the tool's frame was derived with. The comparison below is about the renderer and the\n"
        "    # calibration, and it can only be about those while the derived data is this run's or is absent.\n"
        "    # Conversions made from another configuration are an input nobody declared, and an undeclared input is\n"
        "    # what a disagreement gets blamed on until the record can say otherwise.\n"
        "    _tool_cache = tool_record.get(\"cache\") or {}\n"
        "    _tool_cache_key = (_tool_cache.get(\"marked_by\") or {}).get(\"cache_key\")\n"
        "    assert _tool_cache.get(\"empty_at_start\") or _tool_cache_key == CACHE_KEY, (\n"
        "        f\"the member-facing command rendered {tool_stage} against a shader cache this run did not derive: \"\n"
        "        f\"{_tool_cache.get('entries')} file(s) at {_tool_cache.get('root')} marked \"\n"
        "        f\"{_tool_cache_key or 'by no run at all'} against this run's {CACHE_KEY}. Derived data is an input to \"\n"
        "        f\"the picture and this one is undeclared, so a disagreement below could not be attributed to the \"\n"
        "        f\"renderer or to the calibration. The specification publishes the cache to bind, so either the \"\n"
        "        f\"command did not read it or it could not write there and did not fall back to an empty one\")\n",
        cell=CHECK_CELL,
    )
    nb.sub(
        '        "specification": str(render_spec_index_path),\n'
        '        "data": {**tool_content, "quality_gates": tool_gates, "gates_ok": tool_gates["gates_ok"],\n',
        '        "specification": str(render_spec_index_path), "cache": _tool_cache,\n'
        '        "data": {**tool_content, "quality_gates": tool_gates, "gates_ok": tool_gates["gates_ok"],\n',
        cell=CHECK_CELL,
    )


def _the_specification_publishes_the_cache_to_bind(nb: Notebook) -> None:
    """Name the directory the compared frame was derived with, beside the allocation it was measured under."""
    nb.sub(
        "        \"allocation\": {\"srun_flags\": _allocation_flags,\n"
        "                       \"why\": (\"the flags this run's own probe steps hold, so the deployment path renders the \"\n"
        "                               \"same scene on the same resources; a governed frame measured on half the \"\n"
        "                               \"memory is a different measurement\")},\n",
        "        \"allocation\": {\"srun_flags\": _allocation_flags,\n"
        "                       \"why\": (\"the flags this run's own probe steps hold, so the deployment path renders the \"\n"
        "                               \"same scene on the same resources; a governed frame measured on half the \"\n"
        "                               \"memory is a different measurement\")},\n"
        "        \"cache\": {\"root\": str(OV_CACHE_ROOT / f\"latency_{RUN_ID}_{tool_stage}\"), \"key\": CACHE_KEY,\n"
        "                  \"if_unwritable\": \"create an empty directory and bind that instead\",\n"
        "                  \"why\": (\"the directory this run derived its own conversions of this stage into, so a \"\n"
        "                          \"frame compared against this run's own is derived from the same conversions \"\n"
        "                          \"rather than from whatever the caller's account happens to hold. A caller who \"\n"
        "                          \"cannot write here derives its own from empty, which is slower and equally \"\n"
        "                          \"sound\")},\n",
        cell=CHECK_CELL,
    )


def apply(nb: Notebook) -> None:
    _one_cell_names_the_mount_point_the_reader_also_needs(nb)
    _the_specification_tells_the_probe_where_to_look(nb)
    _the_launcher_marks_the_directory_it_binds(nb)
    _the_specification_publishes_the_cache_to_bind(nb)
    _the_probe_reports_the_cache_it_found(nb)
    _the_deployment_path_is_held_to_the_two_states_that_mean_something(nb)
