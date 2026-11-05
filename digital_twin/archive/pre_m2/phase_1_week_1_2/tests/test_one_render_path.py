"""There is one renderer in this phase, and the command members type is it.

The previous full run measured with a hash-pinned Kit experience, a Horizons sun, an authored dome and
earthshine, a solved exposure and a hero camera, and shipped members a command that reached a stock experience
through a different script with a hard-coded sun and no exposure solve at all. The frame it produced was 6.58
percent saturated against the governed 0.00 percent, and the run asserted only that it exited zero and wrote a
non-empty file. Its 162 error records sat in the report under an exemption.

These tests hold the shape of the fix in three places: the site tools route a governed stage to this run's own
probe, the notebook publishes what they route from and gates what comes back, and the arithmetic of the
agreement bar closes on a render that wrote a perfectly good image of the wrong thing.
"""
from __future__ import annotations

import ast
import re
import shutil
import textwrap
from pathlib import Path

import numpy as np
import pytest

import nbsource

SITE_TOOLS = nbsource.P1_ROOT / "assets/site_tools"
HELPER = SITE_TOOLS / "_render_to_image.py"
WRAPPER = SITE_TOOLS / "jwst-gui"
# What a run actually executes, which is not what these tests read. The wrapper is whatever `jwst-gui` resolves
# to on the caller's path, and the helper is the file that wrapper hands to the container by absolute path.
INSTALLED_WRAPPER = Path(shutil.which("jwst-gui") or "/usr/local/bin/jwst-gui")
CHECK_CELL = 'render_spec_index_path = DIR_INTERFACE / "render_spec_index.json"'
# What the two paths measured on the same stage in the run this workstream answers.
GOVERNED_SATURATION, TOOL_SATURATION = 0.0, 0.0658


# --- the site tools route a governed stage to this run's renderer -----------------------------------------

def test_the_helper_decides_before_it_boots_a_simulation():
    source = HELPER.read_text()
    assert source.index("_pointer = governed_pointer()") < source.index("from isaacsim import SimulationApp"), \
        "the quick-look application boots before the governed dispatch, so the governed render starts a second one"


def test_a_governed_stage_is_handed_to_the_study_script_rather_than_re_implemented():
    source = HELPER.read_text()
    assert "os.execv(sys.executable, [sys.executable, _pointer[\"script\"]])" in source, \
        "the helper renders the governed frame itself, which is a second implementation of the study's renderer"
    assert 'os.environ["LATENCY_SPEC"] = _spec_path' in source and \
        'os.environ["DT_P1_KIT_CONTRACT"] = _pointer["kit_contract"]' in source, \
        "the study script is started without the specification and contract it reads everything from"


def test_the_member_keeps_the_stage_and_the_output_they_asked_for():
    source = HELPER.read_text()
    assert '"stage_path": os.environ["RENDER_STAGE"]' in source and '"out_png": _out' in source, \
        "the governed specification's own stage and output path would be used instead of the member's"


def test_an_ungoverned_stage_keeps_the_quick_look_and_is_told_so():
    source = HELPER.read_text()
    assert "quick-look render:" in source and "calibrated against" in source, \
        "an uncalibrated frame is produced with nothing said about it, which is how the last one was read as evidence"
    assert re.search(r"return pointer if stage in \{os\.path\.realpath\(p\) for p in pointer\[.stages.\]\}", source), \
        "the site index applies to stages it does not govern, so an unrelated asset is rendered under this one's exposure"


def test_the_quick_look_can_be_asked_for_deliberately():
    assert 'os.environ.get("RENDER_QUICKLOOK") == "1"' in HELPER.read_text(), \
        "there is no way to ask for the uncalibrated view of a stage this run governs"


def test_the_wrapper_carries_the_variables_the_helper_reads():
    wrapper = WRAPPER.read_text()
    for name in ("DT_P1_RENDER_SPEC", "DT_P1_RENDER_INDEX", "RENDER_QUICKLOOK"):
        assert name in wrapper.split("RENDER_ENV=")[1].split("\n")[0], \
            f"{name} never crosses into the container, so the helper cannot see the decision"


def test_a_governed_log_is_not_filtered_because_a_caller_reads_it():
    wrapper = WRAPPER.read_text()
    governed = wrapper[wrapper.index('if [ "${GOVERNED}" = "1" ]'):wrapper.index("    else\n      run_quiet render")]
    assert "run_quiet" not in governed, \
        "the governed launch's output goes through the terminal filter, which drops the startup report and the error records"
    assert "tee " in governed and "PIPESTATUS[0]" in governed, \
        "the governed launch's log is not kept, or its exit code is the tee's rather than the render's"


def test_the_wrapper_still_fails_the_command_when_the_render_fails():
    wrapper = WRAPPER.read_text()
    assert re.search(r'\[ "\$\{rc\}" -eq 0 \] \|\|.*?exit "\$\{rc\}"', wrapper, re.S), \
        "a governed render that failed would still report Done and exit zero"


# --- the notebook publishes what they route from, and gates what comes back --------------------------------

def test_one_function_describes_the_render_for_both_paths():
    _, cell = nbsource.cell_containing("def probe_spec(stage_name, kind")
    assert "def run_probe(" in cell and re.search(
        r"spec, spec_path, out_png, repeat_png, record_path = probe_spec\(stage_name, kind[,)]", cell), \
        "the probe runner builds its own copy of the specification again, which is what let the two paths drift"
    _, check = nbsource.cell_containing(CHECK_CELL)
    assert re.search(r'probe_spec\(\s*tool_stage, "tool_launch"', check), \
        "the tool renders from a description written beside the governed one rather than from the same one"


def test_the_specification_the_tool_reads_names_its_stages_script_and_contract():
    _, cell = nbsource.cell_containing(CHECK_CELL)
    for key in ('"stages"', '"kit_contract"', '"script"', '"spec"'):
        assert key in cell, f"the published specification carries no {key}, so the helper cannot act on it"
    assert 'tool_env["DT_P1_RENDER_SPEC"] = str(render_spec_index_path)' in cell, \
        "the tool is launched without being told where the specification is"


def test_a_frame_that_did_not_come_from_the_specification_is_not_accepted():
    _, cell = nbsource.cell_containing(CHECK_CELL)
    assert 'assert "governed render: run " in tool_text' in cell, \
        "the tool could fall back to its quick-look and the check would pass on the uncalibrated frame"
    assert "assert tool_record_path.exists()" in cell, \
        "a picture with no probe record beside it would still be accepted as this run's renderer's work"


def test_both_halves_derive_the_record_path_from_the_output_the_same_way():
    """The helper writes the record beside the picture; the notebook must look for it there.

    The two halves agreed on everything the deployment path renders and disagreed on where its record lands, so
    a launch that worked -- right frame, right device, full record -- failed the run sixteen minutes in for a
    missing file that existed under the name the other half had chosen.
    """
    helper = HELPER.read_text()
    suffix = re.search(r'"record_path":\s*_out\s*\+\s*"([^"]+)"', helper)
    assert suffix, "the helper no longer derives the record path from the output it was handed"

    _, cell = nbsource.cell_containing(CHECK_CELL)
    assert f'tool_record_path = Path(str(tool_png) + "{suffix.group(1)}")' in cell, (
        f"the helper writes the tool launch's record to <output>{suffix.group(1)} and the notebook looks somewhere else; "
        "a launch that worked would fail the run for a file that exists under another name")
    assert "tool_record_path = probe_spec(" not in cell, \
        "the tool record path must not come from probe_spec, which is the reports-directory convention for the notebook's own launches"


def test_the_installed_tools_are_the_committed_ones():
    """These tests read `assets/site_tools/`; a run executes what is installed on the workstation.

    Nothing held the two copies together, so an edit to either would leave this suite green while the run used
    the other file. The wrapper is taken from the path the way a member's shell takes it, and the helper from
    the absolute path that wrapper hands the container, so what is compared is what would actually execute. The
    check skips where the tools are not installed, because a member's checkout is a legitimate place to run the
    suite from.
    """
    if not INSTALLED_WRAPPER.exists():
        pytest.skip(f"{INSTALLED_WRAPPER} is not installed in this environment")
    assert WRAPPER.read_text() == INSTALLED_WRAPPER.read_text(), (
        f"{INSTALLED_WRAPPER} differs from the committed jwst-gui; these tests describe the committed copy and a run "
        "would execute the installed one")

    named = re.search(r"(/\S+/_render_to_image\.py)", INSTALLED_WRAPPER.read_text())
    assert named, "the installed wrapper no longer names the helper by absolute path"
    installed_helper = Path(named.group(1))
    assert installed_helper.exists() and HELPER.read_text() == installed_helper.read_text(), (
        f"{installed_helper} is what the wrapper runs inside the container and it differs from the committed "
        f"{HELPER.name}, so the governed path a run exercises is not the one described here")


def test_the_specification_publishes_the_allocation_the_run_measures_under():
    """Four unified things and a fifth left out: the tool rendered on half the memory and died on a texture."""
    _, cell = nbsource.cell_containing(CHECK_CELL)
    assert '"allocation": {"srun_flags": _allocation_flags' in cell, \
        "the pointer does not publish an allocation, so the deployment path falls back to the tool's own default of four slices"
    assert "_probe_step = gpu_step_cmd(" in cell, (
        "the published allocation is written out rather than read off the builder every other step uses; a second "
        "copy kept in step by hand is how the two came apart in the first place")


def test_the_tool_renders_a_governed_stage_on_the_published_allocation():
    wrapper = WRAPPER.read_text()
    assert 'RENDER_ALLOC=("${GOV_ALLOC[@]}")' in wrapper, \
        "the wrapper reads the published allocation and then does not use it"
    assert "srun_flags" in wrapper, "the wrapper does not look for the allocation the specification publishes"


def test_a_quick_look_keeps_the_smaller_default():
    """An ungoverned stage is a member looking at a file, with no reason to hold half the card."""
    wrapper = WRAPPER.read_text()
    branch = wrapper[wrapper.index("GOVERNED=0"):wrapper.index("RENDER_CMD=(srun")]
    assert '[ "${GOVERNED}" = "1" ]' in branch, \
        "the published allocation is applied without checking that this stage is governed at all"
    assert 'GPU_SHARDS' in wrapper, "the quick-look default was removed rather than left for ungoverned stages"


def test_a_specification_without_an_allocation_leaves_the_default_alone():
    """Runs predating this wrote a pointer with no allocation, and must not turn into one empty argument."""
    wrapper = WRAPPER.read_text()
    assert "sys.stdout.writelines" in wrapper, (
        "printing a joined empty list emits one blank line, which mapfile turns into a single empty flag and srun "
        "rejects; the reader must write nothing when there is nothing to write")
    assert '[ "${#GOV_ALLOC[@]}" -gt 0 ]' in wrapper, \
        "an empty read replaces the working default instead of leaving it in place"


def test_the_whole_tool_launch_is_read_by_one_convention():
    _, cell = nbsource.cell_containing(CHECK_CELL)
    for artifact in ('tool_linear_npy = Path(str(tool_png) + ".linear.npy")',
                     'tool_silhouette_npy = Path(str(tool_png) + ".silhouette.npy")',
                     'tool_record_path = Path(str(tool_png) + ".record.json")'):
        assert artifact in cell, \
            f"{artifact} is missing; every artifact of the tool launch is found beside its picture, and a mixed convention is what broke this"


def test_the_tool_frame_passes_the_gates_every_governed_frame_passes():
    _, cell = nbsource.cell_containing(CHECK_CELL)
    assert 'tool_gates = image_quality_gates(tool_png, tool_linear_npy' in cell and \
        'view="latency_baseline"' in cell, "the tool frame is not scored by the governed view's own gates"
    assert 'assert tool_content["content_ok"]' in cell and 'assert tool_gates["gates_ok"]' in cell, \
        "the gates are computed and then not enforced, which is what a mean floor of 2 already did"


def test_the_two_line_smoke_test_is_gone():
    _, cell = nbsource.cell_containing(CHECK_CELL)
    assert "deployment path reference render" not in cell, \
        "the frame is still registered as a reference render exempt from measurement"
    assert cell.count("assert ") >= 7, \
        "the check is back to asserting an exit code and a non-empty file"


def test_the_launch_is_gated_like_every_other_and_the_exemption_is_gone():
    # The ungoverned population is now drawn from the launches that start an application rather than from every
    # contained child, so the cell is found by the assertion rather than by the comprehension that feeds it.
    _, cell = nbsource.cell_containing('started without going through the experience contract: "')
    assert "assert not kit_ungoverned_rows" in cell, \
        "a launch that never reached the experience contract is still only reported"
    assert "ungoverned_launches_with_records" not in nbsource.notebook_text(), \
        "the exemption list is still published, so an ungoverned launch has somewhere to be filed"
    assert "kit_tool_rows" not in nbsource.notebook_text(), \
        "the external-tool category still exists in the report"


def test_the_tool_launch_is_recorded_as_a_measurement_rather_than_a_wall_clock():
    _, cell = nbsource.cell_containing(CHECK_CELL)
    row = cell[cell.index("tool_row = {"):]
    for field in ("nonbg_frac", "sat_frac", "gates_ok", "agreement", "specification"):
        assert field in row, f"the deployment row carries no {field}, so the sidecar reports a wall clock and nothing else"


# --- the buffers the agreement is computed from are found on disk ------------------------------------------

def test_the_agreement_loads_the_buffers_it_compares(tmp_path):
    """Execute the loading lines against real files, which is the only thing that catches a malformed path.

    These lines sat behind an assertion that had never passed, so they had never run, and both built a sidecar
    path by adding a string to a `Path`. The fixture below starts underneath them and is handed the arrays
    ready-made, so the arithmetic was covered and the four lines that fetch its inputs were not.
    """
    source = nbsource.block(CHECK_CELL, "    _gov = {k: probe_records[", "    _luminance = lambda buffer:")
    kinds = ["cold_launch", "cache_warm_launch"]

    probe_records, mask = {}, np.ones((4, 4), dtype=bool)
    for kind in kinds:
        png = tmp_path / f"baseline_model_a_{kind}.png"
        np.save(str(png) + ".linear.npy", np.full((4, 4, 3), 0.5, dtype=np.float32))
        np.save(str(png) + ".silhouette.npy", mask)
        # The record carries the output path as the string json round-trips it, not as a Path.
        probe_records[("model_a", kind)] = {"out_png": str(png)}
    tool_png = tmp_path / "baseline_model_a_tool_launch.png"
    np.save(str(tool_png) + ".linear.npy", np.full((4, 4, 3), 0.5, dtype=np.float32))
    np.save(str(tool_png) + ".silhouette.npy", mask)

    env = {"np": np, "Path": Path, "probe_records": probe_records, "tool_stage": "model_a",
           "LATENCY_LAUNCH_KINDS": kinds,
           "tool_linear_npy": Path(str(tool_png) + ".linear.npy"),
           "tool_silhouette_npy": Path(str(tool_png) + ".silhouette.npy")}
    exec(compile(textwrap.dedent(source), "<notebook tool agreement inputs>", "exec"), env)

    assert set(env["_linears"]) == set(kinds), "the governed buffers were not all loaded"
    assert env["_tool_linear"].shape == (4, 4, 3) and env["_agree_mask"].all(), \
        "the tool buffer and the shared silhouette did not come back as the arithmetic below expects them"


# --- the agreement bar closes on a good picture of the wrong thing -----------------------------------------

@pytest.fixture
def agreement():
    """The notebook's own agreement arithmetic, executable against synthetic frames."""
    source = nbsource.block(CHECK_CELL, "    _luminance = lambda buffer:", "    # The launch's own record")
    block = compile(textwrap.dedent(source), "<notebook tool agreement>", "exec")

    def run(governed_cold, governed_warm, tool, mask, noise_x=2.0, floor=0.01):
        env = {"np": np, "tool_stage": "model_a", "LATENCY_LAUNCH_KINDS": ["cold_launch", "cache_warm_launch"],
               "SWEEP_QUALITY_LOG_FLOOR_FRAC": 1e-3, "RENDER_TOOL_AGREE_NOISE_X": noise_x,
               "RENDER_TOOL_AGREE_FLOOR": floor, "_agree_mask": mask, "_tool_linear": tool,
               "_linears": {"cold_launch": governed_cold, "cache_warm_launch": governed_warm}}
        # The block ends in the assertion under test, and what a test wants to see is the verdict that assertion
        # was about, so a closed gate is caught here and read from the record it had already built.
        try:
            exec(block, env)
        except AssertionError as closed:
            env["tool_agreement"]["closed_with"] = str(closed)
        return env["tool_agreement"]
    return run


def _frame(rng, scale=1.0, shift=0):
    """A scene-linear frame: a bright subject on a dark sky, with the sampling noise a path tracer leaves."""
    base = np.zeros((64, 64, 3), dtype=np.float32) + 0.001
    base[16:48, 16:48, :] = 1.0
    base = np.roll(base, shift, axis=1)
    return (base * scale * (1.0 + 0.02 * rng.standard_normal(base.shape))).astype(np.float32)


@pytest.fixture
def frames():
    rng = np.random.default_rng(20260809)
    mask = np.zeros((64, 64), dtype=bool)
    mask[16:48, 16:48] = True
    return rng, mask


def test_a_third_render_of_the_same_scene_agrees(agreement, frames):
    rng, mask = frames
    result = agreement(_frame(rng), _frame(rng), _frame(rng), mask)
    assert result["agrees"], (
        f"an independent repeat of the governed render is reported as a different picture: "
        f"{result['tool_to_governed_difference']} against {result['bar']}")


def test_the_exposure_the_old_tool_never_applied_closes_the_gate(agreement, frames):
    """The reported defect exactly: an intensity calibrated for an exposure scale, reaching a script with none."""
    rng, mask = frames
    result = agreement(_frame(rng), _frame(rng), _frame(rng, scale=1.0 / 0.0049929), mask)
    assert not result["agrees"], \
        "a frame rendered at 200 times the calibrated exposure passes the agreement bar"
    assert result["tool_to_governed_difference"] > 10 * result["governed_pair_difference"], \
        "the statistic barely separates a blown-out frame from a repeat, so the bar rests on the multiple alone"


def test_a_different_camera_closes_the_gate(agreement, frames):
    rng, mask = frames
    result = agreement(_frame(rng), _frame(rng), _frame(rng, shift=6), mask)
    assert not result["agrees"], "a frame from a different framing of the same stage passes as the same render"


def test_the_bar_is_the_measured_pair_and_not_a_level_someone_picked(agreement, frames):
    rng, mask = frames
    result = agreement(_frame(rng), _frame(rng), _frame(rng), mask)
    assert result["bar"] == pytest.approx(max(2.0 * result["governed_pair_difference"], 0.01)), \
        "the bar is not derived from what the two governed launches of this stage differ by"
    assert result["what"].startswith("masked log-luminance"), "the recorded statistic is not the one applied"


def test_an_unusually_close_governed_pair_cannot_set_an_unreachable_bar(agreement, frames):
    """Two launches that agreed by luck would otherwise fail every honest third render."""
    rng, mask = frames
    identical = _frame(rng)
    result = agreement(identical, identical, _frame(rng), mask)
    assert result["governed_pair_difference"] == 0.0 and result["bar"] == 0.01, \
        "with no floor the bar collapses to zero and no render of this scene could ever pass"
    assert result["agrees"], "a genuine repeat fails against a pair that happened to agree perfectly"


def test_the_difference_is_measured_where_both_frames_have_a_subject(agreement, frames):
    rng, mask = frames
    result = agreement(_frame(rng), _frame(rng), _frame(rng), mask)
    assert result["mask_pixels"] == int(mask.sum()), \
        "the difference is averaged over pixels outside the shared silhouette, where an empty sky would dilute it"


def test_the_gate_block_is_syntactically_whole():
    _, cell = nbsource.cell_containing(CHECK_CELL)
    ast.parse(cell)
