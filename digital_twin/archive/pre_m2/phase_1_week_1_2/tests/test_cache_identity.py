"""Derived data is an input to the picture, so it is named for what it was derived from.

The deployment-path check failed on agreement by 0.12556 decades of log radiance where two governed launches
of the same stage differ by 0.00087, and for six launches the cache explained it: the probe returned a
scene-linear mean of 0.9688 against a directory created empty and 0.7234 against the shared per-user root,
three times out of three. Four sequential launches against one directory then returned 0.7234, 0.7234, 0.9691,
0.7234, the first against an empty one. The renderer shades the sunshield in one of two discrete ways and the
cache predicts neither, so the disagreement is recorded elsewhere and is not what these tests are about.

What they hold is what survived: a step cannot read conversions made under inputs it does not answer to, the
reclaimer pays for the keying that makes that true, a frame records which cache it was derived with so the
question can be answered from an artifact instead of from a day of rendering, and both halves of the render
path agree about which directory to bind.
"""
from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

import nbsource

WRAPPER = nbsource.P1_ROOT / "assets/site_tools/jwst-gui"
INSTALLED_WRAPPER = Path(shutil.which("jwst-gui") or "/usr/local/bin/jwst-gui")
CHECK_CELL = 'render_spec_index_path = DIR_INTERFACE / "render_spec_index.json"'
# The two states the same probe returns from one specification, and the sequence that showed the cache does
# not choose between them.
BRIGHT_MEAN, DARK_MEAN = 0.968777, 0.723352
ONE_DIRECTORY_IN_SEQUENCE = (DARK_MEAN, DARK_MEAN, 0.969091, DARK_MEAN)

# --- no step reads conversions it cannot account for ------------------------------------------------------

def test_no_kit_cache_is_named_for_its_purpose_alone():
    """A directory named `brdf_calibration` is reused by every configuration that ever renders one."""
    stragglers = []
    for index, source in nbsource.code_cells():
        for line in source.splitlines():
            if re.search(r'OV_CACHE_ROOT\s*/\s*f?"', line) and "kit_cache(" not in line and "def kit_cache" not in line:
                if "latency_" in line or "knob(" in line or "__{CACHE_KEY}" in line:
                    continue  # per-run by name, the knob default the key is applied to at use, and the keying itself
                stragglers.append(f"cell {index}: {line.strip()}")
    assert not stragglers, (
        "these caches are named for what they hold and not for what derived it, so a run with different inputs "
        "reads conversions made from something else:\n" + "\n".join(stragglers))

def test_every_step_that_binds_a_cache_binds_a_keyed_one():
    bound = [line.strip() for _, source in nbsource.code_cells()
             for line in source.splitlines()
             if "render_mounts(" in line and "def render_mounts" not in line]
    assert bound, "no cache mounts found, which means this test is looking in the wrong place"
    for line in bound:
        assert "kit_cache(" in line or "cache_dir" in line or "warm_cache_dir" in line or "physics_cache" in line or "validator_cache" in line, (
            f"this mount binds a directory whose name does not say what derived its contents: {line}")

def test_the_two_unkeyed_caches_are_the_ones_that_are_empty_by_construction():
    """The render baseline creates its own empty every launch, which is stronger than keying it."""
    _, baseline = nbsource.function_source("baseline_lane")
    assert "shutil.rmtree(cache_dir)" in baseline and "cache_dir.mkdir(parents=True)" in baseline, (
        "the render baseline's cache is unkeyed because it is recreated empty for every launch; if that stopped "
        "being true it needs a key like every other cache")

def test_the_validator_binds_the_name_off_its_knob_under_this_run_s_key():
    line = next(line for _, source in nbsource.code_cells() for line in source.splitlines()
                if "validator_cache =" in line)
    assert "kit_cache(" in line and "VALIDATOR_KIT_CACHE" in line, (
        f"the validator's cache should be the knob's name under this run's key, not the knob's path: {line.strip()}")

# --- the key names everything that can change what is derived ---------------------------------------------

def test_the_key_covers_the_configuration_the_inputs_and_the_image():
    sources = nbsource.block("CACHE_KEY_SOURCES = {", "CACHE_KEY_SOURCES = {", "def kit_cache")
    for name in ("stable_config_hash", "input_manifest_sha", "container_image"):
        assert name in sources, (
            f"the cache key does not include {name}, so a change to it silently reuses derived data made before it")

def test_the_key_is_a_hash_of_its_own_sources_and_nothing_else():
    line = next(line for _, source in nbsource.code_cells() for line in source.splitlines()
                if line.startswith("CACHE_KEY = "))
    assert "CACHE_KEY_SOURCES" in line and "sha256" in line, (
        f"the key must be derived from the sources it publishes, or the two can disagree: {line}")
    assert re.search(r"\[:\d+\]", line), "the key is a directory name component, so it is truncated deliberately"

def test_the_key_changes_when_any_source_changes():
    """The composition itself, evaluated the way the notebook composes it."""
    def key(**sources):
        return hashlib.sha256("\n".join(f"{k}={v}" for k, v in sorted(sources.items())).encode()).hexdigest()[:12]

    base = dict(stable_config_hash="a", input_manifest_sha="b", container_image="c")
    assert key(**base) == key(**base), "the same inputs must reuse the same cache or nothing is ever warm"
    for field in base:
        moved = dict(base, **{field: "changed"})
        assert key(**moved) != key(**base), f"a change to {field} left the cache key alone"

def test_a_purpose_is_a_name_rather_than_a_path():
    _, source = nbsource.function_source("kit_cache")
    assert '"/" not in str(purpose)' in source, (
        "kit_cache builds a directory name; handed a path it would silently key nothing")

# --- keying them is what makes them accumulate ------------------------------------------------------------

def test_the_reclaimer_collects_directories_keyed_to_inputs_nothing_answers_to():
    _, source = nbsource.function_source("reclaim_cold_caches")
    assert 'glob("*__*")' in source and "CACHE_KEY" in source, (
        "keying the caches multiplies them by every configuration that has ever run here; the reclaimer has to "
        "collect the superseded keys or the cache root grows without bound")

def test_the_reclaimer_still_spares_this_run_and_anything_recent():
    _, source = nbsource.function_source("reclaim_cold_caches")
    assert "RUN_ID in path.name" in source and "st_mtime > cutoff" in source, (
        "a concurrently executing run's cache must survive this pass")

def test_the_reclaimer_never_collects_the_key_this_run_derives_into():
    _, source = nbsource.function_source("reclaim_cold_caches")
    assert 'f"__{CACHE_KEY}" not in p.name' in source, (
        "the current key is what this run is filling; collecting it would make every step cold for no reason")

# --- a frame records the cache it was derived with --------------------------------------------------------

def test_the_launcher_marks_the_directory_it_binds():
    _, source = nbsource.function_source("render_mounts")
    assert "dt_p1_cache.json" in source and "CACHE_KEY" in source, (
        "the mark is how a frame states which cache it came from; without it the reader is back to bisecting")

def test_the_probe_reports_what_was_in_the_cache_before_it_started():
    _, probe = nbsource.embedded_script("LATENCY_PROBE")
    assert "def cache_state(" in probe, "the probe records no cache provenance"
    assert '"cache": cache_at_start' in probe, "the cache state is gathered and then not recorded"
    for field in ("entries", "bytes", "marked_by", "empty_at_start"):
        assert field in probe, f"the cache record omits {field}, which is part of saying whether it was this run's"

def test_the_mark_itself_is_not_counted_as_cache_content():
    _, probe = nbsource.embedded_script("LATENCY_PROBE")
    assert 'name == "dt_p1_cache.json"' in probe, (
        "an empty directory the launcher marked would otherwise report one file and never look empty")

def test_the_probe_reads_the_cache_before_the_renderer_fills_it():
    _, probe = nbsource.embedded_script("LATENCY_PROBE")
    assert probe.index("cache_at_start = cache_state(") < probe.index("mark(\"container_ready\")"), (
        "the question is what the launch inherited, so it has to be asked before the launch answers it")

# --- both halves of the render path agree on which directory to bind --------------------------------------

def test_the_specification_publishes_the_cache_the_study_derived_into():
    block = nbsource.block(CHECK_CELL, "render_spec_index = {", "render_spec_index_path")
    assert '"cache"' in block and "latency_{RUN_ID}_{tool_stage}" in block, (
        "the deployment path has to be told which cache the frame it is compared against was derived with")
    assert "if_unwritable" in block, (
        "a member rendering under another account cannot write the study's cache, and needs to be told what to do "
        "instead rather than falling back to the shared root the study just ruled out")

def test_the_tool_binds_the_published_cache_for_a_governed_stage():
    source = WRAPPER.read_text()
    assert "SPEC_CACHE" in source and "'cache', {}" in source.replace('"', "'"), (
        "the wrapper does not read the cache the specification names")
    assert '"${RENDER_CACHE}":/isaac-sim/kit/cache' in source, (
        "the wrapper reads the published cache and then binds something else")

def test_an_unwritable_published_cache_falls_back_to_an_empty_one_rather_than_the_shared_root():
    source = WRAPPER.read_text()
    fallback = source[source.index("SPEC_CACHE"):source.index("RENDER_CMD=(srun")]
    assert "governed_$(date" in fallback and "-w " in fallback, (
        "a cache another account owns has to become an empty directory of the caller's own, which is slower and "
        "sound, rather than the shared root, which is fast and is the defect")

def test_a_quick_look_keeps_the_shared_root():
    source = WRAPPER.read_text()
    assert 'RENDER_CACHE="/data/shared/ov-cache/kit-6.0/${USER}"' in source, (
        "an ungoverned quick-look is calibrated against nothing and says so; it has no reason to pay a cold compile")

def test_the_deployment_check_refuses_a_frame_derived_against_a_foreign_cache():
    block = nbsource.block(CHECK_CELL, "tool_record = json.loads", "tool_content = image_content_metrics")
    assert "empty_at_start" in block and "_tool_cache_key == CACHE_KEY" in block, (
        "the two states in which the comparison means what it says are this run's cache and no cache; the check "
        "has to name both and refuse the rest")

def test_the_frame_s_own_record_carries_the_cache():
    block = nbsource.block(CHECK_CELL, "sidecar.json", "record_artifact(tool_png")
    assert '"cache": _tool_cache' in block, (
        "the sidecar is what a reader has months later, and the cache is now known to change the radiometry")

# --- the caller's shell is not the render's environment ---------------------------------------------------

def test_the_tool_unsets_what_the_run_s_own_steps_unset():
    _, notebook_prologue = nbsource.function_source("gpu_step_cmd")
    unset = re.search(r"unset ([A-Z_ ]+);", notebook_prologue).group(1).split()
    wrapper = WRAPPER.read_text()
    render_cmd = wrapper[wrapper.index("RENDER_CMD=(srun"):]
    for name in unset:
        assert name in render_cmd, (
            f"the run's own steps unset {name} before handing over and the deployed command does not, so the two "
            f"launches differ in something the caller can set; the kernel's MPLBACKEND alone stops five Isaac "
            f"extensions from starting")

def test_the_installed_tool_is_the_committed_one():
    assert INSTALLED_WRAPPER.read_text() == WRAPPER.read_text(), (
        f"{INSTALLED_WRAPPER} is what a run executes and it differs from the committed {WRAPPER}")

# --- the finding this all answers to ----------------------------------------------------------------------

def test_the_change_does_not_claim_the_cause_it_was_written_for():
    """The keying is kept on its own merits; the diagnosis it started as was refuted and says so."""
    rework = (nbsource.P1_ROOT / "assets/rework/w96_a_cache_is_part_of_the_configuration.py").read_text()
    assert "0.7234, 0.7234, 0.9691, 0.7234" in rework, (
        "the sequence that refuted the cache is the reason a later reader should not re-derive it; it belongs in "
        "the change, not in a chat log")
    assert "The cache predicts nothing" in " ".join(rework.split()), (
        "a change whose stated reason was disproved has to say so where the change is, or the next reader inherits "
        "a confident wrong explanation for a defect that is still open")
    for number in ("0.12556", "0.00087"):
        assert number in rework, f"the failure that started this is not quantified: {number} is missing"
