"""The pilot's script is sliced out of the benchmark, so its boundaries have to name one position each.

The level-of-detail pilot does not restate the benchmark's render setup: it slices three contiguous regions out of
SWEEP_SCRIPT by the lines that bound them, so the two cannot drift into different suns, framings or sample-count
recipes. That only holds while each boundary identifies one position. w92 removed the startup
`apply_denoiser(int(spec["denoiser"]))` call the third slice stopped at and added two of the same text lower down,
so the slice ran on for another 171 lines, took in the benchmark's block-ordering statement, and the pilot child
died on `NameError: name 'block' is not defined` after five minutes of container startup.

These tests compose the script the way the notebook composes it and read the result, because the composition
happens at run time and no other check in this project can see it.
"""
from __future__ import annotations

import ast

import nbsource


def pilot_literals():
    """LOD_PILOT_PREAMBLE and LOD_PILOT_MAIN as the notebook assigns them."""
    _, cell = nbsource.cell_containing("def sweep_fragment(first_line, stop_line, indent=0):")
    literals = {}
    for node in ast.parse(cell).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    literals[target.id] = node.value.value
    return literals


def boundaries():
    """marker -> (first, stop, indent) for each fragment, paired with the placeholder it replaces.

    Paired rather than collected in walk order, because the three calls are arguments to chained `.replace`
    calls and nothing guarantees a traversal visits them in the order the notebook applies them.
    """
    _, cell = nbsource.cell_containing("def sweep_fragment(first_line, stop_line, indent=0):")
    found = {}
    for node in ast.walk(ast.parse(cell)):
        if not (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "replace" and len(node.args) == 2):
            continue
        marker, replacement = node.args
        if not (isinstance(marker, ast.Constant) and isinstance(replacement, ast.Call)
                and getattr(replacement.func, "id", None) == "sweep_fragment"):
            continue
        indent = next((int(kw.value.value) for kw in replacement.keywords if kw.arg == "indent"), 0)
        found[marker.value] = (replacement.args[0].value, replacement.args[1].value, indent)
    assert len(found) == 3, f"expected three sliced fragments, found {sorted(found)}"
    return found


def slice_between(first, stop, indent=0):
    """One region of the benchmark, sliced and indented the way sweep_fragment does it."""
    _, sweep = nbsource.embedded_script("SWEEP_SCRIPT")
    start = sweep.index(first)
    end = sweep.index(stop, start + len(first))
    body = sweep[start:end].rstrip() + "\n"
    return "".join((" " * indent + line if line.strip() else line) for line in body.splitlines(keepends=True))


def compose(overrides=None):
    """The pilot script, assembled exactly as the notebook assembles it."""
    literals = pilot_literals()
    script = literals["LOD_PILOT_PREAMBLE"]
    for marker, (first, stop, indent) in boundaries().items():
        first, stop = (overrides or {}).get(marker, (first, stop))
        script = script.replace(marker, slice_between(first, stop, indent))
    return script + literals["LOD_PILOT_MAIN"]


def test_every_boundary_names_exactly_one_position():
    """A line that appears twice does not identify a position, and taking the first is how this last broke."""
    _, sweep = nbsource.embedded_script("SWEEP_SCRIPT")
    ambiguous = []
    for first, stop, _ in boundaries().values():
        for role, line in (("first", first), ("stop", stop)):
            found = sweep.count(line)
            if found != 1:
                ambiguous.append(f"{role} boundary {line[:60]!r} occurs {found} time(s)")
    assert not ambiguous, "; ".join(ambiguous)


def test_the_slicer_refuses_an_ambiguous_boundary():
    _, cell = nbsource.cell_containing("def sweep_fragment(first_line, stop_line, indent=0):")
    assert "found = SWEEP_SCRIPT.count(line)" in cell and "assert found == 1" in cell, \
        "the slicer has to check that a boundary occurs once, because .index reports a boundary that vanished and not one that duplicated"


def test_the_composed_script_parses():
    ast.parse(compose())


def test_the_composed_script_reads_no_name_it_never_binds():
    """The failure this exists to prevent, checked the way the notebook now checks it."""
    env = {"ast": ast, "builtins": __import__("builtins")}
    check = nbsource.load_function("names_a_script_never_binds", env)
    free = check(compose())
    assert not free, (
        f"the composed pilot reads {free}, which nothing in it binds. A name only the benchmark defines means a "
        "slice has taken in more of the benchmark than the pilot can run")


def test_the_check_would_catch_the_failure_it_was_written_for():
    """Against the slice as it was: the stage-setup fragment running on to the second denoiser call."""
    env = {"ast": ast, "builtins": __import__("builtins")}
    check = nbsource.load_function("names_a_script_never_binds", env)
    broken = compose(overrides={"    #<<<SWEEP_STAGE_SETUP>>>":
                                ("def aim_light(light_prim, travel_dir):", 'apply_denoiser(int(spec["denoiser"]))')})
    free = dict(check(broken))
    assert "block" in free, \
        f"the check does not find the name that killed the pilot, so it would not have prevented that run: {free}"


def test_the_stage_setup_fragment_provides_what_the_preamble_returns():
    """build_arm returns six names out of the fragment, and a fragment missing one raises inside the container."""
    first, stop, indent = boundaries()["    #<<<SWEEP_STAGE_SETUP>>>"]
    fragment = slice_between(first, stop, indent)
    for name in ("def place_camera", "rp =", "environment =", "rt_subframes =", "radius =", "distance ="):
        assert name in fragment, \
            f"the stage-setup fragment does not bind {name!r}, which build_arm returns to the pilot"
    assert "rotation = (block // 2)" not in fragment, \
        "the fragment contains the benchmark's block ordering, which reads a loop variable the pilot has no equivalent of"


def test_the_pilot_holds_one_render_product_at_a_time():
    """Destroying one of a pair leaves the graph referencing it, and every product created after returns zeros.

    The benchmark tears down its timing product immediately before its quality loop, calling the second buffer a
    doubling of the pass cost. The pilot kept it, so every frame rendered with two products attached, and the
    frame after the first primed for sixty-four real-time frames without seeing light.
    """
    literals = pilot_literals()
    preamble, body = literals["LOD_PILOT_PREAMBLE"], literals["LOD_PILOT_MAIN"]
    assert "rp.destroy()" in preamble and "annot.detach()" in preamble, \
        "the arm's own product has to be torn down where the setup that created it ends, as the benchmark tears down its own"
    assert '"render_product": rp' not in preamble, \
        "a destroyed product must not be handed to the caller, or the arm ends by destroying it a second time"
    assert 'context["render_product"]' not in body, \
        "the pilot no longer holds that product, so nothing downstream may reach for it"


def test_the_arms_teardown_matches_the_benchmarks():
    """The same three lines in the same order, so the two cannot drift on the thing that broke this.

    Anchored on the teardown rather than on its first line, because the stage setup attaches those same
    annotators with a loop that opens identically.
    """
    teardown = "for annot in annots.values():\nannot.detach()\nrp.destroy()"

    def flowed(text):
        return "\n".join(line.strip() for line in text.splitlines())

    _, sweep = nbsource.embedded_script("SWEEP_SCRIPT")
    assert teardown in flowed(sweep), "the benchmark no longer tears its timing product down the way this mirrors"
    assert teardown in flowed(pilot_literals()["LOD_PILOT_PREAMBLE"]), \
        "the pilot's teardown should be the benchmark's, so a change to one is visible against the other"


def test_the_pilot_carries_no_render_policy_of_its_own():
    """The whole point of slicing is that the pilot cannot configure its renderer differently from the benchmark.

    Reading a setting back for the record is not configuring it, so this is about writes.
    """
    body = pilot_literals()["LOD_PILOT_MAIN"]
    for write in ("settings.set(", "set_render_pathtraced("):
        assert write not in body, \
            f"the pilot's own body calls {write!r}; a pilot that configured its renderer would be measuring that instead of the asset"
