"""A slice of the benchmark refuses an ambiguous boundary, and the script it composes is checked before it is shipped.

The level-of-detail pilot does not restate the benchmark's render setup; it slices three contiguous regions out of
`SWEEP_SCRIPT` by the lines that bound them, so the two cannot drift into different suns, framings or sample-count
recipes. The comment beside it says that if a fragment's boundary ever moves, the slice raises rather than shipping
a pilot that measures something else. It does not, and the difference cost a run.

`w92` removed the benchmark's startup `apply_denoiser(int(spec["denoiser"]))` call, which was the line the third
slice stopped at, and added two calls of the same text further down, in the timing loop and in the calibration.
The boundary did not vanish, which is the only case `.index` reports. It duplicated. So the slice ran to the next
occurrence 171 lines later, the pilot's per-arm setup function silently grew from 141 lines to 312, and it now
contained the benchmark's block-ordering statement `rotation = (block // 2) % len(spp_list)`. `block` is the
benchmark's own loop variable and the pilot has no such thing, so the child died on `NameError: name 'block' is
not defined` after five minutes of container startup and stage loading -- which is the most expensive possible way
to learn that a string appears twice.

Two changes, because either alone would leave the class of defect open.

The boundary must be unique. A line that appears more than once in the benchmark does not identify a position in
it, and `sweep_fragment` now says so by name and count instead of silently taking the first one. The stop line for
the stage-setup fragment becomes the declaration of `DENOISER_SETTING`, which is where that region actually ends:
it is the statement immediately after the framing and render-product setup the fragment exists to reuse, and it
occurs exactly once.

And the composed script is checked before it is written. This script is assembled at run time, so it is the one
piece of container code in this notebook that no static check can reach: the cell-syntax pass, the define-before-use
pass and the compile check all read string literals, and this is not one. The check is for names the script reads
and never binds, at module scope or inside any function it defines, which is exactly the shape of this failure and
is not something a module-scope reading finds, because the offending slice is indented into a function. It runs on
the composed text in about a millisecond, against five minutes of container startup for the same finding.
"""
from __future__ import annotations

from nbedit import Notebook

PILOT_CELL = "def sweep_fragment(first_line, stop_line, indent=0):"
IMPORTS_CELL = "import ast                                        # code identity for step checkpoints, so a fix re-runs the steps it changed"


def _the_builtin_names_are_available(nb: Notebook) -> None:
    nb.sub(
        IMPORTS_CELL + "\n",
        IMPORTS_CELL + "\n"
        "import builtins                                   # the names a composed container script may read without binding\n",
        cell=IMPORTS_CELL,
    )


def _a_boundary_that_appears_twice_is_refused(nb: Notebook) -> None:
    nb.sub(
        "def sweep_fragment(first_line, stop_line, indent=0):\n"
        '    """One contiguous region of the benchmark script, named by the line that opens it and the line that ends it."""\n'
        "    start = SWEEP_SCRIPT.index(first_line)\n"
        "    stop = SWEEP_SCRIPT.index(stop_line, start + len(first_line))\n",
        "def sweep_fragment(first_line, stop_line, indent=0):\n"
        '    """One contiguous region of the benchmark script, named by the line that opens it and the line that ends it.\n'
        "\n"
        "    Both boundaries have to occur exactly once. A line that appears twice does not identify a position, and\n"
        "    taking the first occurrence is how this last shipped a pilot with 171 extra lines in it: w92 removed the\n"
        "    startup call this fragment stopped at and added two of the same text further down, so the slice ran on\n"
        "    into the benchmark's block-ordering code and the child died on a name only the benchmark defines.\n"
        '    """\n'
        "    for role, line in ((\"first\", first_line), (\"stop\", stop_line)):\n"
        "        found = SWEEP_SCRIPT.count(line)\n"
        "        assert found == 1, (\n"
        "            f\"the {role} boundary of this fragment occurs {found} time(s) in the benchmark: {line[:80]!r}. \"\n"
        "            \"A boundary has to name one position, or the slice silently becomes a different region of the \"\n"
        "            \"script and the pilot measures something else\")\n"
        "    start = SWEEP_SCRIPT.index(first_line)\n"
        "    stop = SWEEP_SCRIPT.index(stop_line, start + len(first_line))\n"
        "    assert stop > start, f\"the stop boundary {stop_line[:60]!r} sits above the first {first_line[:60]!r}\"\n",
        cell=PILOT_CELL,
    )


def _the_stage_setup_stops_where_it_ends(nb: Notebook) -> None:
    nb.sub(
        '    "    #<<<SWEEP_STAGE_SETUP>>>", sweep_fragment("def aim_light(light_prim, travel_dir):", "apply_denoiser(int(spec[\\"denoiser\\"]))", indent=4)\n'
        ") + LOD_PILOT_MAIN\n",
        "    # Stops at the declaration of DENOISER_SETTING, which is the statement after the framing and render\n"
        "    # product this fragment exists to reuse, and which occurs once. It used to stop at the benchmark's\n"
        "    # startup denoiser call, and w92 both removed that call and added two more of the same text below.\n"
        '    "    #<<<SWEEP_STAGE_SETUP>>>", sweep_fragment("def aim_light(light_prim, travel_dir):", \'DENOISER_SETTING = "/rtx/pathtracing/optixDenoiser/enabled"\', indent=4)\n'
        ") + LOD_PILOT_MAIN\n",
        cell=PILOT_CELL,
    )


def _the_composed_script_is_read_before_it_is_shipped(nb: Notebook) -> None:
    nb.sub(
        ") + LOD_PILOT_MAIN\n",
        ") + LOD_PILOT_MAIN\n"
        "\n"
        "# This script is assembled here rather than written down, so it is the one piece of container code in this\n"
        "# notebook that no static check can reach: the cell-syntax pass, the define-before-use pass and the compile\n"
        "# check all read string literals. It is read here instead, for names it uses and never binds, which is the\n"
        "# shape the last failure took. A module-scope reading would not have found that one: the slice that carried\n"
        "# it is indented into a function, so the name was only free inside a body.\n"
        "def names_a_script_never_binds(source):\n"
        '    """Every name a script reads that nothing in it binds and no builtin provides, with the line that reads it."""\n'
        "    def bindings(node):\n"
        "        bound = set()\n"
        "        def walk(inner):\n"
        "            if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):\n"
        "                bound.add(inner.name)\n"
        "                return\n"
        "            if isinstance(inner, ast.Name) and isinstance(inner.ctx, (ast.Store, ast.Del)):\n"
        "                bound.add(inner.id)\n"
        "            elif isinstance(inner, ast.Import):\n"
        "                bound.update((a.asname or a.name).split(\".\")[0] for a in inner.names)\n"
        "            elif isinstance(inner, ast.ImportFrom):\n"
        "                bound.update(a.asname or a.name for a in inner.names)\n"
        "            elif isinstance(inner, ast.ExceptHandler) and inner.name:\n"
        "                bound.add(inner.name)\n"
        "            elif isinstance(inner, (ast.Global, ast.Nonlocal)):\n"
        "                bound.update(inner.names)\n"
        "            for child in ast.iter_child_nodes(inner):\n"
        "                walk(child)\n"
        "        walk(node)\n"
        "        return bound\n"
        "\n"
        "    def locals_of(fn):\n"
        "        arguments = fn.args\n"
        "        names = {a.arg for a in list(arguments.posonlyargs) + list(arguments.args) + list(arguments.kwonlyargs)}\n"
        "        names |= {a.arg for a in (arguments.vararg, arguments.kwarg) if a}\n"
        "        # A lambda's body is one expression rather than a list of statements.\n"
        "        for statement in (fn.body if isinstance(fn.body, list) else [ast.Expr(value=fn.body)]):\n"
        "            names |= bindings(statement)\n"
        "        return names\n"
        "\n"
        "    tree = ast.parse(source)\n"
        "    known = set(dir(builtins))\n"
        "    for statement in tree.body:\n"
        "        known |= bindings(statement)\n"
        "    found = {}\n"
        "\n"
        "    def scan(node, scope):\n"
        "        for child in ast.iter_child_nodes(node):\n"
        "            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):\n"
        "                scan(child, scope | locals_of(child))\n"
        "            elif isinstance(child, ast.ClassDef):\n"
        "                scan(child, scope | bindings(child))\n"
        "            elif isinstance(child, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):\n"
        "                inner = set()\n"
        "                for generator in child.generators:\n"
        "                    inner |= bindings(ast.Expr(value=generator.target))\n"
        "                scan(child, scope | inner)\n"
        "            else:\n"
        "                if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load) and child.id not in scope:\n"
        "                    found.setdefault(child.id, child.lineno)\n"
        "                scan(child, scope)\n"
        "\n"
        "    scan(tree, known)\n"
        "    return sorted(found.items(), key=lambda pair: pair[1])\n"
        "\n"
        "_pilot_free = names_a_script_never_binds(LOD_PILOT_SCRIPT)\n"
        "assert not _pilot_free, (\n"
        "    f\"the composed pilot script reads {len(_pilot_free)} name(s) nothing in it binds: \"\n"
        "    + \", \".join(f\"{name} at line {line}\" for name, line in _pilot_free)\n"
        "    + \". The fragments are sliced out of the benchmark by the lines that bound them, so a name only the \"\n"
        "    \"benchmark defines means a slice has taken in more of it than the pilot can run\")\n",
        cell=PILOT_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_builtin_names_are_available(nb)
    _a_boundary_that_appears_twice_is_refused(nb)
    _the_stage_setup_stops_where_it_ends(nb)
    _the_composed_script_is_read_before_it_is_shipped(nb)
