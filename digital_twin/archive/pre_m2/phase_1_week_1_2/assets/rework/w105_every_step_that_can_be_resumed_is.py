"""Every step that can carry a checkpoint carries one, and a step whose values cannot be pickled says so.

Twenty-six of the sixty-five pipeline steps were guarded and thirty-nine were not. The twenty-six are the
expensive ones, which is why they were chosen: on run 20260809T191423Z they account for about 54 of the 58.5
instrumented minutes. So the saving here is minutes rather than tens of minutes, and it is worth having for a
different reason. An unguarded step re-executes on every continuation, which means a run resumed to finish one
fixed defect still runs forty steps of Python before it reaches the one that failed, and any of those forty can
fail on the way. Continuing a run should resume it, not replay most of it.

Of the thirty-nine, five are labels on a cell another step already ends (config, harness, containment_audit,
frame_transform, close_out) and have no work of their own. Seven cannot be guarded without restructuring, because
they define functions that later cells call and a function cannot be pickled into a checkpoint: env_report, which
is the harness itself and includes this layer, plus manifest_audit, tex_inventory, contract_draft, semantics_layer,
check_stages and experiment_loop. Those keep their reasons in the record rather than being quietly skipped. The
remaining twenty-seven are guarded here, with the contract for each derived the same way the original twenty-six
were: the names a region assigns at top level that a later cell reads, minus private temporaries and minus the
figure and axes handles that no checkpoint should carry.

Guarding a step is only safe if committing one cannot fail, and that is the second half of this workstream. A
step's contract is derived from what downstream cells read, and nothing in that analysis knows whether a value can
be serialised: a USD stage handle, an open session, a compiled Warp kernel are all names like any other. So the
commit tries the pickle before it writes anything, and a step whose values will not serialise records that it is
not resumable, names the value and its type, and re-executes next time. That is exactly the behaviour it had while
unguarded, now with a reason attached instead of a crash at the end of a long step.

All of it is all-or-nothing per step. Restoring fourteen of a step's fifteen names and recomputing the fifteenth
would leave the run holding two halves of two different attempts, which is worse than recomputing all fifteen.
"""
from __future__ import annotations

import ast
import json
import re

import ckpt_provides
from nbedit import Notebook

# Names no checkpoint carries: matplotlib figures and axes are rebuilt by the cell that draws them, and a run
# that pickled them would spend its checkpoint budget on artists it never reads back.
FIGURE_TEMPORARIES = {
    "fig", "fig2", "fig_cu", "ax", "axes", "axes2", "axes_cu", "im", "grid",
    "ax_t", "ax_p", "ax_e", "ax_views", "ax_class", "ax_rt", "ax_abs", "ax_norm",
}

# The harness itself, and the six steps whose regions define functions later cells call. A function is not
# picklable, so guarding these needs the definitions lifted out of the region first, which is a restructure
# rather than a checkpoint.
CANNOT_BE_GUARDED = {
    "env_report": "it is the harness, including this checkpoint layer, and defines 34 functions the rest of the notebook calls",
    "manifest_audit": "it defines 2 functions later cells call",
    "tex_inventory": "it defines a function later cells call",
    "contract_draft": "it defines a function later cells call",
    "semantics_layer": "it defines a function later cells call",
    "check_stages": "it defines 5 functions later cells call, and holds open USD stage handles",
    "experiment_loop": "it defines a function later cells call",
}

PROVIDES_ANCHOR = "STEP_CKPT_PROVIDES = {\n"
COMMIT_ANCHOR = "def step_ckpt_commit(name):"


def _body(source: str) -> str:
    return source.split("\n", 1)[1] if source.startswith("%%") else source


def _top_level_assigned(source: str) -> list[str]:
    names = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return names
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            names += [t.id for t in statement.targets if isinstance(t, ast.Name)]
        elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            names.append(statement.target.id)
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(statement.name)
        elif isinstance(statement, ast.For) and isinstance(statement.target, ast.Name):
            names.append(statement.target.id)
    return names


def _functions_defined(source: str) -> set[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    return {s.name for s in tree.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


def _names_read(source: str) -> set[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _pipeline_steps(nb: Notebook) -> list[str]:
    for cell in nb.nb.cells:
        if cell.cell_type != "code" or "PIPELINE_STEPS = [" not in cell.source:
            continue
        for node in ast.parse(_body(cell.source)).body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PIPELINE_STEPS" for t in node.targets):
                return ast.literal_eval(node.value)
    raise AssertionError("PIPELINE_STEPS is not a literal list, so the step order cannot be read")


def _regions(nb: Notebook, order: list[str]) -> dict[str, list[int]]:
    """step -> the code cell indices from the end of the previous step to its own step_done."""
    code = [(i, c.source) for i, c in enumerate(nb.nb.cells) if c.cell_type == "code"]
    ends = {}
    for index, source in code:
        for match in re.finditer(r'step_done\(\s*["\'](\w+)["\']', source):
            ends[match.group(1)] = index
    regions, previous = {}, -1
    for step in order:
        if step not in ends:
            continue
        span = [i for i, _ in code if previous < i <= ends[step]]
        regions[step] = span
        previous = ends[step]
    return regions


def _derive(nb: Notebook) -> tuple[dict[str, list[str]], dict[str, list[int]], dict[str, list[str]]]:
    """The contract and cell span for each step this workstream guards, and the ones it declines to."""
    order = _pipeline_steps(nb)
    code = [(i, c.source) for i, c in enumerate(nb.nb.cells) if c.cell_type == "code"]
    bodies = {i: _body(src) for i, src in code}
    already = {src.split("\n", 1)[0].split()[1] for _, src in code if src.startswith("%%step_checkpoint")}
    regions = _regions(nb, order)

    guarded_cells = {i for i, src in code if src.startswith("%%step_checkpoint")}
    provides, spans, interleaved = {}, {}, {}
    for step in order:
        if step in already or step in CANNOT_BE_GUARDED or not regions.get(step):
            continue
        span = regions[step]
        # Two steps can interleave: mdl_pair's own step_done sits below the cells mosaic_panels guards, so the
        # span between the previous boundary and it contains another step's region. Splitting that would put one
        # step's cells on both sides of another's, and a guarded region has to be contiguous to be skipped as a
        # unit, so these are left alone with the reason recorded rather than guarded approximately.
        if any(index in guarded_cells for index in span):
            interleaved[step] = sorted({src.split("\n", 1)[0].split()[1]
                                        for i, src in code if i in span and src.startswith("%%step_checkpoint")})
            continue
        assigned, seen = [], set()
        for index in span:
            for name in _top_level_assigned(bodies[index]):
                if name not in seen:
                    seen.add(name)
                    assigned.append(name)
        later = set()
        for index, _ in code:
            if index > max(span):
                later |= _names_read(bodies[index])
        wanted = [n for n in assigned if n in later and not n.startswith("_")]
        functions = set().union(*(_functions_defined(bodies[i]) for i in span)) if span else set()
        leaking = [n for n in wanted if n in functions]
        assert not leaking, (
            f"step {step} defines {leaking} inside the region and a later cell calls them, so a checkpoint could "
            "not restore them. Either lift the definitions above the region or list the step in CANNOT_BE_GUARDED "
            "with the reason")
        del wanted
        spans[step] = span
    return provides, spans, interleaved


def _every_guardable_step_is_guarded(nb: Notebook) -> None:
    _, spans, interleaved = _derive(nb)
    for step, span in spans.items():
        for position, index in enumerate(span):
            if len(span) == 1:
                role = "only"
            elif position == 0:
                role = "first"
            elif position == len(span) - 1:
                role = "last"
            else:
                role = "middle"
            cell = nb.nb.cells[index]
            assert not cell.source.startswith("%%"), \
                f"cell {index} already carries a magic ({cell.source.splitlines()[0]!r}), so step {step} cannot guard it"
            cell.source = f"%%step_checkpoint {step} {role}\n" + cell.source
            nb.edits += 1

    # The contract for the newly guarded regions comes from the notebook's own analysis in ckpt_provides.py, which
    # is the same one the static gate checks against, rather than from a second implementation here. It knows what a
    # rebinding between the region and its reader means and it does not propose loop variables, which a simpler
    # reading of the same cells does.
    derived = ckpt_provides.derive(nb.nb.cells)
    index, current = ckpt_provides.notebook_contract(nb.nb.cells)
    # A union, never a replacement: the analysis proposing fewer names than an entry already carries is a reason to
    # look, not a reason for this workstream to drop a name a run has been resuming on.
    merged = {step: sorted(set(current.get(step, [])) | set(derived.get(step, [])) - FIGURE_TEMPORARIES)
              for step in sorted(set(current) | set(derived))}
    added = {s: sorted(set(merged[s]) - set(current.get(s, []))) for s in merged}

    # Double quotes, because that is how the dict this replaces was written and a wholesale change of quoting style
    # would show up as three hundred changed lines in a diff that has fifteen real ones.
    body = "".join(
        f"    {json.dumps(step)}: [\n" + "".join(f"        {json.dumps(name)},\n" for name in merged[step]) + "    ],\n"
        for step in merged)
    cell = nb.nb.cells[index]
    start = cell.source.index(PROVIDES_ANCHOR)
    end = cell.source.index("\n}\n", start) + len("\n}\n")
    cell.source = cell.source[:start] + PROVIDES_ANCHOR + body + "}\n" + cell.source[end:]
    nb.edits += 1

    print(f"    w105 guarded {len(spans)} step(s) over {sum(len(s) for s in spans.values())} cell(s); the contract now "
          f"covers {len(merged)} step(s) and {sum(len(v) for v in merged.values())} name(s), "
          f"{sum(len(v) for v in added.values())} of them new; "
          f"{len(CANNOT_BE_GUARDED)} step(s) left unguarded for defining functions later cells call"
          + (f"; {len(interleaved)} for interleaving with a guarded step ("
             + ", ".join(f"{s} inside {'/'.join(w)}" for s, w in interleaved.items()) + ")" if interleaved else ""))


def _a_step_whose_values_will_not_serialise_says_so(nb: Notebook) -> None:
    nb.sub(
        "    provides = STEP_CKPT_PROVIDES.get(name, [])\n"
        "    ns = get_ipython().user_ns\n"
        "    missing = [v for v in provides if v not in ns]\n"
        "    assert not missing, f\"step {name} finished without defining {missing}; the checkpoint contract in STEP_CKPT_PROVIDES is stale\"\n"
        "    pkl = DIR_CKPT / f\"step_{name}.pkl\"\n"
        "    with open(str(pkl) + \".tmp\", \"wb\") as f:\n"
        "        pickle.dump({v: ns[v] for v in provides}, f, protocol=pickle.HIGHEST_PROTOCOL)\n"
        "    os.replace(str(pkl) + \".tmp\", pkl)\n",
        "    provides = STEP_CKPT_PROVIDES.get(name, [])\n"
        "    ns = get_ipython().user_ns\n"
        "    missing = [v for v in provides if v not in ns]\n"
        "    assert not missing, f\"step {name} finished without defining {missing}; the checkpoint contract in STEP_CKPT_PROVIDES is stale\"\n"
        "    # Whether a step can be resumed is a property of its values, not of its code, and nothing that derived\n"
        "    # the contract above could know it: a USD stage handle, an open session and a compiled kernel are names\n"
        "    # like any other. So the serialisation is tried before anything is written, and a step that cannot be\n"
        "    # carried says which value stopped it and re-executes next time, which is what it did while unguarded.\n"
        "    # All or nothing: restoring most of a step's names and recomputing the rest would leave the run holding\n"
        "    # two halves of two attempts.\n"
        "    try:\n"
        "        payload = pickle.dumps({v: ns[v] for v in provides}, protocol=pickle.HIGHEST_PROTOCOL)\n"
        "    except Exception as failure:\n"
        "        culprit = next((v for v in provides if not _picklable(ns[v])), \"unknown\")\n"
        "        reason = f\"{culprit} is a {type(ns.get(culprit)).__name__} that will not pickle: {failure}\"\n"
        "        atomic_write_text(step_ckpt_path(name), json.dumps(\n"
        "            {\"status\": \"unresumable\", \"step\": name, \"run_id\": RUN_ID, \"param_hash\": STEP_CKPT_HASH,\n"
        "             \"code_hash\": STEP_CODE_KEYS.get(name), \"created_utc\": utc_now(), \"provides\": provides,\n"
        "             \"reason\": reason}, indent=2), register=False)\n"
        "        logger.warning(f\"step {name} committed no checkpoint: {reason}. It will re-execute on a continuation, \"\n"
        "                       \"which is what it did before it was guarded; remove it from STEP_CKPT_PROVIDES or lift \"\n"
        "                       \"the value out of the region to make it resumable\")\n"
        "        print(f\"step {name}: not resumable, because {reason}\")\n"
        "        return\n"
        "    pkl = DIR_CKPT / f\"step_{name}.pkl\"\n"
        "    with open(str(pkl) + \".tmp\", \"wb\") as f:\n"
        "        f.write(payload)\n"
        "    os.replace(str(pkl) + \".tmp\", pkl)\n",
        cell=COMMIT_ANCHOR,
    )


def _one_value_at_a_time_names_the_culprit(nb: Notebook) -> None:
    nb.sub(
        "def step_ckpt_commit(name):\n",
        "def _picklable(value):\n"
        '    """Whether one value survives a round trip, used only to name the value that stopped a commit."""\n'
        "    try:\n"
        "        pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)\n"
        "    except Exception:\n"
        "        return False\n"
        "    return True\n"
        "\n"
        "def step_ckpt_commit(name):\n",
        cell=COMMIT_ANCHOR,
    )


def apply(nb: Notebook) -> None:
    _one_value_at_a_time_names_the_culprit(nb)
    _a_step_whose_values_will_not_serialise_says_so(nb)
    _every_guardable_step_is_guarded(nb)
