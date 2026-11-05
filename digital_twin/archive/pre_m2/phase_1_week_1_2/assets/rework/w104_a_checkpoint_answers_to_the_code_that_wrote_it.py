"""Every step checkpoint is keyed to the code that produced it, so fixing a defect re-runs that step and not the rest.

A step checkpoint used to validate on one thing: the frozen configuration hash. That is the right gate for a knob
change and no gate at all for a code change, which is what almost every rerun of this notebook actually is. Two
consequences, both of which have happened here.

The first is waste. A defect fixed in one step's script invalidates nothing, so continuing the run is correct and
cheap, but a fresh run recomputes all sixty-five steps because a fresh directory has no checkpoints. w103 fixed
the directory. This fixes what happens once the run is in it.

The second is worse and quieter. A step that committed a wrong result keeps that result across a fix, because the
fix does not touch a knob and the checkpoint still validates. The sample-count ladder is the case in hand: the
256-sample rung returned black frames, and the only reason a continuation re-ran it is that the assertion stopped
it before it could commit. Had it committed a wrong number instead of raising, w102's fix would have left the
wrong number in place and the run would have reported it.

So a checkpoint carries the identity of the code that produced it, and that identity is a Merkle key over three
things: the step's own guarded cells, the transitive closure of the module-level names those cells read, and the
keys of the steps whose variables it consumes. A change anywhere in that cone changes the key and the step
re-executes; a change outside it does not. Fixing SWEEP_SCRIPT re-runs the sweep and what reads the sweep, and
leaves the thirty steps above it alone, which is the distinction the configuration hash cannot draw.

Three details decide whether this is usable rather than merely correct.

Code identity is the executable content, not the text. The fragments are parsed and unparsed through the AST with
docstrings removed, so reformatting a cell, rewrapping a comment or correcting the prose in a docstring changes
nothing. This is the lesson STABLE_CONFIG_HASH already learned the hard way: hashing a knob's explanatory note
invalidated six committed checkpoints and re-executed a 150-second probe on a resume meant to skip it.

The input manifest is in every key. A raw asset whose bytes changed under an unchanged configuration used to
satisfy every checkpoint in the tree, because the config records the path and not the content.

The code a checkpoint answers to is the code that ran. An interactive kernel executes the copy the browser holds,
which is not always the copy on disk: this notebook has twice been debugged against a defect that was already
fixed on disk. So the magic compares the body it was handed against the body the file holds for that step, and
stops with the remedy rather than committing a checkpoint whose key describes a program that did not run.
"""
from __future__ import annotations

from nbedit import Notebook

IMPORTS_CELL = "import pickle                                      # step-checkpoint variable snapshots for pause-and-resume"
CKPT_CELL = "STEP_CKPT_HASH = STABLE_CONFIG_HASH"
MAGIC_CELL = "def step_checkpoint(line, cell):"


def _the_parser_is_imported(nb: Notebook) -> None:
    nb.sub(
        IMPORTS_CELL + "\n",
        IMPORTS_CELL + "\n"
        "import ast                                        # code identity for step checkpoints, so a fix re-runs the steps it changed\n",
        cell=IMPORTS_CELL,
    )


def _a_step_knows_which_code_it_answers_to(nb: Notebook) -> None:
    """Placed below STEP_CKPT_PROVIDES, whose contract says which step provides the names another one consumes."""
    nb.sub(
        "_STEP_CKPT_ACTIVE = {}\n_STEP_CKPT_T0 = {}\n",
        "# Code identity, one key per step. The configuration hash above answers for the knobs; this answers for the\n"
        "# program. Both are needed: a knob change and a code change are both reasons a committed result no longer\n"
        "# describes what this notebook would now produce, and only one of them was ever checked.\n"
        "STEP_CODE_SOURCE = P1_ROOT / \"phase1_weeks1_2.ipynb\"\n"
        "\n"
        "def executable_content(source):\n"
        '    """The code in a fragment with comments, formatting and docstrings removed.\n'
        "\n"
        "    Parsed and unparsed rather than hashed as text, so rewrapping a comment, reformatting a cell or\n"
        "    correcting the prose in a docstring does not invalidate a committed step. STABLE_CONFIG_HASH learned\n"
        "    this by hashing knob notes and re-executing a probe a resume was supposed to skip.\n"
        '    """\n'
        "    tree = ast.parse(source)\n"
        "    for node in ast.walk(tree):\n"
        "        if not isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):\n"
        "            continue\n"
        "        body = node.body\n"
        "        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):\n"
        "            node.body = body[1:] or [ast.Pass()]\n"
        "    return ast.unparse(tree)\n"
        "\n"
        "def step_regions(cell_sources):\n"
        '    """step name -> the bodies of its guarded cells, in notebook order."""\n'
        "    regions = {}\n"
        "    for source in cell_sources:\n"
        "        if not source.startswith(\"%%step_checkpoint\"):\n"
        "            continue\n"
        "        head, _, body = source.partition(\"\\n\")\n"
        "        regions.setdefault(head.split()[1], []).append(body)\n"
        "    return regions\n"
        "\n"
        "def module_definitions(cell_sources):\n"
        '    """name -> executable content of the module-level statement that defines it.\n'
        "\n"
        "    A step reads names defined elsewhere in the notebook, and the embedded container scripts are the ones\n"
        "    that matter most: SWEEP_SCRIPT is a string constant in a cell no guarded region contains, and a defect\n"
        "    fixed in it has to invalidate the benchmark that runs it.\n"
        '    """\n'
        "    definitions = {}\n"
        "    for source in cell_sources:\n"
        "        if source.startswith(\"%%\"):\n"
        "            continue\n"
        "        try:\n"
        "            tree = ast.parse(source)\n"
        "        except SyntaxError:\n"
        "            continue\n"
        "        for node in tree.body:\n"
        "            named = []\n"
        "            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):\n"
        "                named = [node.name]\n"
        "            elif isinstance(node, ast.Assign):\n"
        "                named = [t.id for t in node.targets if isinstance(t, ast.Name)]\n"
        "            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):\n"
        "                named = [node.target.id]\n"
        "            if not named:\n"
        "                continue\n"
        "            content = executable_content(ast.unparse(node))\n"
        "            for name in named:\n"
        "                # Later definitions of one name are both part of its identity: a name assigned twice is\n"
        "                # whatever the second assignment made it, and the first one is how it got there.\n"
        "                definitions[name] = definitions.get(name, \"\") + content\n"
        "    return definitions\n"
        "\n"
        "def names_read(source):\n"
        '    """Every name a fragment loads, including ones it also assigns."""\n'
        "    try:\n"
        "        tree = ast.parse(source)\n"
        "    except SyntaxError:\n"
        "        return set()\n"
        "    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}\n"
        "\n"
        "def container_scripts(cell_sources):\n"
        '    """The scripts this notebook writes for the container, by the two routes a step reaches them through.\n'
        "\n"
        "    A container script is a file, and a step names the file rather than the string it came from. The launch\n"
        "    path is reached by an import inside another script's text (every contained step runs kit_app that way),\n"
        "    and a step's own script is reached through the path variable it was written to. Neither is a name in the\n"
        "    step's own code, so neither is visible to an analysis of the notebook's names alone. w102 changed the\n"
        "    launch script and w92 changed the benchmark's, which is both routes in two revisions.\n"
        "\n"
        "    Returns (module name -> constant, path variable -> constant).\n"
        '    """\n'
        "    modules, paths = {}, {}\n"
        "    for source in cell_sources:\n"
        "        for module, constant in re.findall(r'write_container_script\\(\\s*DIR_SRC / \"([\\w.]+)\\.py\",\\s*(\\w+)', source):\n"
        "            modules[module] = constant\n"
        "        for variable, constant in re.findall(r'(?:write_container_script|atomic_write_text)\\(\\s*([A-Za-z_]\\w*)\\s*,\\s*([A-Z][A-Z0-9_]{3,})\\b', source):\n"
        "            paths[variable] = constant\n"
        "    return modules, paths\n"
        "\n"
        "def code_closure(source, definitions, modules=None, paths=None):\n"
        '    """Every module-level name a fragment depends on, transitively, sorted.\n'
        "\n"
        "    A name the fragment also assigns locally is kept if the notebook defines one of that name too. That\n"
        "    over-counts, and it over-counts in the direction that re-runs a step rather than trusting a stale one.\n"
        '    """\n'
        "    modules, paths = modules or {}, paths or {}\n"
        "    reached, frontier = set(), [source]\n"
        "    while frontier:\n"
        "        text = frontier.pop()\n"
        "        reads = set(names_read(text))\n"
        "        for module, constant in modules.items():\n"
        "            # Unanchored and with no boundary before the keyword, because the import being looked for lives\n"
        "            # inside a string literal. These fragments are unparsed from the syntax tree, which renders a\n"
        "            # script constant as one quoted line with its newlines escaped, so the character before an\n"
        "            # import is the n of a backslash-n and there is no word boundary in front of it.\n"
        "            if re.search(rf'(?:import|from)\\s+{module}\\b', text):\n"
        "                reads.add(constant)\n"
        "        reads |= {paths[name] for name in list(reads) if name in paths}\n"
        "        for name in reads:\n"
        "            if name in definitions and name not in reached:\n"
        "                reached.add(name)\n"
        "                frontier.append(definitions[name])\n"
        "    return sorted(reached)\n"
        "\n"
        "def step_code_keys(cell_sources, provides, order, input_manifest_sha):\n"
        '    """step -> the key its checkpoint answers to, over its code, its dependencies and its inputs.\n'
        "\n"
        "    A Merkle key: a step whose own code is unchanged still re-executes when a step it consumes changed,\n"
        "    because its committed variables were computed from that step's old values.\n"
        '    """\n'
        "    regions = step_regions(cell_sources)\n"
        "    definitions = module_definitions(cell_sources)\n"
        "    modules, script_paths = container_scripts(cell_sources)\n"
        "    provider_of = {name: step for step, names in provides.items() for name in names}\n"
        "    keys, detail = {}, {}\n"
        "    for step in order:\n"
        "        if step not in regions:\n"
        "            continue\n"
        "        own = \"\\n\".join(executable_content(body) for body in regions[step])\n"
        "        depends = code_closure(own, definitions, modules, script_paths)\n"
        "        upstream = sorted({provider_of[name] for name in names_read(own)\n"
        "                           if name in provider_of and provider_of[name] != step and provider_of[name] in keys})\n"
        "        material = \"\\n\".join([own]\n"
        "                              + [f\"{name}={definitions[name]}\" for name in depends]\n"
        "                              + [f\"{name}#{keys[name]}\" for name in upstream]\n"
        "                              + [f\"inputs#{input_manifest_sha}\"])\n"
        "        keys[step] = hashlib.sha256(material.encode()).hexdigest()\n"
        "        detail[step] = {\"depends_on_names\": depends, \"depends_on_steps\": upstream,\n"
        "                        \"own_bytes\": len(own), \"fragments\": len(regions[step])}\n"
        "    return keys, detail\n"
        "\n"
        "STEP_CODE_CELLS = [c[\"source\"] if isinstance(c[\"source\"], str) else \"\".join(c[\"source\"])\n"
        "                   for c in json.loads(STEP_CODE_SOURCE.read_text())[\"cells\"] if c[\"cell_type\"] == \"code\"]\n"
        "STEP_CODE_KEYS, STEP_CODE_DETAIL = step_code_keys(STEP_CODE_CELLS, STEP_CKPT_PROVIDES, PIPELINE_STEPS, INPUT_MANIFEST_SHA)\n"
        "STEP_CODE_BODIES = step_regions(STEP_CODE_CELLS)\n"
        "atomic_write_text(DIR_CKPT / \"step_code_keys.json\",\n"
        "                  json.dumps({step: {\"key\": key, **STEP_CODE_DETAIL[step]} for step, key in STEP_CODE_KEYS.items()}, indent=2),\n"
        "                  register=False)\n"
        "\n"
        "_STEP_CKPT_ACTIVE = {}\n_STEP_CKPT_T0 = {}\n",
        cell=CKPT_CELL,
    )


def _validation_asks_the_code_question_too(nb: Notebook) -> None:
    nb.sub(
        '    if state.get("status") != "done" or state.get("param_hash") != STEP_CKPT_HASH:\n'
        "        return None\n",
        '    if state.get("status") != "done" or state.get("param_hash") != STEP_CKPT_HASH:\n'
        "        return None\n"
        "    # The code that produced it. A step whose script was fixed since it committed holds a result this\n"
        "    # notebook would no longer produce, and the configuration hash cannot see that: a defect fixed in a\n"
        "    # container script moves no knob.\n"
        "    if state.get(\"code_hash\") != STEP_CODE_KEYS.get(name):\n"
        "        _why = \"carries no code key, so it predates this check\" if not state.get(\"code_hash\") else (\n"
        "            \"answers to code that has changed since it committed: itself, one of the \"\n"
        "            f\"{len(STEP_CODE_DETAIL.get(name, {}).get('depends_on_names', []))} name(s) it reads, one of the \"\n"
        "            f\"step(s) it consumes ({', '.join(STEP_CODE_DETAIL.get(name, {}).get('depends_on_steps', [])) or 'none'}), \"\n"
        "            \"or the input manifest\")\n"
        "        logger.info(f\"checkpoint for step {name} {_why}; re-executing\")\n"
        "        return None\n",
        cell=CKPT_CELL,
    )


def _the_commit_records_the_code_it_ran(nb: Notebook) -> None:
    nb.sub(
        '    state = {"status": "done", "step": name, "run_id": RUN_ID, "param_hash": STEP_CKPT_HASH,\n',
        '    state = {"status": "done", "step": name, "run_id": RUN_ID, "param_hash": STEP_CKPT_HASH,\n'
        '             "code_hash": STEP_CODE_KEYS.get(name), "code_depends_on": STEP_CODE_DETAIL.get(name, {}),\n',
        cell=CKPT_CELL,
    )


def _the_kernel_cannot_commit_for_code_it_is_not_running(nb: Notebook) -> None:
    """The failure this notebook has been debugged against twice: an interactive kernel holding an older copy."""
    nb.sub(
        "    parts = line.split()\n"
        "    name, role = parts[0], (parts[1] if len(parts) > 1 else \"only\")\n",
        "    parts = line.split()\n"
        "    name, role = parts[0], (parts[1] if len(parts) > 1 else \"only\")\n"
        "    # The key this step commits under is computed from the file, and an interactive kernel executes the copy\n"
        "    # the browser holds. When those differ the key would describe a program that did not run, so the run\n"
        "    # stops here with the remedy rather than committing a checkpoint no later attempt can trust.\n"
        "    _on_disk = [executable_content(body) for body in STEP_CODE_BODIES.get(name, [])]\n"
        "    _running = executable_content(cell)\n"
        "    assert _running in _on_disk, (\n"
        "        f\"step {name} is executing a body that does not appear in {STEP_CODE_SOURCE.name}, which holds \"\n"
        "        f\"{len(_on_disk)} fragment(s) for it. A kernel executes the copy the editor holds, so this run would \"\n"
        "        \"commit a checkpoint keyed to code it did not execute. Reload the notebook in the editor and restart \"\n"
        "        \"the kernel, or if the file is the stale one, save it first\")\n",
        cell=MAGIC_CELL,
    )


def _the_layer_reports_what_it_is_keyed_to(nb: Notebook) -> None:
    nb.sub(
        'print(f"step checkpoint layer ready at {DIR_CKPT}: {len(STEP_CKPT_PROVIDES)} guarded steps, param hash {STEP_CKPT_HASH[:16]}',
        'print(f"step checkpoint layer ready at {DIR_CKPT}: {len(STEP_CKPT_PROVIDES)} guarded steps keyed to {len(STEP_CODE_KEYS)} code key(s) over {sum(len(d[\'depends_on_names\']) for d in STEP_CODE_DETAIL.values())} name dependency(ies), param hash {STEP_CKPT_HASH[:16]}',
        cell=CKPT_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_parser_is_imported(nb)
    _a_step_knows_which_code_it_answers_to(nb)
    _validation_asks_the_code_question_too(nb)
    _the_commit_records_the_code_it_ran(nb)
    _the_kernel_cannot_commit_for_code_it_is_not_running(nb)
    _the_layer_reports_what_it_is_keyed_to(nb)
