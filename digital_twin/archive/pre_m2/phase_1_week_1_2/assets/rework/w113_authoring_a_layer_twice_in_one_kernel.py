"""Authoring a layer twice in one kernel replaces it, because running the notebook twice in one kernel is normal.

The semantics layer stopped a continuation with `SdfLayer::_CreateNew ... A layer already exists with identifier
.../usd_files/semantics_model_a.usda`. The file on disk is not what that means. `Usd.Stage.CreateNew` overwrites an
existing file quite happily; what it refuses is an identifier the process's own layer registry already holds, and
the registry holds it because the first execution's stage is still alive in the kernel. The message names a file
and describes a memory condition, which is why it reads as though a stale artefact were in the way.

Running the notebook twice in one kernel is now the ordinary way to work on it. A rerun continues the scientific
run its configuration names, and the thirteen steps that cannot carry a checkpoint re-execute every time, so any
of them that authors a layer meets a layer it authored on the previous pass. Nine call sites did this with a bare
`Usd.Stage.CreateNew`, and each one raises on the second pass; the semantics layer is simply the first of them a
run reaches. Four other sites already branch on whether the file exists and open it instead, which is why they
have never been seen to fail.

So layer authoring goes through one helper that returns a stage on a new and empty layer at that path, whether or
not this process already holds one there. When it does, the held layer is cleared and reopened rather than
recreated, which keeps the identifier and gives the caller the same empty layer `CreateNew` would have. The four
sites that deliberately reopen an existing file are left alone: opening a layer this run wrote earlier is what
they are for, and they do not raise.
"""
from __future__ import annotations

from nbedit import Notebook

HELPERS_CELL = "def write_container_script(path, text, producer, note):"

# The nine bare calls, by the cell that holds them and the assignment that makes them findable. The four sites
# that branch on `path.exists()` are deliberately not here: reopening a layer this run already wrote is what they
# are for, and none of them raises on a second pass.
BARE_CALLS = [
    ("mdl_pair", "_pair_stage = Usd.Stage.CreateNew(str(mdl_pair_path))", "mdl_pair_path"),
    ("semantics", "sem_layer_stage = Usd.Stage.CreateNew(str(SEMANTICS_LAYER))", "SEMANTICS_LAYER"),
    ("overlay", "overlay_stage = Usd.Stage.CreateNew(str(overlay_path))", "overlay_path"),
    ("material check", "mat_stage = Usd.Stage.CreateNew(str(material_check_path))", "material_check_path"),
    ("semantic colours", "sem_stage = Usd.Stage.CreateNew(str(semantic_colors_path))", "semantic_colors_path"),
    ("factorial override", "stage = Usd.Stage.CreateNew(str(override_path))", "override_path"),
    ("factorial wrapper", "wrapper = Usd.Stage.CreateNew(str(wrapper_path))", "wrapper_path"),
    # These two share a cell and one is a suffix of the other, so both carry the line above them as context.
    ("check stage", '"""\n    stage = Usd.Stage.CreateNew(str(path))', "path"),
    ("check layer", "cache = UsdGeom.XformCache()\n    layer_stage = Usd.Stage.CreateNew(str(path))", "path"),
]


def _one_way_to_author_a_layer(nb: Notebook) -> None:
    nb.sub(
        "def write_container_script(path, text, producer, note):\n",
        "def author_new_layer(path):\n"
        '    """A stage on a new, empty layer at this path, even when this process already holds one there.\n'
        "\n"
        "    Usd.Stage.CreateNew refuses an identifier the layer registry already holds. A file on disk does not\n"
        "    cause that -- it overwrites one without complaint -- but a second execution in one kernel does, because\n"
        "    the first execution's stage still holds the layer open. Its message names the file and describes the\n"
        "    memory condition, which reads as though a stale artefact were in the way.\n"
        "\n"
        "    Running this notebook twice in one kernel is ordinary: a rerun continues the run its configuration\n"
        "    names, and the steps that cannot carry a checkpoint re-execute every time. So a held layer is cleared\n"
        "    and reopened, which keeps the identifier and hands back the same empty layer CreateNew would have.\n"
        '    """\n'
        "    held = Sdf.Layer.Find(str(path))\n"
        "    if held is None:\n"
        "        return Usd.Stage.CreateNew(str(path))\n"
        "    held.Clear()\n"
        "    return Usd.Stage.Open(held)\n"
        "\n"
        "def write_container_script(path, text, producer, note):\n",
        cell=HELPERS_CELL,
    )


def _every_bare_creation_goes_through_it(nb: Notebook) -> None:
    for _label, call, argument in BARE_CALLS:
        prefix, _, assignment = call.rpartition("\n")
        target, _, _ = assignment.partition(" = ")
        replacement = f"{prefix}\n{target} = author_new_layer({argument})" if prefix else \
            f"{target} = author_new_layer({argument})"
        nb.sub(call, replacement, cell=call)


def apply(nb: Notebook) -> None:
    _one_way_to_author_a_layer(nb)
    _every_bare_creation_goes_through_it(nb)
