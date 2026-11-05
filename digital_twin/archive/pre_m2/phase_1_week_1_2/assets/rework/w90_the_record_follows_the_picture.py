"""The tool launch's record is read where the deployed command writes it: beside the picture.

The test gate reached section 9.1 and stopped there: `the tool launch wrote a picture but no probe record at
outputs/reports/latency_scene_check_model_a_tool_launch.json`. The launch had in fact worked. It printed
`governed render: run ...`, it produced the frame, and it wrote a complete probe record of the same schema as
the two governed launches, correct device and all -- at
`outputs/renders/baseline_scene_check_model_a_tool_launch.png.record.json`.

The deployed helper derives the record path from the output path it was handed, `<out>.record.json`, and that
is right: a member renders to wherever they like and the record has to follow the picture rather than land in
a run tree they may not be able to write to. The notebook was reading the path `probe_spec` hands its own
launches, which is the reports-directory convention. The inconsistency was internal to the notebook, not
between the two halves of the render path -- the very next assertion already reads `<png>.linear.npy` and
`<png>.silhouette.npy` by the beside-the-picture rule, so the record was the one artifact of that launch being
looked for somewhere else.

The tool's record path is now derived the same way the helper derives it, from the output path, and the
assertion says so, so a future divergence between the two derivations reads as what it is instead of as a
missing file.
"""
from __future__ import annotations

from nbedit import Notebook

# A prefix that survives both edits below, since the first one rewrites the name at the end of that same line.
TOOL_CELL = "tool_spec, tool_spec_path, tool_png, tool_repeat_png,"


def _the_tool_record_path_is_derived_from_the_output(nb: Notebook) -> None:
    nb.sub(
        '    tool_spec, tool_spec_path, tool_png, tool_repeat_png, tool_record_path = probe_spec(tool_stage, "tool_launch", timed_frames=RENDER_TOOL_FRAMES)\n',
        '    tool_spec, tool_spec_path, tool_png, tool_repeat_png, _tool_probe_record_path = probe_spec(tool_stage, "tool_launch", timed_frames=RENDER_TOOL_FRAMES)\n'
        "    # Where the deployed command puts the record: beside the picture, because it derives the path from the output\n"
        "    # it was handed and a member renders to wherever they like. probe_spec's own record path is the reports-directory\n"
        "    # convention this notebook uses for the launches it makes itself, and it is not what the tool will write. The\n"
        "    # buffers below follow the same beside-the-picture rule, so this reads the whole launch by one convention.\n"
        '    tool_record_path = Path(str(tool_png) + ".record.json")\n',
        cell=TOOL_CELL,
    )


def _the_failure_names_both_derivations(nb: Notebook) -> None:
    nb.sub(
        "    assert tool_record_path.exists(), (\n"
        '        f"the tool launch wrote a picture but no probe record at {tool_record_path}; the governed probe writes one "\n'
        '        f"before it exits, so this frame did not come from it")',
        "    assert tool_record_path.exists(), (\n"
        '        f"the tool launch wrote a picture but no probe record at {tool_record_path}; the governed probe writes one "\n'
        '        f"before it exits, so this frame did not come from it. The path is derived from the output the command was "\n'
        '        f"handed, which is how the deployed helper derives it too; if the record is beside the picture under another "\n'
        '        f"name, the two derivations have come apart and the frame is fine")',
        cell=TOOL_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_tool_record_path_is_derived_from_the_output(nb)
    _the_failure_names_both_derivations(nb)
