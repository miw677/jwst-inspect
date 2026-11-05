"""A launch declares whether it starts the Kit application, so a video encoder is not judged as an ungoverned one.

The clean-start gate stopped the run with five Kit launches "started without going through the experience
contract": `convert_script_drill`, `dcgmi_diag_gpu1`, `ffmpeg_turntable_clean`, `ffmpeg_turntable_annotated` and
`ffmpeg_validation_flipbook`. All five exited zero with no error records and no tracebacks, and none of them is a
Kit launch. Three are ffmpeg encoding PNGs that Kit had already rendered, one is NVIDIA's own diagnostic, and one
is a plain interpreter running the texture conversion drill.

The gate reads the launch journal, and the journal has one row per contained child with `governed` set to whether
that child emitted a startup report. That makes the two questions one question. "Did this child go through the
contract" is only worth asking of a child that starts the application, and for one that does not the answer is
meaningless: an encoder has no extension set, no render settings and no error policy to choose, and the gate's own
reasoning -- that an unreported launch is "an application whose extension set, render settings and error policy
nobody chose, and its frames are not comparable with the rest" -- is about frames that ffmpeg does not render.

Nothing was wrong before because nothing reached the gate. The five appear together for the first time in a run
that gets as far as the media step, which is where the encodes are.

So the launcher records what it started. Every call site knows: it builds the command. The default is that a child
is a Kit launch, because every contained step of this notebook is one and a step added later should have to say
otherwise rather than slip past the bar by silence. The four sites that start something else say so.

The gate then asks each question of the population it means, and asks the other direction too. A child declared not
to be an application, that nonetheless emits a startup report, is an application nobody declared, and that is the
same finding as an unreported one arriving from the other side.
"""
from __future__ import annotations

from nbedit import Notebook

# Named by a line this workstream does not rewrite: the first edit replaces the signature, and a marker an earlier
# edit removes cannot locate the cell for the edit after it.
LAUNCHER_CELL = '"tracebacks": 0, "sources": {}, "samples": [], "reports": [], "unparsed_reports": 0}'
# Likewise: both edits below rewrite the lines they act on, so the cell is named by the message they leave alone.
GATE_CELL = 'started without going through the experience contract: "'


def _the_launcher_takes_the_declaration(nb: Notebook) -> None:
    nb.sub(
        'def run_streamed(cmd, timeout_s, env=None, cwd=None, on_line=None, label="subprocess", grace_s=None, proc_holder=None):\n',
        'def run_streamed(cmd, timeout_s, env=None, cwd=None, on_line=None, label="subprocess", grace_s=None, proc_holder=None,\n'
        "                 kit_application=True):\n",
        cell=LAUNCHER_CELL,
    )
    nb.sub(
        '                "wall_s": round(time.time() - _t_child, 2), "governed": bool(kit["reports"])})\n',
        "                \"wall_s\": round(time.time() - _t_child, 2), \"governed\": bool(kit[\"reports\"]),\n"
        "                # Whether this child was meant to start the application at all. The clean-start bar is only\n"
        "                # meaningful for one that was: an encoder has no extension set or render settings to choose.\n"
        "                # True by default, so a contained step added later has to say it is not rather than pass the\n"
        "                # bar by never being asked.\n"
        "                \"kit_application\": bool(kit_application)})\n",
        cell=LAUNCHER_CELL,
    )


def _the_four_that_start_something_else_say_so(nb: Notebook) -> None:
    nb.sub(
        'str(script_path), str(MODEL_A_SRC_IMAGES), str(verify_dir)], TOOL_TIMEOUT_S, env=drill_env, label="convert_script_drill")\n',
        "str(script_path), str(MODEL_A_SRC_IMAGES), str(verify_dir)], TOOL_TIMEOUT_S, env=drill_env,\n"
        '                                                    label="convert_script_drill", kit_application=False)\n',
        cell='label="convert_script_drill"',
    )
    nb.sub(
        'run_streamed(cmd, DCGM_TIMEOUT_S, env=_dcgm_env, label=f"dcgmi_diag_gpu{dcgm_id}")\n',
        'run_streamed(cmd, DCGM_TIMEOUT_S, env=_dcgm_env, label=f"dcgmi_diag_gpu{dcgm_id}",\n'
        "                                                kit_application=False)\n",
        cell='label=f"dcgmi_diag_gpu{dcgm_id}"',
    )
    nb.sub(
        '"-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(tt_mp4)], TOOL_TIMEOUT_S, label=f"ffmpeg_{tt_name}")\n',
        '"-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(tt_mp4)], TOOL_TIMEOUT_S,\n'
        '                                                        label=f"ffmpeg_{tt_name}", kit_application=False)\n',
        cell='label=f"ffmpeg_{tt_name}"',
    )
    nb.sub(
        '     str(flipbook_mp4)], TOOL_TIMEOUT_S, label="ffmpeg_validation_flipbook")\n',
        '     str(flipbook_mp4)], TOOL_TIMEOUT_S, label="ffmpeg_validation_flipbook", kit_application=False)\n',
        cell='label="ffmpeg_validation_flipbook"',
    )


def _the_gate_asks_each_question_of_the_population_it_means(nb: Notebook) -> None:
    nb.sub(
        'kit_governed_rows = [r for r in kit_launch_rows if r["governed"]]\n',
        "# The bar is about applications. A child that starts none has no extension set, render settings or error\n"
        "# policy to have chosen, and the encodes, the diagnostic and the conversion drill are children of that kind.\n"
        "# Rows from before the journal recorded this are read as applications, which is the reading that judges them.\n"
        'kit_application_rows = [r for r in kit_launch_rows if r.get("kit_application", True)]\n'
        'kit_other_rows = [r for r in kit_launch_rows if not r.get("kit_application", True)]\n'
        "# The other direction, because a declaration is only worth having if a wrong one is caught: a child that said\n"
        "# it starts no application and then emitted a startup report is an application nobody declared.\n"
        'kit_undeclared_rows = [r for r in kit_other_rows if r["governed"]]\n'
        "assert not kit_undeclared_rows, (\n"
        "    f\"{len(kit_undeclared_rows)} launch(es) declared as starting no Kit application emitted a startup report \"\n"
        "    \"anyway: \" + \", \".join(r[\"label\"] for r in kit_undeclared_rows[:5])\n"
        "    + \". An application this run did not choose to start is the same finding as one that started outside the \"\n"
        "      \"contract, arriving from the other side\")\n"
        'kit_governed_rows = [r for r in kit_application_rows if r["governed"]]\n',
        cell=GATE_CELL,
    )
    nb.sub(
        'kit_ungoverned_rows = [r for r in kit_launch_rows if not r["governed"]]\n',
        'kit_ungoverned_rows = [r for r in kit_application_rows if not r["governed"]]\n',
        cell=GATE_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_launcher_takes_the_declaration(nb)
    _the_four_that_start_something_else_say_so(nb)
    _the_gate_asks_each_question_of_the_population_it_means(nb)
