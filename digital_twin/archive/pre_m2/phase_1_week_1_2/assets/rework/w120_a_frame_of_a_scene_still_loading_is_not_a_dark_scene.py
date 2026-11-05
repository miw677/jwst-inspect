"""Priming counts the frames it rendered with the scene resident, because a frame of a scene still arriving is dark for a reason.

The baseline probe failed on `render_baseline` with "render product generation 1 carried no light after 8 real-time
frame(s)", on the same stage, in the same run tree, from the same code that had rendered it minutes earlier. The
journal shows both: attempt 1 of `latency_scene_check_model_a_cold_launch` exited zero, attempt 2 exited one.

What differed between them is the shader cache. Attempt 1 filled it and attempt 2 found it warm, and a warm launch
reaches its first frame far sooner -- 5 seconds of stage load against 274 in one measured pair. Priming steps eight
real-time frames and asserts that one of them carried light. When the launch is slow those eight frames land after
the assets are resident and the scene is there to draw. When it is fast they can all land while the stage is still
streaming, and eight frames of a scene that has not arrived are eight black frames.

The assertion says as much in its own last sentence: "the real-time renderer draws this scene from the first frame
when the scene is there to draw". It just never asked whether the scene was there. The probe has the counters that
answer it -- `stage_load_state` reads Kit's own loading and streaming status, and `wait_for_residency` already uses
them further down -- so priming asks before it concludes.

Frames stepped while the stage still reports files outstanding do not count against the priming ceiling, because
they are not evidence about the product. They are bounded separately by `ready_max_steps`, which is this run's
ratified ceiling on stepping until the scene arrives, so a stage that never finishes loading still ends the launch
rather than spinning. Once the stage is resident the original ceiling applies unchanged, and a black frame then
means what it always meant.

No new knob: both bounds already exist and are ratified, which also leaves the frozen configuration untouched so a
run that hit this can be continued rather than restarted.
"""
from __future__ import annotations

from nbedit import Notebook

PROBE_CELL = "LATENCY_PROBE = "

OLD = (
    '    rep.settings.set_render_rtx_realtime()\n'
    '    started, rows = time.time(), []\n'
    '    for attempt in range(1, int(spec["prime_max_steps"]) + 1):\n'
    '        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, wait_for_render=True)\n'
    '        rep.orchestrator.wait_until_complete()\n'
    '        frame = np.asarray(annotator.get_data())\n'
    '        brightest = float(frame[..., :3].max()) if frame.size else 0.0\n'
    '        rows.append({"attempt": attempt, "brightest": brightest, "delivered": bool(frame.size)})\n'
    '        if brightest > 0.0:\n'
    '            break\n'
)

NEW = (
    '    rep.settings.set_render_rtx_realtime()\n'
    '    started, rows = time.time(), []\n'
    '    # Frames stepped while the stage is still arriving are not evidence about this product, so they do not\n'
    '    # count against the priming ceiling. A warm cache reaches the first frame in seconds where a cold one takes\n'
    '    # minutes, and eight frames of a scene that has not finished streaming are eight black frames whatever the\n'
    '    # product does. They are bounded by ready_max_steps instead, this run\'s ceiling on stepping until the scene\n'
    '    # is there, so a stage that never finishes still ends the launch.\n'
    '    settled_frames, waited_frames = 0, 0\n'
    '    ceiling, waiting_ceiling = int(spec["prime_max_steps"]), int(spec["ready_max_steps"])\n'
    '    while settled_frames < ceiling and waited_frames <= waiting_ceiling:\n'
    '        loading = stage_load_state()\n'
    '        # assets_idle is this probe\'s own predicate for nothing outstanding, and the one wait_for_residency\n'
    '        # further down already reads. The streaming field it sits beside is a list on some builds and a bool on\n'
    '        # others, which is not a thing to test by hand in two places.\n'
    '        resident = bool(loading["assets_idle"])\n'
    '        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, wait_for_render=True)\n'
    '        rep.orchestrator.wait_until_complete()\n'
    '        frame = np.asarray(annotator.get_data())\n'
    '        brightest = float(frame[..., :3].max()) if frame.size else 0.0\n'
    '        if resident:\n'
    '            settled_frames += 1\n'
    '        else:\n'
    '            waited_frames += 1\n'
    '        rows.append({"attempt": len(rows) + 1, "brightest": brightest, "delivered": bool(frame.size),\n'
    '                     "stage_resident": resident, "files_loaded": loading["files_loaded"],\n'
    '                     "files_total": loading["files_total"], "assets_idle": bool(loading["assets_idle"])})\n'
    '        if brightest > 0.0:\n'
    '            break\n'
)

OLD_ASSERT = (
    '    assert rows and rows[-1]["brightest"] > 0.0, \\\n'
    '        (f"render product generation {product_generation} carried no light after {len(rows)} real-time frame(s) "\n'
    "         f\"(brightest per frame: {[round(r['brightest'], 6) for r in rows]}). Priming is what lets this product \"\n"
    '         "path-trace at all, so there is nothing to hand the path tracer. This is a lighting or asset-loading "\n'
    '         "failure rather than the path-tracer defect priming exists for, because the real-time renderer draws "\n'
    '         "this scene from the first frame when the scene is there to draw")\n'
)

NEW_ASSERT = (
    '    assert rows and rows[-1]["brightest"] > 0.0, \\\n'
    '        (f"render product generation {product_generation} carried no light after {settled_frames} real-time "\n'
    '         f"frame(s) with the stage resident, and {waited_frames} more while it was still arriving "\n'
    "         f\"({rows[-1]['files_loaded']} of {rows[-1]['files_total']} files at the last one). Brightest per \"\n"
    "         f\"frame: {[round(r['brightest'], 6) for r in rows]}. Priming is what lets this product path-trace at \"\n"
    '         "all, so there is nothing to hand the path tracer. The scene had arrived and the real-time renderer "\n'
    '         "draws this scene from the first frame when it has, so this is a lighting failure rather than the "\n'
    '         "path-tracer defect priming exists for")\n'
)


def _priming_counts_the_frames_that_are_evidence(nb: Notebook) -> None:
    nb.sub(OLD, NEW, cell=PROBE_CELL)
    nb.sub(OLD_ASSERT, NEW_ASSERT, cell=PROBE_CELL)


def _the_record_says_how_long_the_scene_took_to_arrive(nb: Notebook) -> None:
    nb.sub(
        '    priming_log.append({"product_generation": product_generation, "real_time_frames": len(rows),\n'
        '                        "brightest": rows[-1]["brightest"], "wall_s": wall_s, "frames": rows})\n',
        '    priming_log.append({"product_generation": product_generation, "real_time_frames": len(rows),\n'
        '                        "frames_with_stage_resident": settled_frames, "frames_while_stage_arriving": waited_frames,\n'
        '                        "brightest": rows[-1]["brightest"], "wall_s": wall_s, "frames": rows})\n',
        cell=PROBE_CELL,
    )
    nb.sub(
        '    print(f"probe primed render product generation {product_generation} with {len(rows)} real-time frame(s) in "\n'
        '          f"{wall_s:.3f}s, brightest {rows[-1][\'brightest\']:.4g}; handing it to the path tracer", flush=True)\n',
        '    print(f"probe primed render product generation {product_generation} with {len(rows)} real-time frame(s) in "\n'
        '          f"{wall_s:.3f}s ({waited_frames} of them while the stage was still arriving), brightest "\n'
        '          f"{rows[-1][\'brightest\']:.4g}; handing it to the path tracer", flush=True)\n',
        cell=PROBE_CELL,
    )


def apply(nb: Notebook) -> None:
    _priming_counts_the_frames_that_are_evidence(nb)
    _the_record_says_how_long_the_scene_took_to_arrive(nb)
