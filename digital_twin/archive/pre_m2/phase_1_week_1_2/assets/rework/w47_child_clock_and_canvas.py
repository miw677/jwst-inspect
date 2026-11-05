"""w47: a replayed child reports the donor's clock, and a figure cannot grow a canvas instead of failing.

The dry gate stopped in the render baseline's waterfall with

    ValueError: Image size of 45303997x864 pixels is too large

which is not a figure problem in the way it reads. Two separate things produced it.

The waterfall mixes two clocks on purpose: the milestones come from the child's own record and the step's start
comes from the host that launched it, which is one clock in a real run and two in a replay. A replayed child
returns in milliseconds, so the host stamped `slurm_step_start` at the moment of the replay while the milestones
it was drawing against were from the donor two hours earlier. Every segment of the waterfall came out negative,
the axis upper bound came out at zero, and the total label was placed thousands of seconds off the left of an
axis a thousandth of a second wide.

Then matplotlib did the thing worth fixing. The inline backend saves with a tight bounding box, so it grew the
canvas to include that label, and kept growing it to forty-five million pixels before Agg refused. A figure
routine that answers bad data by allocating an enormous image is a defect independent of what put the datum
there: a milestone clock can run backwards for real, across two nodes of one allocation, and the run should say
so in a sentence rather than in a ValueError from inside the renderer.

So both are fixed. The replay returns the donor's start and duration, which is what a replay of a launch is,
and the waterfall says out loud when its own segments do not run forwards. The canvas bar sits in `save_fig`
and covers every figure in the notebook rather than this one.
"""

# ---------------------------------------------------------------- a replayed child is replayed in time too
REPLAY_OLD = '''    record = queue.pop(0)
    dry_journal.replayed += 1'''
REPLAY_NEW = '''    record = queue.pop(0)
    dry_journal.replayed += 1
    dry_replay.last = record'''

CLOCK_OLD = '''def run_streamed(cmd, timeout_s, env=None, cwd=None, on_line=None, label="subprocess", grace_s=None, proc_holder=None):'''
CLOCK_NEW = '''def child_clock(t_submit):
    """When a child started and how long it ran: the host's own measurement, or the donor's under replay.

    A caller times a child by bracketing it, which is right for a child that ran and wrong for one that was
    replayed from a journal in a millisecond. The distinction matters beyond the number being small: the
    milestones inside a replayed record are the donor's absolute timestamps, so a start stamped now puts the
    step's beginning hours after its own first milestone and every interval derived from the pair comes out
    negative. Under replay both ends of the bracket come from the record, which keeps one timeline.
    """
    if not DRY_RUN:
        return t_submit, time.time() - t_submit
    record = getattr(dry_replay, "last", None)
    assert record is not None, "child_clock was asked for a replayed child's timing before any child had been replayed"
    started = dt.datetime.fromisoformat(record["started_utc"]).timestamp()
    return started, float(record.get("wall_s") or 0.0)


def run_streamed(cmd, timeout_s, env=None, cwd=None, on_line=None, label="subprocess", grace_s=None, proc_holder=None):'''

PROBE_CLOCK_OLD = '''    record = json.loads(record_path.read_text())
    record.update({"submitted_at": t_submit, "wall_s": time.time() - t_submit, "proc_gpu": proc_gpu, "cache_dir": str(cache_dir),'''
PROBE_CLOCK_NEW = '''    record = json.loads(record_path.read_text())
    t_submit, probe_wall_s = child_clock(t_submit)
    record.update({"submitted_at": t_submit, "wall_s": probe_wall_s, "proc_gpu": proc_gpu, "cache_dir": str(cache_dir),'''

TOOL_CLOCK_OLD = '''    code, stdout_lines, timed_out = run_streamed(["jwst-gui", "render", str(stage_path), str(out_png)], timeout_s, env=env, label=f"tool_render_{Path(out_png).stem}")
    return (124 if timed_out else code), time.time() - t0, "\\n".join(stdout_lines)'''
TOOL_CLOCK_NEW = '''    code, stdout_lines, timed_out = run_streamed(["jwst-gui", "render", str(stage_path), str(out_png)], timeout_s, env=env, label=f"tool_render_{Path(out_png).stem}")
    return (124 if timed_out else code), child_clock(t0)[1], "\\n".join(stdout_lines)'''

# ---------------------------------------------------------------- a waterfall that does not run forwards says so
WATERFALL_OLD = '''ax_w.set_xlim(0, max(r["wall_s"] for r in baseline_rows) * 1.55)'''
WATERFALL_NEW = '''_backwards = [w for w in waterfall_rows if w["delta_s"] < 0]
assert not _backwards, (
    "the launch waterfall has " + str(len(_backwards)) + " segment(s) of negative duration, so the milestone "
    "clock inside the child and the step-start clock on the host are not the same clock: "
    + ", ".join(f"{w['stage']} {w['kind']} {w['milestone']} {w['delta_s']:.1f}s" for w in _backwards[:4])
    + ". A waterfall is a partition of one interval and cannot be drawn from intervals that run backwards")
_wall_max = max(r["wall_s"] for r in baseline_rows)
assert _wall_max > 0, (
    f"every one of the {len(baseline_rows)} launch(es) reports a wall time of {_wall_max}s, which no launch of a "
    "container takes. The axis this scales would be a point and the totals would be written off the end of it")
ax_w.set_xlim(0, _wall_max * 1.55)'''

# ---------------------------------------------------------------- and no figure answers bad data with a bigger canvas
CANVAS_OLD = '''    out = DIR_FIGS / name
    width_in, height_in = (float(v) for v in fig.get_size_inches())'''
CANVAS_NEW = '''    out = DIR_FIGS / name
    width_in, height_in = (float(v) for v in fig.get_size_inches())
    # Saving with a tight bounding box grows the canvas to hold every artist, including one placed far outside
    # its own axes, and matplotlib will keep growing it until Agg refuses at 2**23 pixels a side. That refusal
    # arrives as a ValueError from inside the renderer with no mention of the datum that caused it. A figure
    # whose artists need many times its own canvas is a plotting error whatever produced it, so it is named
    # here, once, for every figure this notebook draws.
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    overrun = max(tight.width / max(width_in, 1e-6), tight.height / max(height_in, 1e-6))
    assert overrun <= FIG_TIGHT_BBOX_MAX, (
        f"figure {name} declares a {width_in:.1f} by {height_in:.1f} inch canvas and its artists span "
        f"{tight.width:.1f} by {tight.height:.1f} inches, {overrun:.0f} times its own size. Something is drawn "
        f"far outside its axes: a label positioned from a value the axis limits do not cover, most often a "
        f"negative or zero interval where a duration was expected")'''

KNOB_OLD = '''FIG_MAX_MPIX = knob('''
KNOB_NEW = '''FIG_TIGHT_BBOX_MAX = knob("FIG_TIGHT_BBOX_MAX", 4.0, float, units="multiples of the declared canvas",
                          source_note="how far past its own figure size the artists of a plot may reach before the plot is called an error rather than resized to fit them, which decides whether an out-of-range artist is reported or silently enlarges the saved canvas. A legend or a rotated tick label overhangs by a few percent; a label positioned from a nonsensical datum overhangs by thousands, and the waterfall drawn from a negative duration grew a canvas of 45303997 pixels before matplotlib refused")
FIG_MAX_MPIX = knob('''


def apply(nbk):
    nbk.sub(REPLAY_OLD, REPLAY_NEW)
    nbk.sub(CLOCK_OLD, CLOCK_NEW)
    nbk.sub(PROBE_CLOCK_OLD, PROBE_CLOCK_NEW)
    nbk.sub(TOOL_CLOCK_OLD, TOOL_CLOCK_NEW)
    nbk.sub(WATERFALL_OLD, WATERFALL_NEW)
    nbk.sub(KNOB_OLD, KNOB_NEW)
    nbk.sub(CANVAS_OLD, CANVAS_NEW)
