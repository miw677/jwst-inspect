"""w49: the liveness signal reaches the thing that judges liveness, and the tool render is deadlined from its own measurement.

Job 2628 was cancelled after 736 seconds of silence while it was alive and narrating. The heartbeat thread was
printing "still running" into the cell output every thirty seconds exactly as designed; the watchdog reads
`runs/<id>/outputs/logs/run_*.log`, which only receives what goes through the logger. Every other narration in
the notebook goes through `note`, so the log is normally busy and the gap never showed. The one place that
prints instead of logging is the one place that exists to be read while nothing else is happening.

So the beat goes through the logger, and the echo handler puts it back in the cell. That restores the
watchdog's meaning: silence in the run log is now a run that has stopped narrating, which is a run that has
stopped, rather than a run waiting on a slow child.

The second half is what the run was waiting on. `jwst-gui render` hung after 24 seconds, and its deadline was
`RENDER_MAX_WALL_S`, 1800 seconds, borrowed from the ceiling for a whole probe launch. Four recorded launches
of this tool took 44.0, 46.0, 46.5 and 46.4 seconds, so a hang was going to hold half of a test run's wall
clock before its own timeout could record it. It gets a deadline sized from those four numbers instead.

The two changes are one fix. With the beat in the log the watchdog stops racing the child deadlines, and the
child deadlines then have to be short enough to matter.
"""

# ---------------------------------------------------------------- the beat goes where the beat is read
BEAT_OLD = '''def _heartbeat(stop, label, t0):
    """Per-cell liveness thread: whenever the cell output has been quiet for HEARTBEAT_S, print elapsed time, telemetry phase, log traffic since the last beat, suppressed-noise count, and the newest log line."""'''
BEAT_NEW = '''def _heartbeat(stop, label, t0):
    """Per-cell liveness thread: whenever output has been quiet for HEARTBEAT_S, report elapsed time, telemetry phase, log traffic since the last beat, suppressed-noise count, and the newest log line.

    Through the logger rather than through print, because the run log is what the submission watchdog reads to
    decide whether this run is alive. A beat that only reaches the cell output is invisible to it: job 2628 was
    cancelled for 736s of silence while this thread was announcing itself every thirty seconds into a stream
    nothing was watching. The echo handler puts the record back in the cell, so the cell reads as before.
    """'''

BEAT_EMIT_OLD = '''        print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] .. still running: {label} | elapsed {_fmt_span(time.time() - t0)} | phase {TEL.phase} | {n_new} log record(s) since last beat{noise}{tail}", flush=True)
        _NARR["last_emit_t"] = time.time()'''
BEAT_EMIT_NEW = '''        logger.info(f".. still running: {label} | elapsed {_fmt_span(time.time() - t0)} | phase {TEL.phase} | {n_new} log record(s) since last beat{noise}{tail}")
        if not LIVE_ECHO:
            print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] .. still running: {label} | elapsed {_fmt_span(time.time() - t0)} | phase {TEL.phase} | {n_new} log record(s) since last beat{noise}{tail}", flush=True)
        # After the emit, not before: the beat travels through the echo handler, which counts every record it
        # sees, so a beat left uncounted here is a beat that reports itself as traffic on the next one.
        _NARR["records_since_beat"] = 0
        _NARR["last_emit_t"] = time.time()'''

# ---------------------------------------------------------------- and the tool render is deadlined from its own measurement
KNOB_OLD = '''RENDER_MAX_WALL_S = knob("RENDER_MAX_WALL_S", 1800.0, float, units="s")'''
KNOB_NEW = '''RENDER_MAX_WALL_S = knob("RENDER_MAX_WALL_S", 1800.0, float, units="s")
TOOL_RENDER_TIMEOUT_S = knob("TOOL_RENDER_TIMEOUT_S", 300.0, float, units="s",
                             source_note="deadline for the one `jwst-gui render` launch, which exists to prove the deployed member path still works rather than to measure anything. Four recorded launches took 44.0, 46.0, 46.5 and 46.4s, so 300s is six times the slowest and still short enough that a hang is reported by this deadline rather than by the submission watchdog cancelling the run. It previously borrowed RENDER_MAX_WALL_S, the ceiling for a full probe launch, and a hang at 24s therefore held a test run's whole wall clock")'''

CALL_OLD = '''run_render_job(CHECK_STAGES[stage_list[0]], tool_png, tool_env, RENDER_MAX_WALL_S)'''
CALL_NEW = '''run_render_job(CHECK_STAGES[stage_list[0]], tool_png, tool_env, TOOL_RENDER_TIMEOUT_S)'''


def apply(nbk):
    nbk.sub(BEAT_OLD, BEAT_NEW)
    nbk.sub(BEAT_EMIT_OLD, BEAT_EMIT_NEW)
    nbk.sub(KNOB_OLD, KNOB_NEW)
    nbk.sub(CALL_OLD, CALL_NEW)
