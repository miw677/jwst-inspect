#!/usr/bin/env python3
"""W33: the readiness gate truncated the brightness it tested, and said the wrong thing when it failed.

The latency probe holds the view still until consecutive frames come back identical, lit and with asset
streaming idle. Its litness test was `int(frame[..., :3].max()) > 0`, an integer truncation of the largest
channel. The sibling gate in the capture script tests the same thing as `float(frame.max()) > 0.0`, and the
difference is not cosmetic: a frame whose brightest pixel is any value below one truncates to zero and is scored
unlit forever. The first run to reach this step held a fixed view for sixty frames, returned the same digest
every time with streaming idle, and never counted a single one, which is the signature of a gate that cannot
score a frame rather than of a renderer that cannot finish one.

Whether that scene's frames are dim or genuinely black is not something the record could answer, because the
gate recorded the verdict and not the measurement. It records both maxima now, so the next failure of this kind
is read off the row rather than reasoned about.

The message it fails with was also wrong in the same way. It says something is still loading into every frame,
which is one of three ways to miss the bar; the other two are a frame that never lights and a frame that keeps
changing while streaming has finished. Each now names itself and quotes the number behind it.

The probe also exited zero after that failure. Kit catches an exception out of a script's module level, logs it
and shuts down cleanly, so the launcher saw success from a process that wrote nothing and only the notebook's
missing-record check caught it. A completion flag and an exit hook make the process's own status tell the truth.
"""
LIT_OLD = '''        lit = bool(frame.size) and int(frame[..., :3].max()) > 0
        identical = identical + 1 if (digest == last_digest and lit and loads["assets_idle"]) else 0
        last_digest = digest
        settle_rows.append({"attempt": attempt, "step_s": round(step_s, 4), "digest": digest, "lit": lit,
                            "assets_idle": loads["assets_idle"], "files_total": loads["files_total"],
                            "consecutive_identical": identical})
        print(f"probe residency attempt {attempt}: {step_s:.3f}s, digest {digest}, assets idle {loads['assets_idle']}, {identical} consecutive identical frame(s)", flush=True)'''

LIT_NEW = '''        # The largest channel as a float. Truncating it to an integer first scores every frame whose brightest
        # pixel is under one as unlit, which is most of a space scene and was every frame of the first launch
        # to reach this gate.
        brightest = float(np.asarray(frame[..., :3]).max()) if frame.size else 0.0
        lit = brightest > 0.0
        identical = identical + 1 if (digest == last_digest and lit and loads["assets_idle"]) else 0
        last_digest = digest
        settle_rows.append({"attempt": attempt, "step_s": round(step_s, 4), "digest": digest, "lit": lit,
                            "brightest": brightest, "assets_idle": loads["assets_idle"], "files_total": loads["files_total"],
                            "consecutive_identical": identical})
        print(f"probe residency attempt {attempt}: {step_s:.3f}s, digest {digest}, brightest {brightest:.4g}, assets idle {loads['assets_idle']}, {identical} consecutive identical frame(s)", flush=True)'''

ASSERT_OLD = '''    assert identical >= int(spec["ready_stable_frames"]) - 1, f"the frame never stopped changing at a held view: {int(spec['ready_stable_frames'])} consecutive identical frames were required and the longest run in {len(settle_rows)} attempt(s) was {max(r['consecutive_identical'] for r in settle_rows) + 1}, with the last asset-streaming state {stage_load_state()}. Something is still loading into every frame, so none of them is a render measurement"'''

ASSERT_NEW = '''    # Three different failures reach this line and they call for three different investigations, so the message
    # names which one happened and quotes what it measured rather than asserting the most likely of them.
    _lit_rows = [r for r in settle_rows if r["lit"]]
    _stable = sum(1 for i, r in enumerate(settle_rows[1:], start=1) if r["digest"] == settle_rows[i - 1]["digest"])
    if not _lit_rows:
        _why = (f"no frame carried any light: the brightest channel over {len(settle_rows)} frame(s) was "
                f"{max(r['brightest'] for r in settle_rows):.4g}, and {_stable} of them were identical to the frame "
                "before, so the renderer is delivering a settled dark frame rather than an unfinished one")
    elif _stable >= int(spec["ready_stable_frames"]) - 1:
        _why = (f"the frames are lit and {_stable} consecutive pair(s) matched, but not while asset streaming was "
                f"idle: the last streaming state was {stage_load_state()}, so the pixels settled before the assets did")
    else:
        _why = (f"the pixels never stopped changing at a held view: {_stable} consecutive pair(s) matched out of "
                f"{len(settle_rows)}, with the last asset-streaming state {stage_load_state()}, so something is "
                "still loading into every frame")
    assert identical >= int(spec["ready_stable_frames"]) - 1, \\
        (f"the renderer never reached residency: {int(spec['ready_stable_frames'])} consecutive identical lit frames "
         f"were required with streaming idle, and the longest such run was {max(r['consecutive_identical'] for r in settle_rows) + 1}. "
         f"{_why}. None of these frames is a render measurement")'''

IMPORTS_OLD = '''import hashlib
import itertools
import json
import os
import subprocess
import time'''

IMPORTS_NEW = '''import atexit
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time'''

COMPLETE_OLD = '''os.replace(tmp, spec["record_path"])
print(f"probe done {spec['stage']} {spec['kind']}'''

COMPLETE_NEW = '''os.replace(tmp, spec["record_path"])
PROBE_COMPLETED = True
print(f"probe done {spec['stage']} {spec['kind']}'''

EXIT_OLD = '''def render_frame(az_deg, phase="untimed"):'''

EXIT_NEW = '''# Kit catches an exception raised out of a script's module level, logs it, and shuts the application down with a
# zero status. A probe that dies that way looks to its launcher exactly like one that succeeded, and the only
# thing that caught the first such failure was the notebook noticing the record was missing several seconds
# later. This flag is set once the record is on disk; anything else leaves through a non-zero status.
PROBE_COMPLETED = False


def _exit_with_truth():
    if not PROBE_COMPLETED:
        print("probe exiting non-zero: it did not reach the write of its record", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)


atexit.register(_exit_with_truth)


def render_frame(az_deg, phase="untimed"):'''


def apply(nbk):
    nbk.sub(LIT_OLD, LIT_NEW)
    nbk.sub(ASSERT_OLD, ASSERT_NEW)
    nbk.sub(IMPORTS_OLD, IMPORTS_NEW)
    nbk.sub(COMPLETE_OLD, COMPLETE_NEW)
    nbk.sub(EXIT_OLD, EXIT_NEW)
