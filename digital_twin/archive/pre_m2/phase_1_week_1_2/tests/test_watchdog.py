"""The run watchdog's stall tripwire, on the resumed run that it cancelled twenty seconds in.

The watchdog exists so a hung run cannot sit on a shared card until a distant timeout, which means its
tripwires have to be right about a run that is merely slow to start. A resumed run appends to the previous
attempt's run log, so that file is already as old as the gap between the two attempts before the new one
writes anything, and the stall tripwire read that age as silence: job 2613 was cancelled after twenty seconds
of running because the log it was about to write to had last been touched 727 seconds earlier, by the attempt
before it. The exception tripwire had already been fixed for this class and the stall tripwire had not. The
arithmetic below is executed out of the script itself rather than restated here.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

import pytest

WATCHDOG = Path(__file__).resolve().parent.parent / "assets" / "watch_run.sh"


def stall_arithmetic():
    """The lines of watch_run.sh that turn a log file's age into the number compared against the window."""
    text = WATCHDOG.read_text()
    begin = text.index("LAST_WRITE=$(stat")
    end = text.index("\n", text.index("AGE=$(( NOW - LAST_WRITE ))"))
    return text[begin:end]


def age(tmp_path, log_age_s, attempt_age_s):
    """The AGE the script computes for a log last written `log_age_s` ago under an attempt `attempt_age_s` old."""
    log = tmp_path / "run_x.log"
    log.write_text("a line from the attempt before this one\n")
    now = int(time.time())
    os.utime(log, (now - log_age_s, now - log_age_s))
    script = f'set -u\nRUN_LOG="{log}"\nNOW={now}\nSTART_TS={now - attempt_age_s}\n{stall_arithmetic()}\necho "$AGE"\n'
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True)
    return int(done.stdout.strip())


def test_a_resume_is_not_silent_because_the_previous_attempt_stopped_writing(tmp_path):
    """This is job 2613: twelve minutes between attempts, twenty seconds into the new one."""
    assert age(tmp_path, log_age_s=727, attempt_age_s=20) == 20, (
        "the stall is measured from the file alone, so every resume starts already past the window and is "
        "cancelled before it can write its first line")


def test_a_run_that_really_stopped_is_still_caught(tmp_path):
    """The clamp must not turn the tripwire off; a long-running attempt that went quiet still reports its silence."""
    assert age(tmp_path, log_age_s=900, attempt_age_s=1200) == 900


def test_the_clamp_is_the_attempt_start_and_not_a_grace_period(tmp_path):
    """Silence is counted from whichever happened later, the attempt starting or the log being written."""
    assert age(tmp_path, log_age_s=100, attempt_age_s=1000) == 100, "a written line resets the window whenever it arrived"
    assert age(tmp_path, log_age_s=1000, attempt_age_s=100) == 100, "an attempt with no output yet is silent only since it began"


@pytest.mark.parametrize("name,expected", [("STALL_S", 720), ("WALL_S", 3300)])
def test_the_windows_are_the_ones_the_submitters_announce(name, expected):
    """The submission line prints these numbers, so a default that drifts makes that line untrue."""
    match = re.search(rf'^{name}="\$\{{\d+:-(\d+)\}}"', WATCHDOG.read_text(), re.M)
    assert match and int(match.group(1)) == expected
