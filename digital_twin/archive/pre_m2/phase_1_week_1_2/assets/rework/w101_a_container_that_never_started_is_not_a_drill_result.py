"""A relaunch the container runtime refused is not evidence about checkpoints, and the drill retries it once.

Run 20260811T023420Z died at 1h22m, sixteen steps in, on the `code_hash_change` tamper case. The drill asks
whether a changed code hash invalidates every checkpoint; what it reported was 913 lines of
`set_attributes: failed to change mode` under `~/.local/share/enroot/pyxis_2880.16/`, `failed to create
container filesystem`, and `spank: required plugin spank_pyxis.so: task_init() failed`. The container never
started. Nothing was learned about checkpoints, and the run ended as though something had been.

This is the same species as the traceback the launch summary could not see: a child that produced nothing,
reported as the absence of what it was supposed to produce. The remedy there was to let the scanner recognise
the failure; here it is to recognise that the drill's subject and the runtime underneath it are different
questions with different answers, and to say which one failed.

Retried once, because the failure is transient by nature and the alternative is four hours of rendering
discarded over a filesystem that was busy. The same image launched cleanly a minute later by hand. A second
failure is not retried again: twice is a condition, not a coincidence, and it should stop the run and say so.
The extraction path is site configuration and not this run's to move -- `ENROOT_DATA_PATH` set at submission
does not reach the extraction, which happens in the step daemon -- so the note names it for whoever can.
"""
from __future__ import annotations

from nbedit import Notebook

DRILL_CELL = "drill tamper case"

OLD = (
    "    def drill_relaunch(case, job_spec, expected_resumed):\n"
    '        """Relaunch the drill job after one tamper and assert the resume count matches the documented expectation exactly."""\n'
    '        code_r, lines_r = run_capture_lane(0, [job_spec], resume=True, timings_name=f"capture_timings_resume_drill_{case}.json")\n'
    '        assert code_r == 0, f"drill tamper case {case} relaunch failed (exit {code_r}): " + " | ".join(lines_r[-4:])\n'
)

NEW = (
    "    drill_runtime_retries = []\n"
    "    # A launch the container runtime refused before the process began says nothing about checkpoints, and\n"
    "    # this drill is only about checkpoints. Run 20260811T023420Z ended at 1h22m reporting the code_hash_change\n"
    "    # case as failed when what had happened was that pyxis could not extract the image into the home\n"
    "    # directory it extracts into: 913 attribute failures, then task_init. The same image launched cleanly by\n"
    "    # hand a minute later. So the two are told apart by their own evidence, and the runtime one is retried.\n"
    "    RUNTIME_REFUSALS = (\"failed to create container filesystem\", \"spank_pyxis.so\",\n"
    "                        \"Failed to invoke spank plugin stack\", \"error: pyxis:\", \"slurmstepd\")\n"
    "\n"
    "    def container_never_started(lines):\n"
    '        """Whether the child failed underneath itself, in the runtime, rather than in what it was asked to do."""\n'
    "        return any(any(mark in line for mark in RUNTIME_REFUSALS) for line in lines)\n"
    "\n"
    "    def drill_relaunch(case, job_spec, expected_resumed):\n"
    '        """Relaunch the drill job after one tamper and assert the resume count matches the documented expectation exactly."""\n'
    '        code_r, lines_r = run_capture_lane(0, [job_spec], resume=True, timings_name=f"capture_timings_resume_drill_{case}.json")\n'
    "        if code_r != 0 and container_never_started(lines_r):\n"
    "            logger.warning(\n"
    '                f"drill tamper case {case}: the container runtime refused the launch before the process began, "\n'
    '                f"so nothing was measured about checkpoints; retrying once. The extraction is into the home "\n'
    '                f"directory the step daemon is configured for, which is shared with the operating system disk, "\n'
    '                f"and ENROOT_DATA_PATH set at submission does not reach it. Evidence: "\n'
    '                + " | ".join(lines_r[-3:]))\n'
    "            drill_runtime_retries.append({\"case\": case, \"first_exit\": code_r, \"evidence\": lines_r[-6:],\n"
    '                                          "retried_utc": utc_now()})\n'
    '            code_r, lines_r = run_capture_lane(0, [job_spec], resume=True, timings_name=f"capture_timings_resume_drill_{case}.json")\n'
    "            assert not (code_r != 0 and container_never_started(lines_r)), (\n"
    '                f"drill tamper case {case}: the container runtime refused the launch twice, which is a condition "\n'
    '                f"of this workstation rather than a coincidence, and this run cannot measure what it was asked "\n'
    '                f"to. The image extracts per step into the home directory on the operating system disk; moving "\n'
    '                f"that to the scratch device is site configuration. Evidence: " + " | ".join(lines_r[-4:]))\n'
    '        assert code_r == 0, f"drill tamper case {case} relaunch failed (exit {code_r}): " + " | ".join(lines_r[-4:])\n'
)

def _the_drill_says_which_of_two_things_failed(nb: Notebook) -> None:
    nb.sub(OLD, NEW, cell=DRILL_CELL)


def _the_record_carries_what_the_runtime_did(nb: Notebook) -> None:
    """A retry that leaves no trace is a flake nobody can count, and this one is worth counting."""
    nb.sub(
        '        "tamper_cases": tamper_rows,\n',
        '        "tamper_cases": tamper_rows,\n'
        '        "container_runtime_retries": drill_runtime_retries,\n',
        cell=DRILL_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_drill_says_which_of_two_things_failed(nb)
    _the_record_carries_what_the_runtime_did(nb)
