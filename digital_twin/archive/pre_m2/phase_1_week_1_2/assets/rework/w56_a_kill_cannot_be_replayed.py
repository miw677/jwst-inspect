"""w56: the drill that kills a process states that a replay cannot stand in for it.

Every other container step of this notebook is replayable, because what the notebook wants from it is what the
child returned and what it wrote. The kill-and-resume drill wants neither. It wants a process: it watches the
child's checkpoint directory, sends SIGTERM to its group the moment the seeded-random checkpoint lands, and
then damages that child's evidence four different ways to prove each tamper is caught. A record of a child that
exited three hours ago cannot be signalled, and the donor's four tamper relaunches left one sidecar between
them, so the four expectations cannot all be met from it.

Under replay the step failed at its first bar, saying checkpointing is broken. It is not broken. Nothing was
killed, because there was nothing to kill.

So this step is declared unmeasurable in a dry run, in the same place and the same file as the other bars a
replay cannot evaluate, and the drill record is taken from the donor with the donor named inside it. What that
buys is the rest of the notebook: the twenty steps after the drill are figures and reports, all host-side, all
checkable in two minutes instead of a GPU hour. What it costs is stated in DRY_RUN.json, which is the point of
that file.
"""

HELPER_OLD = '''    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    _dry_seeded = dry_reseed()'''
HELPER_NEW = '''    def dry_donor_report(name):
        """The donor's copy of a report this run cannot produce, brought into this tree and returned.

        Only for a step dry_unmeasurable has already declared, and only for what that step published: a report
        is a step's own statement of what it found, so the donor's is a true statement about the donor. It is
        stamped with the run it came from, both in the object returned here and in DRY_RUN.json, because a
        report that says it was produced by a run that did not produce it is worse than a missing one.
        """
        donor_copy = RUNS_ROOT / DONOR_RUN_ID / "outputs" / "reports" / name
        assert donor_copy.is_file(), (
            f"dry execution needs {name} from donor {DONOR_RUN_ID} because this step cannot be replayed, and the "
            f"donor never wrote one at {donor_copy}. This is the frontier for this step: run it for real on a GPU")
        payload = json.loads(donor_copy.read_text())
        payload["replayed_from_donor"] = DONOR_RUN_ID
        note(f"dry execution: {name} taken whole from donor {DONOR_RUN_ID}, which is the last run that measured it")
        return payload

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    _dry_seeded = dry_reseed()'''

REAL_OLD = '''else:
    def dry_unmeasurable(bar, reason):
        """In a real run every bar is evaluated, so this is the constant that says so."""
        return False
'''
REAL_NEW = '''else:
    def dry_unmeasurable(bar, reason):
        """In a real run every bar is evaluated, so this is the constant that says so."""
        return False

    def dry_donor_report(name):
        """A real run writes its own reports. Reached only if a caller asks for a donor's without checking."""
        raise AssertionError(f"a real run was asked for the donor's {name}; it produces its own")
'''

GUARD_HEAD = '''drill_donor = dry_donor_report("resume_drill.json") if dry_unmeasurable(
    "the kill-and-resume drill and its four tamper cases",
    "the drill measures a live process: it waits for a checkpoint to land, kills that child's process group, "
    "and then damages the evidence four ways to prove each damage is caught. A replayed child is a record of "
    "one that has already exited, so there is nothing to signal, and the donor's four relaunches left one "
    "sidecar between them rather than the four this asserts on") else None
if drill_donor is not None:
    drill_record = drill_donor
else:
'''


REPORT_OLD = '''step_done("resume_drill", resumed=drill_record["resumed_frames"], first_exit=kill_code)'''
REPORT_NEW = '''step_done("resume_drill", resumed=drill_record["resumed_frames"], first_exit=drill_record["first_pass_exit"])'''


def apply(nbk):
    nbk.sub(HELPER_OLD, HELPER_NEW)
    nbk.sub(REAL_OLD, REAL_NEW)
    # Both paths produce the record, so the line that reports the step reads the record rather than a local of
    # the path that ran: kill_code exists only where a process was killed.
    nbk.sub(REPORT_OLD, REPORT_NEW)

    index = nbk.find("resume drill never saw a frame checkpoint")
    source = nbk.nb.cells[index].source
    start = source.index("shutil.rmtree(drill_dir, ignore_errors=True)")
    end = source.index('\natomic_write_text(DIR_REPORTS / "resume_drill.json"')
    live = source[start:end]
    indented = "\n".join(("    " + line) if line.strip() else line for line in live.splitlines())
    nbk.edit_at(index, live, GUARD_HEAD + indented)
