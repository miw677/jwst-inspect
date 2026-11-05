#!/usr/bin/env python3
"""W25: a host-only execution of the notebook that replays the container steps of a donor run.

The cost of finding a defect in this notebook has been one Slurm job: submit, wait for the queue, watch a Kit
container start, and learn twelve minutes later that a cell three steps on has a NameError. Almost none of the
defects found in the last day needed a GPU to find. They were a local read before assignment, a device array
assigned into a host frame, a stage garbage-collected mid-traversal, a Warp kernel declared in a cell body the
checkpoint magic runs through exec. Every one of those would have surfaced in under a minute if the notebook
could be executed on the host with the container work stubbed.

That is what the dry gate is. With DRY_RUN on and DONOR_RUN_ID naming an earlier run, the run tree is seeded
from the donor's artifacts and `run_streamed` returns what the donor's child processes returned instead of
launching anything. Every host-side cell body still executes for real: the same USD authoring, the same
dataframe work, the same assertions against the donor's artifacts.

Two properties matter more than reach:

  - It stops honestly. A label with no donor record is the frontier, and the run fails there saying so. It never
    invents an exit code, and it never lets a step that has not been executed anywhere look like it passed.
  - It cannot be mistaken for a real run. The tree carries a DRY_RUN marker, the marker names the donor, and
    promote.sh refuses any tree that carries one.

Reach today is bounded by what donors recorded: the launch journal has never captured child output, so this
change also starts capturing it. A dry gate can replay only as far as the newest real run reached, which makes
it a regression check behind the frontier rather than a way to see past it. That is still the loop that was
missing: after fixing a defect at the frontier, proving the twenty-six steps behind it still run costs a minute
on the host instead of a GPU job.
"""
KNOBS_OLD = '''RUN_ID = knob("RUN_ID", RESUME_RUN_ID or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{RUN_MODE}")'''

KNOBS_NEW = '''RUN_ID = knob("RUN_ID", RESUME_RUN_ID or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{RUN_MODE}")
# Dry execution: every cell body runs on this host for real and only the container children are replayed, from
# the journal a donor run recorded. It is a lint with the notebook's own semantics, not a run: it produces no
# measurement anyone may cite, which is why the tree it writes is marked and refused by promote.sh.
DRY_RUN = knob("DRY_RUN", False, as_bool, source_note="replay the donor's container children instead of launching any, so the notebook can be executed on the host in about a minute. The default is a real bool because knob() records defaults uncast")
DONOR_RUN_ID = knob("DONOR_RUN_ID", "", source_note="the run whose artifacts seed the dry tree and whose launch journal is replayed; required when DRY_RUN is on and meaningless otherwise")
DRY_RECORD_LINES = knob("DRY_RECORD_LINES", 1200, int, units="lines", source_note="child output lines kept per launch so a later dry run can replay what callers parse; the head and tail are kept and the middle is dropped, because callers read a marker near the start or a summary at the end")'''

ISOLATION_OLD = '''RUN_ROOT = RUNS_ROOT / RUN_ID
RESUMING = bool(RESUME_RUN_ID)'''

ISOLATION_NEW = '''RUN_ROOT = RUNS_ROOT / RUN_ID
DONOR_ROOT = RUNS_ROOT / DONOR_RUN_ID if DONOR_RUN_ID else None
RESUMING = bool(RESUME_RUN_ID)'''

SEED_OLD = '''for _d in (RUNS_ROOT, RELEASES_ROOT / "candidate", RELEASES_ROOT / "approved"):
    _d.mkdir(parents=True, exist_ok=True)'''

SEED_NEW = '''for _d in (RUNS_ROOT, RELEASES_ROOT / "candidate", RELEASES_ROOT / "approved"):
    _d.mkdir(parents=True, exist_ok=True)

# A dry tree starts as a copy of the donor's artifacts, because the cells downstream of a container step read
# what that step wrote. The donor's own bookkeeping is left behind: the log, the launch journal, the artifact
# registry and the checkpoints are this attempt's to write, and seeding them would let a dry run inherit a
# provenance record it did not produce. The copy is a copy, never a link, so no dry run can write through to
# the donor it is replaying.
if DRY_RUN:
    assert DONOR_RUN_ID, "DT_P1_DRY_RUN needs DT_P1_DONOR_RUN_ID naming the run whose container children it should replay; without a donor there is nothing to replay and the first contained step would have to be invented"
    assert not RESUMING, "a dry run cannot also be a resume: resume skips the steps a dry run exists to re-execute"
    assert DONOR_ROOT.exists(), f"donor run {DONOR_RUN_ID} not found at {DONOR_ROOT}"
    DRY_SEED_SKIP = {"checkpoints", "logs", "artifact_registry.jsonl"}

    def dry_reseed():
        """Copy in every donor artifact this tree is missing, and report how many. Never overwrites.

        Called once here and again after each replayed child, because a step often clears its own output
        directory before launching the child that fills it: the seed made at the start is gone by the time the
        replay stands in for that child. Only missing paths are restored, so anything this attempt actually
        computed is left alone. The donor's own bookkeeping is never copied: the log, the launch journal, the
        artifact registry and the checkpoints belong to the attempt that writes them, and inheriting them would
        let a dry run claim provenance it did not produce.
        """
        restored = 0
        for source in DONOR_ROOT.rglob("*"):
            relative = source.relative_to(DONOR_ROOT)
            if any(part in DRY_SEED_SKIP for part in relative.parts):
                continue
            target = RUN_ROOT / relative
            if source.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                restored += 1
        return restored

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    _dry_seeded = dry_reseed()
    (RUN_ROOT / "DRY_RUN.json").write_text(json.dumps({
        "dry_run": True, "donor_run_id": DONOR_RUN_ID, "run_id": RUN_ID, "seeded_files": _dry_seeded,
        "meaning": "every container child in this tree was replayed from the donor's launch journal, not executed. No number in this tree measures anything on this host, and promote.sh refuses any tree carrying this marker."}, indent=2))
    print(f"dry execution: {_dry_seeded} artifact(s) seeded from donor {DONOR_RUN_ID}; container children will be replayed from its launch journal and the tree is marked unpromotable")'''

REPLAY_OLD = '''def run_streamed(cmd, timeout_s, env=None, cwd=None, on_line=None, label="subprocess", grace_s=None, proc_holder=None):'''

REPLAY_NEW = '''def dry_journal():
    """The donor's launch journal, as a queue of records per label, read once."""
    if not hasattr(dry_journal, "queues"):
        journal = RUNS_ROOT / DONOR_RUN_ID / "outputs" / "logs" / "kit_launches.jsonl"
        assert journal.is_file(), (
            f"donor run {DONOR_RUN_ID} has no launch journal at {journal}, so there is nothing to replay. The "
            "journal is written by every real run; a donor from before it existed cannot drive a dry run")
        dry_journal.queues = {}
        for line in journal.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                dry_journal.queues.setdefault(record["label"], []).append(record)
        dry_journal.replayed = 0
    return dry_journal.queues


def dry_replay(label, cmd):
    """Return what the donor's child returned for this label, or stop at the frontier saying why.

    Records are consumed in order per label because a label repeats: a capture lane relaunches after a crash,
    and the drill runs the same job three times on purpose. Replaying the first record every time would tell a
    caller that a relaunch behaved exactly like the attempt that failed.
    """
    queue = dry_journal().get(label) or []
    assert queue, (
        f"dry execution reached {label}, which the donor run {DONOR_RUN_ID} never recorded"
        + (f" (it recorded {len(dry_journal().get(label, []))} of these and this attempt wanted one more)" if label in dry_journal() else "")
        + ". This is the frontier: the donor has no output for this child, so there is nothing honest to return. "
        "Run this step for real on a GPU, then use that run as the donor.")
    record = queue.pop(0)
    dry_journal.replayed += 1
    lines = list(record.get("lines") or [])
    dropped = record.get("output_lines", len(lines)) - len(lines)
    restored = dry_reseed()
    note(f"{label}: replayed from donor {DONOR_RUN_ID} (exit {record.get('exit_code')}, {len(lines)} of "
         f"{record.get('output_lines', len(lines))} output line(s), {record.get('wall_s')}s of real work skipped, "
         f"{restored} file(s) the child would have written restored from the donor)")
    if dropped > 0:
        note(f"{label}: {dropped} output line(s) from the middle of the donor's transcript are not in the journal; a caller parsing them will not find them")
    return record.get("exit_code"), lines, bool(record.get("timed_out"))


def run_streamed(cmd, timeout_s, env=None, cwd=None, on_line=None, label="subprocess", grace_s=None, proc_holder=None):'''

DRY_SHORTCUT_OLD = '''    grace_s = SUBPROC_GRACE_S if grace_s is None else grace_s
    _cmd_shown = " ".join(str(c) for c in cmd)'''

DRY_SHORTCUT_NEW = '''    if DRY_RUN:
        return dry_replay(label, cmd)
    grace_s = SUBPROC_GRACE_S if grace_s is None else grace_s
    _cmd_shown = " ".join(str(c) for c in cmd)'''

JOURNAL_OLD = '''    kit.update({"exit_code": proc.returncode, "timed_out": timed_out, "output_lines": len(lines),
                "wall_s": round(time.time() - _t_child, 2), "governed": bool(kit["reports"])})'''

JOURNAL_NEW = '''    kit.update({"exit_code": proc.returncode, "timed_out": timed_out, "output_lines": len(lines),
                "wall_s": round(time.time() - _t_child, 2), "governed": bool(kit["reports"])})
    # The transcript is kept so a later dry run can replay this child instead of launching it. Head and tail
    # rather than the tail alone: callers read a marker a script prints on startup as often as they read its
    # closing summary.
    kit["lines"] = lines if len(lines) <= DRY_RECORD_LINES else lines[:DRY_RECORD_LINES // 3] + lines[-(DRY_RECORD_LINES - DRY_RECORD_LINES // 3):]'''

MKDIR_OLD = '''    _d.mkdir(parents=True, exist_ok=RESUMING)'''

MKDIR_NEW = '''    _d.mkdir(parents=True, exist_ok=RESUMING or DRY_RUN)'''

LEDGER_OLD = '''kit_launch_df = dframe("kit_launches", [{k: v for k, v in r.items() if k not in ("sources", "samples")} for r in kit_launch_rows]) if kit_launch_rows else None'''

LEDGER_NEW = '''kit_launch_df = dframe("kit_launches", [{k: v for k, v in r.items() if k not in ("sources", "samples", "lines")} for r in kit_launch_rows]) if kit_launch_rows else None'''

PROMOTE_OLD = '''bundle = p1_root / "bundles" / f"phase1_{{run_id}}.tar.gz"'''

PROMOTE_NEW = '''dry_marker = p1_root / "runs" / run_id / "DRY_RUN.json"
if dry_marker.exists():
    problems.append(f"run {{run_id}} is a dry execution: its container children were replayed from donor {{json.load(open(dry_marker)).get('donor_run_id')}}, not executed, so nothing in the tree measures anything")
bundle = p1_root / "bundles" / f"phase1_{{run_id}}.tar.gz"'''


def apply(nbk):
    nbk.sub(KNOBS_OLD, KNOBS_NEW)
    nbk.sub(ISOLATION_OLD, ISOLATION_NEW)
    nbk.sub(SEED_OLD, SEED_NEW)
    nbk.sub(MKDIR_OLD, MKDIR_NEW)
    nbk.sub(REPLAY_OLD, REPLAY_NEW)
    nbk.sub(DRY_SHORTCUT_OLD, DRY_SHORTCUT_NEW)
    nbk.sub(JOURNAL_OLD, JOURNAL_NEW)
    nbk.sub(LEDGER_OLD, LEDGER_NEW)
    nbk.sub(PROMOTE_OLD, PROMOTE_NEW)
