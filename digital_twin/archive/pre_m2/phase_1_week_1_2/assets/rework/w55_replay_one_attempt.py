"""w55: a replay returns one attempt's record beside that same attempt's files.

The donor is a run that was resumed twelve times, so its launch journal holds every attempt of every step: five
launches of the cold latency probe, eleven of the capture lane. The files those launches wrote are not a
history — each attempt overwrote the last — so what a donor tree holds is the final attempt's output. The
replay was pairing the two: it popped the journal's first record for a label and handed back the last
attempt's files.

Where that showed was the launch waterfall. The probe's start came from the record, 2026-08-09T00:11:32, and
its milestones from the record file on disk, written at 03:29:54, so the first segment of the waterfall was
three hours and eighteen minutes long. Every segment was positive, so the check for a backwards clock passed,
and the totals were written at 12000 seconds on an axis that ends at 519. The canvas check caught it, which is
what that check is for, but it can only say that something is drawn outside its axes.

The journal has recorded the attempt and the step on every line since it was written, so the queues are built
from the step's last attempt: the launches whose files are the ones in the tree. Within an attempt the order is
kept and repeats are kept, because a label repeating inside one execution is a real relaunch — the capture lane
restarting after a crash, the drill running the same job three times — and that is what the per-label queue was
for. What it was never for was replaying the run's own history.
"""

OLD = '''        dry_journal.queues = {}
        for line in journal.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                dry_journal.queues.setdefault(record["label"], []).append(record)
        dry_journal.replayed = 0'''
NEW = '''        records = [json.loads(line) for line in journal.read_text().splitlines() if line.strip()]
        # The last attempt of each step, and only it. A donor that was resumed holds every attempt in the
        # journal and one attempt's worth of files, the last, because each attempt overwrote the one before.
        # A record from an earlier attempt describes a child whose output is no longer in the tree, so replaying
        # it hands the caller one attempt's timings beside another attempt's files: three hours apart, in the
        # donor this was found on, which the launch waterfall drew as a three-hour first segment.
        last_attempt = {}
        for record in records:
            last_attempt[record.get("step")] = max(last_attempt.get(record.get("step"), 0), record.get("attempt", 0))
        current = [r for r in records if r.get("attempt", 0) == last_attempt[r.get("step")]]
        dry_journal.queues = {}
        for record in sorted(current, key=lambda r: r["started_utc"]):
            dry_journal.queues.setdefault(record["label"], []).append(record)
        dry_journal.superseded = len(records) - len(current)
        dry_journal.replayed = 0
        note(f"dry execution: donor {DONOR_RUN_ID} recorded {len(records)} launch(es) over "
             f"{len(set((r.get('step'), r.get('attempt')) for r in records))} step attempt(s); {len(current)} of them are the "
             f"last attempt of their step and are replayable, {len(records) - len(current)} are superseded attempts whose "
             f"output the donor tree no longer holds")'''

DOC_OLD = '''    Records are consumed in order per label because a label repeats: a capture lane relaunches after a crash,
    and the drill runs the same job three times on purpose. Replaying the first record every time would tell a
    caller that a relaunch behaved exactly like the attempt that failed.
    """'''
DOC_NEW = '''    Records are consumed in order per label because a label repeats within one execution of a step: a capture
    lane relaunches after a crash, and the drill runs the same job three times on purpose. Replaying the first
    record every time would tell a caller that a relaunch behaved exactly like the attempt that failed.

    The queue holds one step attempt, assembled in dry_journal: a label repeating across attempts of a resumed
    donor is the same launch done again, and only the last of those left its files behind.
    """'''

FRONTIER_OLD = '''        + (f" (it recorded {len(dry_journal().get(label, []))} of these and this attempt wanted one more)" if label in dry_journal() else "")'''
FRONTIER_NEW = '''        + (f" (it recorded {len(dry_journal().get(label, []))} of these in the last attempt of its step and this run wanted one more)" if label in dry_journal() else "")
        + (f", though {dry_journal.superseded} launch(es) from superseded attempts are in its journal" if getattr(dry_journal, "superseded", 0) else "")'''


def apply(nbk):
    nbk.sub(OLD, NEW)
    nbk.sub(DOC_OLD, DOC_NEW)
    nbk.sub(FRONTIER_OLD, FRONTIER_NEW)
