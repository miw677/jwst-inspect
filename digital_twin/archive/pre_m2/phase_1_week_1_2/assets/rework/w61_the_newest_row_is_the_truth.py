"""w61: rehydrating the registry keeps the newest row for a path, which is what the code beside it already says.

A resumed attempt reloads the rows earlier attempts wrote, so a step that is skipped still has a registry row
to be validated against. The comment above that loop says deliverable validation resolves each path to its
newest row. The loop cannot produce one: it skips a row whose path and sha256 it has already seen, and the
first row it sees is the oldest in the file.

For a file that regenerates byte-identically — a script written from a template, a manifest of the same inputs,
a stage authored from the same numbers — every attempt writes the same bytes, so only the first attempt's row
is ever kept. That row carries the parameter hash of the configuration that attempt ran under, which is four
configurations ago. Five deliverables failed provenance validation at step 60 of 65 for being produced under a
different configuration, and all five were regenerated identically by an attempt whose row was discarded as a
duplicate.

The dedupe is worth keeping: without it a run resumed fifteen times carries fifteen copies of every row. What
is wrong is which copy it keeps. This takes the newest row for each path, and the loop is now a function, so
what it does can be stated in a test rather than in a comment.
"""

OLD = '''_ckpt_registry_restored = 0
if RESUMING and REGISTRY_PATH.exists():
    _seen_rows = {(row.get("path"), row.get("sha256")) for row in ARTIFACT_REGISTRY}
    _current_paths = {row.get("path") for row in ARTIFACT_REGISTRY}
    for _line in REGISTRY_PATH.read_text().splitlines():
        if not _line.strip():
            continue
        _row = json.loads(_line)
        if _row.get("path") in _current_paths:
            continue
        if (_row.get("path"), _row.get("sha256")) not in _seen_rows:
            ARTIFACT_REGISTRY.append(_row)
            _seen_rows.add((_row.get("path"), _row.get("sha256")))
            _ckpt_registry_restored += 1'''
NEW = '''def rehydrate_registry(rows_on_disk, already_registered):
    """One row per path: the newest an earlier attempt wrote, for the paths this attempt has not written itself.

    The registry file is an append log across attempts, so a path a resumed run has been through several times
    appears several times. Which of those rows is kept decides whether a skipped step's deliverable passes
    provenance validation, because the row carries the parameter hash of the attempt that wrote it.

    Newest, therefore, and by the row's own timestamp rather than by its position in the file, since two
    attempts append to one file and the second one to finish is not always the second one to start. Keeping the
    first occurrence of each distinct (path, bytes) pair, which is what this did, keeps the oldest row for
    exactly the files that regenerate identically — which is most of the deliverables, that being what
    deterministic generation means.
    """
    newest = {}
    for row in rows_on_disk:
        path = row.get("path")
        if path in already_registered:
            continue
        held = newest.get(path)
        if held is None or str(row.get("created_utc", "")) > str(held.get("created_utc", "")):
            newest[path] = row
    return [newest[path] for path in sorted(newest)]


_ckpt_registry_restored = 0
if RESUMING and REGISTRY_PATH.exists():
    for _row in rehydrate_registry([json.loads(_line) for _line in REGISTRY_PATH.read_text().splitlines() if _line.strip()],
                                   {row.get("path") for row in ARTIFACT_REGISTRY}):
        ARTIFACT_REGISTRY.append(_row)
        _ckpt_registry_restored += 1'''

NOTE_OLD = '''# Resuming re-enters the same run directory with a fresh kernel, so the on-disk registry rows written by earlier attempts are reloaded here; skipped steps then still satisfy provenance-based deliverable validation. Paths the current attempt has already re-registered (config.yaml, the plan baseline) are skipped: their fresh rows are the truth and deliverable validation resolves each path to its newest row. Fresh runs have no prior rows and load nothing.'''
NOTE_NEW = '''# Resuming re-enters the same run directory with a fresh kernel, so the on-disk registry rows written by earlier
# attempts are reloaded here and a skipped step still has a row to be validated against. Paths this attempt has
# already registered are left alone: those rows are the current ones. For every other path the newest row on
# disk is taken, which is the statement of the most recent attempt that actually produced the file.'''


def apply(nbk):
    nbk.sub(NOTE_OLD, NOTE_NEW)
    nbk.sub(OLD, NEW)
