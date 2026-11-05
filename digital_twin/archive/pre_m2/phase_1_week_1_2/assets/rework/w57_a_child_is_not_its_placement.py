"""w57: a replayed child is matched by what it is, not by which card it ran on.

The GPU diagnostic labels its launch with the card it was given: dcgmi_diag_gpu1 in the donor's allocation,
dcgmi_diag_gpu0 on a host that holds one card. Everything else about the two is the same child. The journal is
keyed by label, so the dry gate declared a frontier at a step the donor had recorded twice.

Placement is a property of the allocation, not of the child, and a dry run never has the donor's allocation:
that is the whole shape of a dry run. So a lookup that fails on the exact label tries again on the label with
its card index removed, and takes the match only when there is exactly one — two cards recorded under one stem
is an ambiguity a replay must not resolve by guessing. The substitution is announced with both names.

The label keeps the card in it. It is the right thing for a log line to say, and the journal is read by people
looking for which card a diagnostic ran on.
"""

OLD = '''    queue = dry_journal().get(label) or []
    assert queue, ('''
NEW = '''    queue = dry_journal().get(label) or []
    if not queue:
        # A card index in a label is placement, and a dry run runs where the donor did not. One stem, one
        # match, or nothing: two cards recorded under the same stem is a choice this cannot make for the caller.
        stem = re.sub(r"_gpu\\d+$", "", label)
        candidates = [k for k, v in dry_journal().items() if re.sub(r"_gpu\\d+$", "", k) == stem and v]
        if len(candidates) == 1 and candidates[0] != label:
            note(f"{label}: replaying the donor's {candidates[0]}, the same child on the card that run was given; "
                 f"a card index is where a child ran rather than what it is, and a dry run has the donor's journal "
                 f"without the donor's allocation")
            queue = dry_journal()[candidates[0]]
        elif len(candidates) > 1:
            note(f"{label}: the donor recorded {len(candidates)} launch(es) under this name on different cards "
                 f"({', '.join(sorted(candidates))}) and none under this one, so which of them to replay is not "
                 f"something this can decide")
    assert queue, ('''


def apply(nbk):
    nbk.sub(OLD, NEW)
