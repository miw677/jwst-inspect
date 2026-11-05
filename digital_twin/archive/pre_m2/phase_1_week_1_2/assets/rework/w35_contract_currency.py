#!/usr/bin/env python3
"""W35: a checkpoint written under an older contract still validated, and restored too little.

`step_ckpt_valid` checks three things: the state file says done, the configuration hash matches, and the pickle
still hashes to what the state file recorded. All three can hold for a checkpoint that is nonetheless unusable,
because it was written when the step's contract named fewer variables than it names now. The restore then walks
the list in the state file, puts back what that older run happened to pickle, and the run fails several cells
later on a name nobody restored.

This is not hypothetical: W34 added five names to the contract, and the very next resume would have restored the
same incomplete pickles and failed on the same `NameError` it was submitted to fix. The trap is worth closing
permanently rather than remembering to delete checkpoints by hand after every contract change, because the hand
is what forgets.

A checkpoint is now valid only if what it carries covers what the step is currently contracted to provide, and
the miss says which names are absent, so the re-execution explains itself in the log rather than looking like a
checkpoint that failed to take.
"""
VALID_OLD = '''    if state.get("provides") and (not pkl.exists() or sha256_file(pkl) != state.get("pickle_sha256")):
        return None
    return state'''

VALID_NEW = '''    if state.get("provides") and (not pkl.exists() or sha256_file(pkl) != state.get("pickle_sha256")):
        return None
    # A checkpoint from before a contract change passes every check above and still restores too little: the
    # restore replays the list the state file recorded, so a name added to the contract since is simply absent
    # and the run fails on it several cells later. What the checkpoint carries has to cover what the step is
    # contracted to provide now, or it is not a checkpoint for this notebook.
    _short = sorted(set(STEP_CKPT_PROVIDES.get(name, [])) - set(state.get("provides", [])))
    if _short:
        logger.info(f"checkpoint for step {name} predates its contract: it carries no {', '.join(_short)}, so it cannot satisfy a resume")
        return None
    return state'''


def apply(nbk):
    nbk.sub(VALID_OLD, VALID_NEW)
