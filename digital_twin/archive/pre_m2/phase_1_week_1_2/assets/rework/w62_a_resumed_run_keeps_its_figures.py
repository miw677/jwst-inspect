"""w62: a resumed run knows about the figures its own earlier attempts drew.

The figure ledger is built in memory by save_fig, so it holds what this attempt drew. A resumed attempt skips
the steps that already committed, and those steps are where most figures come from, so the ledger at close-out
held a fraction of the run's figures and the publication bar reported ten of them as never written by this run.
They were written by this run. They are in outputs/figures with their sidecars, drawn under this style, by
attempts of this same run id.

This is the defect w61 fixed for the artifact registry, in the other ledger. The registry has a rehydration
path because deliverable validation needed one; the figure ledger never got one, and nothing noticed until a
resumed run reached the end.

Every figure carries a sidecar holding the exact caption row the ledger wants, so the rows are read back rather
than reconstructed. Two conditions and no judgement: the sidecar belongs to this run id, and the image it
describes is on disk. Whether the row passes the publication bar is the bar's business — a figure drawn under a
superseded style is restored and then reported as drawn under a superseded style, which is what it is, rather
than disappearing and being reported as missing, which it is not.
"""

OLD = '''_existing_ckpts = sorted(p.stem.replace("step_", "") for p in DIR_CKPT.glob("step_*.json"))'''
NEW = '''def rehydrate_figures(figure_dir, already_drawn):
    """The caption row of every figure an earlier attempt of this run drew and this one has not redrawn.

    save_fig writes each row into the figure's own sidecar as it draws it, so the rows come back from the
    sidecars rather than from a summary written later: at close-out the summary of an interrupted attempt is
    exactly the thing that does not exist. A row is taken when its sidecar names this run and the image it
    describes is still on disk. Nothing here judges the row. The publication audit applies the bars, and it can
    only apply them to a figure it has heard of.
    """
    restored = []
    for sidecar_path in sorted(figure_dir.glob("*.sidecar.json")):
        payload = json.loads(sidecar_path.read_text())
        caption = payload.get("caption") or {}
        name = caption.get("figure")
        if not name or name in already_drawn or payload.get("run_id") != RUN_ID:
            continue
        if not (figure_dir / name).exists():
            continue
        restored.append(caption)
    return restored


_ckpt_figures_restored = 0
if RESUMING and DIR_FIGS.exists():
    for _caption in rehydrate_figures(DIR_FIGS, {row["figure"] for row in FIGURE_LEDGER}):
        FIGURE_LEDGER.append(_caption)
        _ckpt_figures_restored += 1

_existing_ckpts = sorted(p.stem.replace("step_", "") for p in DIR_CKPT.glob("step_*.json"))'''

PRINT_OLD = '''+ f"; {_ckpt_registry_restored} registry row(s) restored from earlier attempts")'''
PRINT_NEW = '''+ f"; {_ckpt_registry_restored} registry row(s) and {_ckpt_figures_restored} figure caption(s) restored from earlier attempts")'''


def apply(nbk):
    nbk.sub(OLD, NEW)
    nbk.sub(PRINT_OLD, PRINT_NEW)
