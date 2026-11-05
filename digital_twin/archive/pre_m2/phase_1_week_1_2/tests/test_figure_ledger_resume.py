"""What a resumed run knows about the figures it drew before it was interrupted.

The publication bar is applied to the figure ledger, and the ledger is built in memory as figures are drawn. A
resumed attempt skips the steps that draw most of them, so at close-out the bar reported ten figures as never
written by this run while they sat in outputs/figures with their sidecars, under this run's id.
"""
from __future__ import annotations

import json

import nbsource

# The ten the close-out bar reported, from job 2656.
REPORTED_MISSING = ["persistent_render_sweep.png", "spp_quality_study.png", "render_latency_waterfall.png",
                    "render_baseline_frames.png", "scale_residuals.png", "class_targeted_views.png",
                    "sensor_mosaic.png", "material_plates.png", "physics_dynamics.png", "provenance_graph.png"]


def rehydrate(run_id="RUN"):
    return nbsource.load_functions(["rehydrate_figures"], {"json": json, "RUN_ID": run_id})["rehydrate_figures"]


def write_figure(directory, name, run_id="RUN", style="0123456789abcdef", vector=None, on_disk=True):
    if on_disk:
        (directory / name).write_bytes(b"\x89PNG")
    caption = {"figure": name, "kind": "plot", "decides": "a thing", "bar": "a bar", "samples": "n=3",
               "vector": vector, "raster_dpi": 200, "size_in": [8.0, 4.8], "megapixels": 1.5, "style_sha": style}
    (directory / (name + ".sidecar.json")).write_text(json.dumps(
        {"figure": name, "run_id": run_id, "created_utc": "2026-08-09T01:00:00+00:00", "caption": caption}))
    return caption


def test_the_ten_figures_come_back(tmp_path):
    for name in REPORTED_MISSING:
        write_figure(tmp_path, name)
    restored = rehydrate()(tmp_path, set())
    assert sorted(row["figure"] for row in restored) == sorted(REPORTED_MISSING)
    assert all(row["decides"] and row["bar"] and row["samples"] for row in restored), \
        "the caption fields the audit checks did not survive the round trip"


def test_a_figure_this_attempt_has_already_drawn_is_not_restored_over(tmp_path):
    write_figure(tmp_path, "scale_residuals.png")
    assert rehydrate()(tmp_path, {"scale_residuals.png"}) == []


def test_another_runs_figure_is_not_adopted(tmp_path):
    write_figure(tmp_path, "sensor_mosaic.png", run_id="A_DIFFERENT_RUN")
    assert rehydrate()(tmp_path, set()) == [], \
        "a figure from another run would be counted as this run's own output"


def test_a_sidecar_whose_image_is_gone_is_not_restored(tmp_path):
    write_figure(tmp_path, "physics_dynamics.png", on_disk=False)
    assert rehydrate()(tmp_path, set()) == [], "the ledger would claim a figure the deliverable cannot embed"


def test_a_stale_style_is_restored_and_left_for_the_bar_to_judge(tmp_path):
    """Restoring it reports "drawn under a superseded style"; dropping it reports "never written", which is false."""
    write_figure(tmp_path, "material_plates.png", style="ffffffffffffffff")
    restored = rehydrate()(tmp_path, set())
    assert len(restored) == 1 and restored[0]["style_sha"] == "ffffffffffffffff"


def test_the_notebook_rehydrates_only_on_resume_and_reports_how_many():
    _index, cell = nbsource.cell_containing("_ckpt_figures_restored = 0")
    assert "if RESUMING and DIR_FIGS.exists():" in cell, "a fresh run would adopt figures left in the tree"
    assert "figure caption(s) restored from earlier attempts" in cell, \
        "the run does not say how much of its figure ledger it did not draw itself"
    assert cell.index("_ckpt_registry_restored") < cell.index("_ckpt_figures_restored"), \
        "the two ledgers are rehydrated out of order with the message that reports them"
