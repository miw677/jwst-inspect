"""w54: the step registry lists the steps that run, in the order they run.

`step_done` asserts that the step reporting itself is a registered one, which is the right bar and is the
reason this failed: two steps added to the notebook after the list was written were never added to the list,
and the run stopped at the first of them, `exposure_evidence`, after forty-six steps and twenty-five minutes of
GPU time. `document_lint`, nineteen steps further on, was the same defect waiting behind it.

The order was stale too, in four places, from steps that had been moved: the registry had material_library
before brdf_calibration, frame_transform before ephemeris_loader, dcgm_diag before resume_drill and
mosaic_panels before mdl_pair, while the run log for all four has them the other way round. Nothing dispatches
off this order — a step's reported position comes from the progress bar's own count — so the disagreement was
invisible until someone read both. Its length is load bearing: it is the bar's total, and a bar of 63 that
receives 65 updates reports 103% at the end of a clean run.

The list is rewritten here from the notebook itself, and tests/test_pipeline_registry.py rederives it the same
way on every run of assets/run_checks.sh, so the next step to be added is caught before it is submitted.
"""

OLD = '''PIPELINE_STEPS = [
    "env_report", "config", "harness", "manifest_audit", "input_integrity", "containment_audit", "corpus_chart",
    "tex_inventory", "tex_convert", "tex_gallery", "material_library", "mdl_tier", "contract_draft", "taxonomy_draft",
    "nk_audit", "solar_starmap_audit", "lighting_model", "radiometric_calibration", "brdf_calibration", "warp_geometry", "rebuild_queue", "governance", "convert_script", "lit_preview",
    "rebuild_plan", "component_instances", "physics_authoring", "collider_lods", "physics_smoke", "semantics_layer", "check_stages", "contract_rules", "asset_validator", "doctor",
    "render_baseline", "nsys_profile", "zone_knobs", "scale_frames", "frame_transform", "ephemeris_loader", "ephemeris_plots",
    "capture_suite", "dcgm_diag", "render_sweep", "resume_drill", "class_visibility", "mosaic_panels", "mdl_pair", "brdf_factorial", "turntable_media", "triptychs", "provenance_graph",
    "experiment_loop", "member_evidence", "reviews_gate", "acceptance", "run_manifest", "release_gate", "mlflow_evidence",
    "dispatch_report", "compute_report", "execution_report", "close_out",
]'''
NEW = '''# The steps this notebook runs, in the order it runs them. Two things depend on it: `step_done` refuses a name
# that is not here, which is what catches a step whose reporting was never wired up, and the length is the
# progress bar's total. It is checked against the notebook by tests/test_pipeline_registry.py rather than kept
# in step by hand, because it had drifted both ways at once: missing `exposure_evidence` and `document_lint`,
# which stopped a run at step 46 of 63 on a step that had been producing output for weeks, and holding four
# pairs in an order the run log contradicts.
PIPELINE_STEPS = [
    "env_report", "config", "harness", "manifest_audit", "input_integrity", "containment_audit", "corpus_chart",
    "tex_inventory", "tex_convert", "tex_gallery", "brdf_calibration", "material_library", "mdl_tier", "contract_draft",
    "taxonomy_draft", "nk_audit", "solar_starmap_audit", "lighting_model", "radiometric_calibration", "governance",
    "convert_script", "lit_preview", "rebuild_plan", "component_instances", "warp_geometry", "physics_authoring",
    "collider_lods", "physics_smoke", "semantics_layer", "check_stages", "contract_rules", "asset_validator",
    "rebuild_queue", "doctor", "render_baseline", "nsys_profile", "zone_knobs", "scale_frames", "ephemeris_loader",
    "frame_transform", "ephemeris_plots", "capture_suite", "resume_drill", "dcgm_diag", "render_sweep",
    "exposure_evidence", "class_visibility", "mdl_pair", "brdf_factorial", "mosaic_panels", "turntable_media",
    "triptychs", "provenance_graph", "experiment_loop", "member_evidence", "reviews_gate", "acceptance",
    "run_manifest", "release_gate", "mlflow_evidence", "dispatch_report", "compute_report", "document_lint",
    "execution_report", "close_out",
]'''

ASSERT_OLD = '''    assert name in PIPELINE_STEPS, f"unknown pipeline step {name}"'''
ASSERT_NEW = '''    assert name in PIPELINE_STEPS, (
        f"unknown pipeline step {name}: it reports itself finished and is not in PIPELINE_STEPS, so the progress "
        f"bar has no room for it and the run stops here. A step added to the notebook is added to that list, "
        f"which tests/test_pipeline_registry.py rederives from the notebook on every run of assets/run_checks.sh")'''


def apply(nbk):
    nbk.sub(OLD, NEW)
    nbk.sub(ASSERT_OLD, ASSERT_NEW)
