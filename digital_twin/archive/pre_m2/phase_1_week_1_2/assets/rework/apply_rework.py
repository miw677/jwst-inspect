#!/usr/bin/env python3
"""Applies the release-grade rework to phase1_weeks1_2.ipynb in one deterministic pass.

Each workstream is a module under assets/rework/ exposing apply(notebook). Every replacement must
match exactly once or the whole run aborts before anything is written, and a timestamped backup is
taken first. Run with a subset of workstream ids to apply only those, or with none to apply all.
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from check_order import EMBEDDED_SCRIPTS
from nbedit import Notebook, check_embedded_scripts

WORKSTREAMS = [
    ("w01", "w01_env", "NVIDIA Warp, nvImageCodec, cuML and Polars in the environment and audit"),
    ("w02", "w02_lighting", "TSIS-1 derived sun, star-map dome in path tracing, measured exposure calibration"),
    ("w03", "w03_brdf", "Blinn-to-roughness and bump calibration, MDL tier, lighting-versus-BRDF factorial"),
    ("w04", "w04_render_bench", "Renderer residency readiness, unpooled distributions, measured concurrency, NVTX, nsys, DCGM"),
    ("w05", "w05_spp", "Independent-reference samples-per-pixel quality study with masked log-luminance, SSIM and edge stability"),
    ("w06", "w06_geometry", "Warp geometry audit, validator budgets, remediation table and week 3 rebuild queue"),
    ("w07", "w07_physics", "Physics beyond rest state: impulse, torque, momentum, inertia, collider audit"),
    ("w08", "w08_semantics", "Stratified multi-class reference, frame mapping, sunshield geometry investigation"),
    ("w09", "w09_dispatch", "Measured dataframe and array backend dispatcher"),
    ("w10", "w10_state_tests", "Canonical state graph, terminology linter, test suite, terminal Slurm accounting"),
    ("w11", "w11_kit", "Minimal Kit application configuration and the clean-start bar"),
    ("w12", "w12_figures", "Publication figure style, vector output, phase labels, page-one state matrix"),
    ("w13", "w13_runtime", "Absolute extension folders, no file-system watcher, physics on the supported Isaac core API"),
    ("w14", "w14_render_path", "The application derives from the stock base experience, so annotator reads return frames"),
    ("w15", "w15_local_order", "The optical-constants parser binds its material before the loop that reads it"),
    ("w16", "w16_backend_surface", "Distinct values read through the surface both dataframe backends carry"),
    ("w17", "w17_column_writeback", "Computed columns cross back into a dispatched frame through dcolumn()"),
    ("w18", "w18_render_container_mounts", "One cache root, one mount builder and a weights preflight for every render container"),
    ("w19", "w19_first_frame_readiness", "An unwritten annotator buffer is waited on; a wrong-shaped one still fails"),
    ("w20", "w20_cold_cache_reclaim", "Per-run cold shader caches no run can reuse are reclaimed with their size reported"),
    ("w21", "w21_stage_lifetime", "A traversal holds the stage it traverses instead of borrowing a temporary"),
    ("w22", "w22_kernel_module", "Every Warp kernel is declared in the archived kernels module, never in an exec'd cell body"),
    ("w23", "w23_resume_regions", "The three container steps that never committed a checkpoint close their own region"),
    ("w24", "w24_team_card", "Slices of the shared team card instead of an exclusively held administrative card"),
    ("w25", "w25_dry_gate", "Host-only dry execution that replays a donor's container children and stops at the frontier"),
    ("w26", "w26_step_registry", "The collider level-of-detail step is registered on the pipeline bar it reports to"),
    ("w27", "w27_rotation_reference", "Orientation is compared against the fixed-step form it follows, with the angular velocity's turn measured"),
    ("w28", "w28_lod_stage_units", "Every collider level-of-detail overlay declares the units of the overlay it modifies"),
    ("w29", "w29_rotation_conditioning", "The rotation angle is read off the relative quaternion's vector part, not an arc cosine at one"),
    ("w30", "w30_crash_exit", "A crashed contained step ends instead of waiting on a dump it cannot write and a dialog nobody can answer"),
    ("w31", "w31_hash_decisions", "Resume binds to what a knob makes the run do, not to the prose explaining why"),
    ("w32", "w32_rotation_attribution", "The push measures its rotation step by step as well as end to end, so the residual is attributable"),
    ("w33", "w33_readiness_measure", "The readiness gate measures brightness as a float, names which way it failed, and exits non-zero when it does"),
    ("w34", "w34_private_names_cross", "Every name that crosses a checkpoint boundary is in the contract, whatever it is called"),
    ("w35", "w35_contract_currency", "A checkpoint that predates its step contract is a miss, not a partial restore"),
    ("w36", "w36_pathtracer_priming", "Every render product renders once in real time before the path tracer, which writes nothing into one that has not"),
    ("w37", "w37_primed_capture_and_sweep", "The capture suite and the sample-count sweep prime their products too, on the strength of the same measurement"),
    ("w38", "w38_steady_state_sample", "The cold-versus-warm steady-state bar compares frame-time floors, which this distribution has, rather than medians, which it does not"),
    ("w39", "w39_nsys_counter_privilege", "The Nsight lane asks the driver whether it may sample hardware counters before requesting them"),
    ("w40", "w40_nsys_opengl_hang", "The Nsight lane stops tracing OpenGL, which hangs this Kit build during startup"),
    ("w41", "w41_table_name_collisions", "Three names each meant two tables; each table takes the name of the step that builds it"),
    ("w42", "w42_scale_interval_bars", "The landmark residual bars and their interval come from one function rather than a rounded field"),
    ("w43", "w43_merge_operand_backend", "A join puts its two operands on one backend, and every CSV read is labelled by the file it reads"),
    ("w44", "w44_ephemeris_epoch_coverage", "The ephemeris is read whole, because a row cap on a time series is a shorter mission rather than a coarser one"),
    ("w45", "w45_nsys_stale_export", "A recaptured trace drops the previous attempt's export, and every nsys summary is checked"),
    ("w46", "w46_swatches_face_the_light", "The material swatches are turned toward the epoch Sun, and a zero phase angle means zero"),
    ("w47", "w47_child_clock_and_canvas", "A replayed child reports the donor's clock, and no figure answers bad data with a bigger canvas"),
    ("w48", "w48_dry_unmeasurable_bars", "A dry tree lists the bars a replay cannot evaluate rather than failing on them"),
    ("w49", "w49_heartbeat_reaches_the_watchdog", "The liveness beat reaches the run log the watchdog reads, and the tool render is deadlined from its own measurement"),
    ("w50", "w50_sunlit_frame_gate", "A frame is judged by whether it holds sunlight rather than by its average brightness"),
    ("w51", "w51_annotations_do_not_shadow", "The annotation overlay stops casting shadows on the subject it annotates"),
    ("w52", "w52_a_turntable_is_a_series", "An orbit is judged as an orbit: every frame must render, and the series must be lit somewhere"),
    ("w53", "w53_dcgm_scope_survives_srun", "The GPU diagnostic drops its inherited device scope inside its own step, where srun cannot restore it"),
    ("w54", "w54_the_registry_is_the_pipeline", "The step registry lists the steps that run, in the order they run, and is rederived from the notebook by a test"),
    ("w55", "w55_replay_one_attempt", "A dry replay returns the donor's last attempt of each step, the one whose files are in the tree"),
    ("w56", "w56_a_kill_cannot_be_replayed", "The kill-and-resume drill declares itself unmeasurable under replay rather than reporting checkpointing broken"),
    ("w57", "w57_a_child_is_not_its_placement", "A replayed child is matched by what it is, so a card index in its label does not make it a different child"),
    ("w58", "w58_the_cards_this_run_may_touch", "Lanes and the diagnostic pick from the cards the site lets this run use, not from every card it can see"),
    ("w59", "w59_a_dark_cell_is_the_finding", "The priming loop reads the job's own declaration that it may be dark, so the darkness experiment can report darkness"),
    ("w60", "w60_two_rows_cannot_share_an_id", "Four acceptance rows that were sharing two ids get four, so the state matrix reaches the row it names"),
    ("w61", "w61_the_newest_row_is_the_truth", "A resumed run rehydrates the newest registry row for each path, not the oldest identical one"),
    ("w62", "w62_a_resumed_run_keeps_its_figures", "The figure ledger is rehydrated from the sidecars of figures earlier attempts of this run drew"),
    ("w63", "w63_the_report_names_the_traps_it_has", "The review report describes the hard negatives with fields those rows actually carry"),
    ("w64", "w64_a_bytecode_cache_is_not_a_deliverable", "Bytecode caches join the volatile list the provenance bar already exempts"),
    ("w65", "w65_a_step_reports_once", "A step that both restores and measures in one execution advances the bar once"),
    ("w66", "w66_packaging_rows_say_where_they_came_from", "The rows packaging appends carry the attempt, step and origin stamps the rest carry"),
    ("w67", "w67_the_silhouette_and_the_sunlit_part_of_it", "Occupancy is measured on the geometry silhouette and every luminance statistic on its sunlit part"),
    ("w68", "w68_the_hero_stands_on_the_sunlit_side", "The hero camera is placed by phase angle, on the hemisphere the sun lights"),
    ("w69", "w69_a_boundary_is_a_ring_not_a_veil", "Zone boundaries are drawn as rings at their radii instead of enclosing translucent shells"),
    ("w70", "w70_the_delivered_asset_s_three_rules_are_a_finding", "The scene release gate is pinned to the three rules the delivered asset fails and blocks on a fourth"),
    ("w71", "w71_a_bounding_sphere_fit_is_its_own_view", "The latency probe's frame is judged as the bounding-sphere fit it is, not as a composed view"),
    ("w72", "w72_the_hero_is_exposed_the_way_every_other_frame_is", "The hero is encoded from its radiance through the run's own exposure, and framed on its subject"),
    ("w73", "w73_a_class_view_looks_from_where_the_class_faces", "A class view searches stage directions instead of a cone around the Sun, and carries its own light"),
    ("w74", "w74_a_bar_cannot_be_finer_than_the_reference_it_is_read_against", "The sample-count study judges convergence at a tolerance its own reference can resolve"),
    ("w75", "w75_a_tree_with_no_launches_has_no_launch_to_judge", "The Kit clean-start bar joins the bars a replay records as unevaluated"),
    ("w76", "w76_one_card_named_by_what_it_is", "Every workload names its card by UUID, because this workstation's two card indices disagree"),
    ("w77", "w77_a_job_is_charged_for_what_it_used", "Per-phase accounting reports this job's own footprint, the device's, and the co-tenants' separately"),
    ("w78", "w78_a_band_that_never_resolves_is_the_finding", "Convergence is gated per band, the denoiser is declared and measured, and the level-of-detail pilot answers G1-17's entry question"),
    ("w79", "w79_a_default_is_not_a_decision", "The physics device, the collider candidates, the overlap bar and the fidelity limits are decided rather than inherited"),
    ("w80", "w80_one_render_path", "The member-facing render command and the measured instrument are made one renderer, and the exemption that covered the difference is removed"),
    ("w81", "w81_the_report_is_the_artifact", "Every count a document publishes is taken at close-out from the artifact it names, and the lint checks the numbers rather than the strings"),
    ("w82", "w82_a_pose_nobody_chose_is_still_a_pose", "The Horizons query is read off the tables that answer it, and the observatory attitude is declared and put on the path the light takes"),
    ("w83", "w83_the_baseline_this_run_answers_to", "The run executes against plan revision 5, and account setup is evidence rather than a release bar"),
    ("w84", "w84_two_thin_pdfs_and_a_committed_bundle", "Both PDFs and the review bundles are pipeline steps, at margins and a compression level chosen on evidence"),
    ("w85", "w85_the_readme_the_run_writes", "The folder README is a generated artifact, so revision 5 is told to the template rather than to the file"),
    ("w86", "w86_the_cube_is_named_where_it_lives", "Deactivation paths are absolute stage paths, read as written rather than appended to a root of the same name"),
    ("w87", "w87_the_reference_is_the_stage_the_colliders_came_from", "The ray study measures against the composed physics stage, so a deactivation is not reported as a coverage gap"),
    ("w88", "w88_the_attitude_is_declared_in_the_registry", "The declared attitude knobs move into section 4, so the pose travels inside the frozen config hash"),
    ("w89", "w89_one_row_per_parameter", "The astronomical unit is registered once, with its units and citation"),
    ("w90", "w90_the_record_follows_the_picture", "The tool launch's record is read where the deployed command writes it, beside the picture"),
    ("w91", "w91_a_path_is_not_a_prefix", "The agreement check builds its two sidecar paths from strings rather than adding to a Path"),
    ("w92", "w92_the_declared_denoiser_is_applied_where_it_survives", "The sweep applies its declared denoiser condition after each sample count rather than once before the helper exists"),
    ("w93", "w93_a_traceback_is_a_traceback_wherever_kit_prints_it", "A child traceback is counted even when Kit wraps it in one of its own log records"),
    ("w94", "w94_the_readme_names_the_gate_checker", "The generated README names the exit-gate checker and the generated scale plan states its per-axis entry condition"),
    ("w95", "w95_the_specification_carries_the_allocation", "The published render specification carries the allocation the run measures under and the tool renders governed stages with it"),
    ("w96", "w96_a_cache_is_part_of_the_configuration", "Every Kit cache is named for what its derived data came from, so no step reads a conversion made under other inputs"),
    ("w97", "w97_the_frame_says_which_cache_it_was_derived_with", "The launcher marks the cache it binds, the probe records what it found, and the deployment path is held to it"),
    ("w98", "w98_the_membrane_has_two_sides", "The doubled sunshield membranes are separated by their real thickness, and a surface in two places under two materials is a contract failure"),
    ("w101", "w101_a_container_that_never_started_is_not_a_drill_result", "A tamper drill whose container the runtime refused is retried once and reported as a runtime failure, not as a checkpoint result"),
    ("w100", "w100_the_frame_says_which_surfaces_it_shows", "Every governed frame records the prims it is a picture of, and a second frame of one scene from one camera must show the same ones"),
    ("w99", "w99_a_slice_is_not_an_amount_of_memory", "The run asks for the memory it measured and derives the slice count from the site, so republishing the card changes the request rather than the run"),
    ("w102", "w102_the_sample_count_is_eight_bits", "The per-iteration sample count is held below the build's measured eight-bit wrap, so a multiple of 256 renders its samples instead of a black frame"),
    ("w103", "w103_a_rerun_continues_a_run_or_is_a_new_one", "A scientific run is named by its frozen configuration, so a rerun continues the run that shares it instead of recomputing it under a new clock reading"),
    ("w104", "w104_a_checkpoint_answers_to_the_code_that_wrote_it", "Every step checkpoint is keyed to the code that produced it, so a fixed defect re-runs that step and what depends on it rather than everything or nothing"),
    ("w105", "w105_every_step_that_can_be_resumed_is", "Every step that can carry a checkpoint carries one, and a step whose values will not serialise records why instead of failing at the end of a long step"),
    ("w106", "w106_a_named_identity_is_still_a_choice", "A run id given in the environment is the identity a new run takes, so the batch banner, log and accounting record all name the run that actually happens"),
    ("w107", "w107_the_prose_says_what_a_rerun_now_does", "The execution-model paragraph, the isolation comment, the checkpoint layer and the generated README describe continuation and code keying rather than the old fresh-run model"),
    ("w108", "w108_the_key_record_is_not_a_step_checkpoint", "The code-key record is renamed and both counts of committed steps read a state file rather than a filename, so a run that committed nothing does not present itself as carrying work"),
    ("w109", "w109_a_lane_name_is_not_an_index", "A capture lane named rather than numbered finds its device without indexing by its own label, so the factorial study launches instead of raising before it starts"),
    ("w110", "w110_a_failed_run_lets_go_of_the_machine", "A run that has failed stops its samplers, writes down what they measured, releases its claim on the tree and says it is over, instead of sampling the host every second for hours"),
    ("w111", "w111_a_boundary_that_appears_twice_is_not_a_boundary", "A slice of the benchmark refuses a boundary line that occurs more than once, and the script it composes is read for names it never binds before it is shipped to a container"),
    ("w112", "w112_one_render_product_at_a_time", "The pilot tears down its arm's render product where the benchmark tears down its own, so a frame created after a destroyed product renders instead of returning zeros"),
    ("w113", "w113_authoring_a_layer_twice_in_one_kernel", "Authoring a USD layer replaces one this process already holds, so running the notebook twice in one kernel does not stop on a layer the first pass opened"),
    ("w114", "w114_a_prim_at_the_floor_is_not_a_difference", "The per-frame witness asks presence with two thresholds, so a sliver whose pixel count sits on the floor cannot make two frames of one scene disagree"),
    ("w116", "w116_how_a_run_is_attempted_is_not_what_it_measures", "The knobs describing how an attempt is made leave the frozen identity, so a resume no longer presents a different configuration in the field that says it is a resume"),
    ("w118", "w118_a_turntable_orbits_where_the_light_is", "Both turntables orbit a plane derived from the measured Sun direction, because the plane they orbited ran from 88 to 128 degrees of phase and was in shadow all the way round"),
    ("w119", "w119_a_child_that_starts_no_application_is_not_an_ungoverned_one", "Every launch declares whether it starts the Kit application, so the clean-start bar judges applications and not the video encoder"),
    ("w120", "w120_a_frame_of_a_scene_still_loading_is_not_a_dark_scene", "Priming counts only the frames it rendered with the stage resident, so a warm launch that reaches its first frame before the assets do is not reported as an unlit scene"),
    ("w121", "w121_the_launch_that_backs_a_step_is_its_latest_one", "The clean-start bar judges the newest journal row per label, because an append log across attempts holds rows for launches a later attempt replaced"),
    ("w122", "w122_the_row_the_gate_reads_carries_what_the_journal_recorded", "The rebuilt launch row keeps the declaration the journal recorded, which the bar was reading off a dict that never carried it"),
    ("w123", "w123_the_capture_window_is_sized_by_the_launch_it_bounds", "The Nsight window is derived from this run's own unprofiled launch of the same stage, because a fixed window fits the reduced profile and not the full one"),
    ("w124", "w124_a_published_count_is_refreshed_at_close_out", "The acceptance row the reports embed is rebuilt from the close-out figure audit, because it was written at the 9.9 bar before the reporting steps drew their own figures"),
    ("w125", "w125_a_step_that_fills_a_shared_record_provides_it", "A step that writes into RESULTS by subscript declares it, because a resume restores the names a step binds and a subscript binds none"),
    ("w126", "w126_a_decision_log_holds_one_line_per_decision", "The decision log replaces the line for a decision instead of appending a second one, because the log survives an attempt and the step that writes it re-executes"),
    ("w127", "w127_a_claim_on_the_tree_is_not_a_deliverable", "The packaging manifest excludes the run heartbeat, which has no provenance record and is rewritten by the kernel while packaging hashes the tree"),
    ("w128", "w128_a_file_declared_volatile_drifts_by_definition", "Bundle verification tells a missing file from one the run declared it keeps writing, because the open kernel appends to the run log while the bundle builds"),
]


def main(argv):
    wanted = [w for w in WORKSTREAMS if not argv or w[0] in argv]
    assert wanted, f"no workstream matched {argv}; known ids {[w[0] for w in WORKSTREAMS]}"
    tag = "rework" if not argv else "_".join(w[0] for w in wanted)
    nbk = Notebook(backup_tag=tag)
    print(f"applying {len(wanted)} workstream(s) to {nbk.path.name}")
    for wid, module_name, description in wanted:
        module = importlib.import_module(module_name)
        before = nbk.edits
        module.apply(nbk)
        print(f"  {wid} {description}: {nbk.edits - before} edit operation(s)")
    check_embedded_scripts(nbk.nb, [s for s in EMBEDDED_SCRIPTS if any(f"{s} = " in c.source for c in nbk.nb.cells)])
    nbk.save()


if __name__ == "__main__":
    main(sys.argv[1:])
