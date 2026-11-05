#!/usr/bin/env python3
"""Close out the prose pass over sections 8 and 9: lead comments, em dashes, and the last long paragraphs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prose_edit

LEADS = [
    (143, 'SEMANTICS_LAYER = DIR_USD / "semantics_model_a.usda"',
     "# Author the semantics sublayer: one class per matched prim, plus the guide-purpose safety zone shells,\n"
     "# written as its own layer so the check scenes compose it over the delivered model A."),
    (147, "frame_xform_cache = UsdGeom.XformCache()",
     "# Measure the observatory V1/V2/V3 frame from the delivered geometry, then declare the attitude the captures\n"
     "# were rendered at, which is a separate quantity no ephemeris table carries."),
    (164, "if RUN_DOCTOR:",
     "# Platform preflight: run the doctor, archive its full output, and keep its exit code as acceptance evidence."),
    (174, 'for (stage_name, kind), record in sorted(probe_records.items()):\n    ms = record["milestones"]',
     "# Turn every probe record into a latency waterfall: the span between consecutive milestones, per stage and\n"
     "# launch kind, beside the steady-state frame statistics the same process measured after them."),
    (190, "scale_report = {",
     "# Assemble the scale report from the measured landmarks: the fit, its interval, the per-axis model, and the\n"
     "# sunshield study, then write the frames and scale plan document from it."),
    (207, "_capture_lock = threading.Lock()",
     "# Run the capture lanes concurrently, one contained srun step per lane, each with its own crash-restart\n"
     "# budget and per-frame resume."),
    (216, "_sweep_lock = threading.Lock()",
     "# Run the blocked samples-per-pixel sweep device by device and collect the per-block frame timings."),
    (225, "fig, (ax_t, ax_p, ax_e) = plt.subplots(1, 3, figsize=(FIG_W_WIDE, FIG_H_STD))",
     "# Figure: frame time, board power and energy per frame across the measured sample counts, per device."),
    (235, "sem_raw = sem_views[0]",
     "# Build the sensor mosaic: the RGB frame beside its semantic, instance and depth channels from one pose."),
    (260, 'TEL.set_phase("9.8 kit clean start")',
     "# The Kit clean-start bar, scored over every launch this run made."),
    (262, 'TEL.set_phase("9.9 figure audit")',
     "# The figure publication bar, scored over every figure written so far."),
]

EDITS = [
    # ---------------------------------------------------------------- em dashes in markdown
    (135, "`/root/Cube/Cube` \u2014 a two-metre cube at the origin", "`/root/Cube/Cube`, a two-meter cube at the origin"),
    (135, "changes exactly one authored decision \u2014 the approximation, and where the level names one, the hull vertex limit \u2014 so",
     "changes exactly one authored decision (the approximation, and where the level names one, the hull vertex limit), so"),
    (135, "one error-severity record per collider \u2014 1,600 of them \u2014 silently substituted",
     "one error-severity record per collider, 1,600 of them, then silently substituted"),
    (158, "- **`outputs/reports/remediation_table.csv`** \u2014 the accounting view,",
     "- **`outputs/reports/remediation_table.csv`**: the accounting view,"),
    (158, "- **`outputs/reports/week3_rebuild_queue.csv`** \u2014 the working view,",
     "- **`outputs/reports/week3_rebuild_queue.csv`**: the working view,"),
    (158, "the three that are honest at this point \u2014 the rebuild repairs it,",
     "the three that are honest at this point: the rebuild repairs it,"),

    # ---------------------------------------------------------------- section banners and long paragraphs
    (138,
     "# ---- momentum and energy across an unforced window ------------------------------------------------------------------\n"
     "# The spin is off the principal axes on purpose: a body spinning about a principal axis conserves its angular momentum\n"
     "# under an integrator that does nothing at all, so the free-precession case is the one that carries information. The\n"
     "# magnitude of angular momentum and the kinetic energy are frame-independent and gated; the vector is reconstructed on\n"
     "# the reported orientation and is reported against a looser bar, because a frame error shows there as a factor rather\n"
     "# than as a few percent.",
     "# Momentum and energy across an unforced window. The spin is off the principal axes on purpose, because a body\n"
     "# spinning about a principal axis conserves angular momentum under an integrator that does nothing at all. The\n"
     "# magnitude and the energy are frame-independent and gated; the vector is held to a looser bar."),
    (138,
     "# ---- collider levels of detail: fidelity against cost ---------------------------------------------------------------\n"
     "# Fidelity is a distance in metres along a line of sight: the same ray, the distance at which it first meets the cooked\n"
     "# colliders, and the distance at which it first meets the render triangles. Three quantities come out of the pair.\n"
     "# Whether the level agrees about being hit at all, how far its surface sits from the real one where both are hit, and\n"
     "# whether it encloses the surface: a convex approximation wraps the geometry, so the collider can only be reached\n"
     "# earlier, and a level that is reached later is inside its own mesh.",
     "# Collider levels of detail: fidelity against cost. Fidelity is a distance in meters along one line of sight, the\n"
     "# same ray reaching the cooked colliders and the render triangles, which answers three things: whether the level\n"
     "# agrees about being hit, how far its surface sits from the real one, and whether it encloses the surface."),
    (141,
     "# Author the semantics layer from the real scene: assign each matched logical assembly its component class (specification order breaks ties deterministically, ambiguity counted), author guide-purpose safety zones sized from the measured target envelope times the ratio knobs, and write everything as one sublayer the check scenes compose over model A.",
     "# Author the semantics layer from the real scene: give each matched logical assembly its component class, with\n"
     "# specification order breaking ties and ambiguity counted, and size the guide-purpose safety zones from the\n"
     "# measured envelope times the ratio knobs. Everything lands in one sublayer the check scenes compose."),
    (149,
     "# Author the layered check stages: the annotation overlay (axes triad scaled to the measured envelope, thin translucent zone shells at the authored radii, and the hero-camera frustum), the clean and annotated model A scene checks composing the semantics layer, the RTX material plates for the converted maps, and the semantic-color variant.",
     "# Author the layered check stages: the annotation overlay carrying an axes triad at the measured envelope, the\n"
     "# translucent zone shells and the hero-camera frustum; the clean and annotated scene checks that compose the\n"
     "# semantics layer; the material plates for the converted maps; and the semantic-color variant."),
    (205,
     "        # The one GPU launch of this run that never named its device. srun rewrites CUDA_VISIBLE_DEVICES into\n"
     "        # every step it starts from the job's own allocation, so the parent's scope does not survive into the\n"
     "        # container and the lane inherited the CUDA ordinal Slurm writes, which on this workstation is the\n"
     "        # administrative card. gpu_step_cmd has always exported the UUID here; this lane is built inline and did not.",
     "        # This lane names its device explicitly. srun rewrites CUDA_VISIBLE_DEVICES into every step it starts\n"
     "        # from the job's own allocation, so the parent's scope does not survive into the container and an\n"
     "        # inline lane would inherit the ordinal Slurm writes, which on this workstation is the admin card."),
    (212,
     "    # Unset inside the step rather than in the environment handed to srun. srun writes CUDA_VISIBLE_DEVICES into\n"
     "    # the step it launches from the job's own allocation, so a variable removed from the parent is back one\n"
     "    # process later and the tool sees it: the caller below builds an environment without it, the launcher\n"
     "    # restores it, dcgmi announces that it is ignoring it, and the assertion fires on the run's own scheduler.\n"
     "    # The container steps of this notebook unset their inherited variables the same way, in the shell they start.",
     "    # Unset inside the step rather than in the environment handed to srun, because srun writes\n"
     "    # CUDA_VISIBLE_DEVICES into the step from the job's own allocation, so a variable removed from the parent is\n"
     "    # back one process later and dcgmi announces that it is ignoring it. The container steps do the same."),
    (223,
     "    # The candidate is built from the composed check stage, so prims this run deactivates (the origin\n"
     "    # cube, the authoring camera and lights) cannot reach it, and the override layer it writes sublayers\n"
     "    # that same stage: materials, transforms, semantics and lighting all still come from the governed\n"
     "    # scene and only topology differs between the arms.\n"
     "    # The decimator is a maintained module rather than a cell, because it is the one piece of this\n"
     "    # section week 3 will import directly. It is copied into the run's own source tree first so the\n"
     "    # bundle carries the code that built the candidate, the way every generated script here does.",
     "    # The candidate is built from the composed check stage, so the prims this run deactivates cannot reach it and\n"
     "    # the override layer sublayers that same stage: materials, transforms, semantics and lighting still come from\n"
     "    # the governed scene, and only topology differs between the arms.\n"
     "    #\n"
     "    # The decimator is a maintained module rather than a cell, because week 3 imports it directly. It is copied\n"
     "    # into the run's own source tree first, so the bundle carries the code that built the candidate."),
    (272, "# the dispatch log as it stands at the acceptance cut; section 13.2 reports the same accounting in full",
     "# the dispatch log at the acceptance cut; 13.2 reports it in full"),
    (293,
     "# Close the run in the review's required order: finish computation, stop telemetry and persist it, write the final reports from the single result object, close the progress bar and log, and hand off to src/package_run.py, which saves the executed notebook, generates the HTML and review PDF exports, and only THEN builds the final manifest, SHA256SUMS, bundle, detached hash, and extract-verify pass. Nothing here builds a bundle, because a bundle built before the exports exist cannot contain them.",
     "# Close the run in the required order: finish computation, stop telemetry and persist it, write the final\n"
     "# reports from the single result object, then hand off to src/package_run.py, which saves the executed\n"
     "# notebook and its exports before building the manifest, bundle and extract-verify pass."),

    # ---------------------------------------------------------------- constraints worth keeping from the trim
    (218, "# observed for their whole duration rather than sampled once before them.",
     "# observed for their whole duration rather than sampled once before them. The monitor's process and its output\n"
     "# file cannot be pickled, so they are deliberately outside this step's checkpoint contract and are read from\n"
     "# the namespace here, where a resumed run legitimately has neither name bound."),
    (250, "# onto one canvas (an encoder needs a single frame size) and labelled with what it shows.",
     "# onto one canvas (an encoder needs a single frame size) and labelled with what it shows. The intermediate\n"
     "# frames are staged outside the run tree, because every file inside it owes the registry a provenance row."),
    (286, "# section bands.",
     "# section bands. The sampler is not stopped here: it keeps recording through the close-out and\n"
     "# src/package_run.py records its own packaging segment, so the end-to-end graph has no missing tail."),
]

if __name__ == "__main__":
    prose_edit.apply(EDITS)
