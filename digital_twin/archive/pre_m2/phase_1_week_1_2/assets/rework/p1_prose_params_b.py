#!/usr/bin/env python3
"""Prose pass over section 4.6.1 to 4.10: lighting, quality gates, backend dispatch, preflight and run staging."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prose_edit

EDITS = [
    # ---------------------------------------------------------------- 4.6.1 lighting and radiometry
    (24,
     "# Physical lighting knobs (G1-04, pulled into Phase 1). Everything the renderer is told about light is derived\n"
     "# here from measured spectra, the ephemeris, and cited physical constants; no illumination literal survives\n"
     "# downstream. The renderer's own response is measured rather than assumed, so an intensity is only ever a\n"
     "# physical irradiance divided by a measured response.",
     "# Physical lighting knobs (G1-04, pulled into Phase 1). Everything the renderer is told about light is derived\n"
     "# here from measured spectra, the ephemeris and cited constants, so no illumination literal survives\n"
     "# downstream and an intensity is only ever a physical irradiance divided by a measured response."),
    (24,
     "# Exposure is a photographic decision made once, from measured quantities, and applied identically to every\n"
     "# frame: a reference reflector fully lit by the epoch sun lands at a chosen display level. Nothing auto-exposes.",
     "# Exposure is one photographic decision, made from measured quantities and applied identically to every frame:\n"
     "# a reference reflector fully lit by the epoch sun lands at a chosen display level. Nothing auto-exposes."),

    # ---------------------------------------------------------------- 4.7 quality gates and evidence
    (26,
     "# Image quality gates per view family (validation, semantic debug, safety zone, presentation): occupancy range, luminance percentiles, shadow and highlight clipping, local contrast and edge density on the target mask, frustum margin, per-class pixel floor, and overlay occlusion cap.",
     "# Image quality gates per view family (validation, semantic debug, safety zone, presentation): occupancy\n"
     "# range, luminance percentiles, shadow and highlight clipping, local contrast and edge density on the target\n"
     "# mask, frustum margin, per-class pixel floor, and overlay occlusion cap."),
    (26,
     "# Widened Nsight trace and a real health baseline. The trace used to carry two API domains, which cannot show\n"
     "# where a path-traced frame's time goes on a Vulkan-backed renderer, and the diagnostic ran at its lowest level\n"
     "# with a device scope the tool announced it was ignoring.",
     "# Widened Nsight trace and a real health baseline. Two API domains cannot show where a path-traced frame's\n"
     "# time goes on a Vulkan-backed renderer, and a diagnostic at its lowest level with an ignored device scope\n"
     "# measures nothing about this run."),
    (26,
     "# Member onboarding evidence knobs: Slurm accounting window, the roster-to-username map, and the scheduled review note; the two member-evidence criteria stay pending (holding week2 and m1 incomplete) until members provide their own evidence, by owner decision.",
     "# Member onboarding evidence knobs: Slurm accounting window, roster-to-username map, and the scheduled review\n"
     "# note. The two member-evidence criteria stay pending until members provide their own evidence."),
    (26,
     "# Component instance identity: which physical part a surface belongs to, independent of what class it is. Each rule is class, bound-material regex (empty means any), and a mesh-name regex whose capture group is the instance key. Both surfaces are needed because the delivered asset separates segments by name and identifies mirror surfaces by material.",
     "# Component instance identity: which physical part a surface belongs to, independent of its class. Each rule\n"
     "# is a class, a bound-material regex (empty means any) and a mesh-name regex whose capture group is the\n"
     "# instance key. Both are needed: the asset separates segments by name and identifies mirrors by material."),
    (26,
     "# Class-targeted views: a full-frame observatory shot leaves any single component at a few percent of the image, which cannot evidence per-class or per-instance visibility. Each entry names the class to frame, the azimuth and elevation to see it from, and how tightly to fit it.",
     "# Class-targeted views. A full-frame observatory shot leaves any single component at a few percent of the\n"
     "# image, which cannot evidence per-class visibility, so each entry names the class to frame, the azimuth and\n"
     "# elevation to see it from, and how tightly to fit it."),
    (26,
     "# The independent class reference. The matcher predicts a class from a mesh's own leaf name, so a\n"
     "# reference that reads the same name scores the predictor against itself, which is what the previous\n"
     "# sunshield rule did. These two axes read properties the matcher never touches: which authored\n"
     "# assembly subtree the mesh hangs under, and which material is bound to it. Each rule carries the\n"
     "# membership it expects, so a redelivered asset fails the rule instead of quietly rescoring.",
     "# The independent class reference. The matcher predicts a class from a mesh's leaf name, so a reference that\n"
     "# reads the same name would score the predictor against itself. These two axes read properties the matcher\n"
     "# never touches: the authored assembly subtree, and the bound material. Each rule states the membership it\n"
     "# expects, so a redelivered asset fails the rule instead of quietly rescoring."),
    (26,
     "# The observatory frame. The V1/V2/V3 mapping was np.eye(3) with the state hardcoded to pending, so\n"
     "# it could neither pass nor fail. These knobs make it a measurement whose sign is fixed by physics\n"
     "# and whose result is checked against features that did not build it.",
     "# The observatory frame. These knobs make the V1/V2/V3 mapping a measurement whose sign is fixed by physics\n"
     "# and whose result is checked against features that did not build it."),
    (26,
     "# The declared observing attitude. It lives here rather than beside the lighting mathematics that uses it\n"
     "# because section 4 is the whole of the configuration: the table below is hashed and frozen, and a knob\n"
     "# registered after that freeze is a parameter two runs could differ in while both claim the same config hash.\n"
     "# It sits next to the field of regard because the declared pitch is the middle of that measured band, so the\n"
     "# pose and the constraint it has to satisfy are read together.",
     "# The declared observing attitude. It lives here rather than beside the lighting mathematics because section 4\n"
     "# is the whole of the configuration, and a knob registered after the freeze is a parameter two runs could\n"
     "# differ in while claiming one config hash. It sits by the field of regard, the band its pitch must satisfy."),
    (26,
     "# Provenance completeness: every path in the final manifest must carry exactly one current artifact-registry record, so the manifest's hashes and the registry's lineage describe the same set of files.",
     "# Provenance completeness: every path in the final manifest carries exactly one current registry record, so\n"
     "# the manifest's hashes and the registry's lineage describe the same set of files."),
    (26,
     "# Closed vocabularies for the acceptance rows. A tier outside this pair cannot be scored by the release gate, and a status outside this set breaks the checklist renderer, so both are asserted where the rows are built.",
     "# Closed vocabularies for the acceptance rows: a tier outside this pair cannot be scored by the release gate\n"
     "# and a status outside this set breaks the checklist renderer, so both are asserted where the rows are built."),
    (26,
     "# The three contract rules the delivered asset fails under the release pass, with the failure count each\n"
     "# produced when this expectation was written (run 20260809T000248Z_test). The gate reads this as a pin rather\n"
     "# than as an excuse: a rule that is not named here fails the gate, and a rule that is named here fails it too\n"
     "# once it produces more failures than the count recorded beside it. Closing them is the G1-02 rebuild's work,\n"
     "# which is why they are expected in weeks 1 and 2 and why the count is what makes them expected rather than\n"
     "# ignored. Emptying this knob restores a gate that requires a clean release pass.",
     "# The three contract rules the delivered asset fails under the release pass, each pinned to the failure count\n"
     "# it produced when this expectation was written. A rule not named here fails the gate, and a rule named here\n"
     "# fails it too once it exceeds its recorded count. Closing them is the G1-02 rebuild's work."),
    (26,
     "# The release gate's required states as ratified policy. Section 11.3 derives the same mapping from the required and decided_by fields on the state rows and asserts the two agree, so neither can drift away from the other; registry coverage, MLflow closure, and package verification are only knowable after packaging, so the packaging script fills them and rewrites the gate. A state absent from this list is informational and can never block or unblock a release.",
     "# The release gate's required states as ratified policy. Section 11.3 derives the same mapping from the state\n"
     "# rows and asserts the two agree. Registry coverage, MLflow closure and package verification are knowable\n"
     "# only after packaging, so the packaging script fills them. A state absent here can never block a release."),

    # ---------------------------------------------------------------- 4.9 measured backend dispatch
    (28,
     "A GPU dataframe is a claim about size. Before this revision the notebook made that claim in 70 of its 126 code\ncells while its largest table held 2,912 rows, its telemetry table 385 and its sweep table 240, and the one\nmeasurement it did make (the crossover study, at the very end) put the end-to-end break-even near a million rows\nand then changed nothing. The review named it: the GPU was decorative on the table paths, and being decorative\nthere made the places where it genuinely wins harder to see.\n\nSo the choice is measured here, once, before the first table exists. The calibration below times the three\noperations this notebook actually performs on tables, group-and-reduce, sort and self-merge, plus a CSV parse,\non pandas, on Polars and on cuDF, across a size ladder, with host-to-device and device-to-host transfer\nseparated from kernel time. It does the same for arrays on NumPy against CuPy. Everything downstream dispatches\non the break-even that comes out of it, and every data path logs which backend it got and what that cost, so\nsection 13.2 reports the achieved distribution rather than an intention.\n\nThree things about how this is built. Below the break-even the honest answer is a host table, and Polars earns\nits place there on parsing rather than as a wholesale pandas replacement, because a Polars frame handed to a call\nsite expecting pandas is a rewrite while a Polars parse handed back through Arrow is free. The array side is\ndispatched per operation rather than per size, because the three array workloads this notebook runs (a single\nelementwise pass, the percentile-and-log statistics of the image metrics, and the five windowed filters of an\nSSIM map) break even orders of magnitude apart, and one threshold would get at least one of them wrong. And the\ntwo largest paths are the honest test of whether any of this changes the answer: the 14,602-row ephemeris parse\nand the 2 megapixel image buffers are exactly the sizes where the measurement, not the habit, has to decide.\n\nWhatever it decides, the GPU work that is unambiguous stays where it is and is not on this page: the Warp\ngeometry kernels over more than a million faces in section 8.1.4, and the renderer, which is the entire reason\nthis pipeline runs on this machine.\n\nThe calibration runs before the telemetry sampler starts, so its own seconds are attributed to no phase; it is\nthe price of having the thresholds available to the first table the notebook builds.",
     "A GPU dataframe is a claim about size. Before this revision the notebook made that claim in 70 of its 126 code cells while its largest table held 2,912 rows, its telemetry table 385 and its sweep table 240, and the one measurement it did make, the crossover study at the very end, put the end-to-end break-even near a million rows and then changed nothing. The GPU was decorative on the table paths, and being decorative there made the places where it genuinely wins harder to see.\n\n"
     "So the choice is measured here, once, before the first table exists. The calibration below times the three operations this notebook performs on tables (group-and-reduce, sort, and self-merge) plus a CSV parse, on pandas, Polars and cuDF across a size ladder, with transfer separated from kernel time, and does the same for arrays on NumPy against CuPy. Everything downstream dispatches on the break-even that comes out of it, and every data path logs which backend it got and what that cost, so section 13.2 reports the achieved distribution rather than an intention.\n\n"
     "Three things about how this is built:\n\n"
     "- Below the break-even the honest answer is a host table, and Polars earns its place there on parsing alone, because a Polars frame handed to a call site expecting pandas is a rewrite while a Polars parse handed back through Arrow is free.\n"
     "- The array side dispatches per operation rather than per size, because the three array workloads here (a single elementwise pass, the percentile-and-log statistics of the image metrics, and the five windowed filters of an SSIM map) break even orders of magnitude apart, and one threshold would get at least one of them wrong.\n"
     "- The two largest paths are the honest test of whether any of this changes the answer: the 14,602-row ephemeris parse and the 2 megapixel image buffers are exactly the sizes where the measurement, not the habit, has to decide.\n\n"
     "Whatever it decides, the unambiguous GPU work stays where it is and is not on this page: the Warp geometry kernels over more than a million faces in section 8.1.4, and the renderer, which is the entire reason this pipeline runs on this machine.\n\n"
     "The calibration runs before the telemetry sampler starts, so its own seconds are attributed to no phase. That is the price of having the thresholds available to the first table the notebook builds."),
    (29,
     "# The measured backend dispatcher. Nothing here is a rule of thumb: the ladder below is timed on this machine,\n"
     "# in this kernel, on the operations this notebook performs, and the break-evens it produces are what dframe(),\n"
     "# dread_csv() and dbackend() dispatch on for the rest of the run. Transfers are timed separately from kernels\n"
     "# because for a table built from host lists and written back to a host file the transfer is the whole cost.",
     "# The measured backend dispatcher. The ladder below is timed on this machine, in this kernel, on the operations\n"
     "# this notebook performs, and its break-evens are what dframe(), dread_csv() and dbackend() dispatch on.\n"
     "# Transfers are timed apart from kernels: for a table built and written back on the host, transfer is the cost."),
    (29,
     "# cuDF, CuPy and Polars each pay a one-time cost on their first call in a process (allocator setup, kernel\n"
     "# specialization, thread pool). Absorbing it here keeps it out of the first ladder rung, where it would otherwise\n"
     "# be indistinguishable from that rung being slow.",
     "# cuDF, CuPy and Polars each pay a one-time cost on their first call in a process for allocator setup, kernel\n"
     "# specialization and thread pools. Absorbing it here keeps it out of the first ladder rung."),
    (29,
     "# The array ladder. One generic pass would understate the image work badly, so the three shapes measured here are\n"
     "# the three this notebook actually runs: a single elementwise pass with a reduction, the percentile-and-log\n"
     "# statistics every image metric computes, and the five windowed filters an SSIM map costs. They break even at\n"
     "# very different sizes, which is the whole reason dbackend() dispatches on the operation and not just the size.",
     "# The array ladder measures the three shapes this notebook actually runs: a single elementwise pass with a\n"
     "# reduction, the percentile-and-log statistics every image metric computes, and the five windowed filters an\n"
     "# SSIM map costs. They break even at very different sizes, which is why dbackend() reads the operation."),
    (29,
     "# Whether that number is a crossing or a bound. When no table operation wins anywhere on the ladder there is\n"
     "# nothing to measure, and the median above is ten times the top rung: a value the host beats at every size this\n"
     "# run will ever see, which is the right decision and the wrong word for it. The previous run printed \"against\n"
     "# the measured 40000000-row break-even\" on all 112 table rows of its dispatch log.",
     "# Whether that number is a crossing or a bound. When no table operation wins anywhere on the ladder there is\n"
     "# nothing to measure and the median above is ten times the top rung, which the host beats at every size this\n"
     "# run will see. The dispatch log says which of the two it is rather than calling a bound a measurement."),
    (29,
     "        # A tally of backends over paths of every kind and a tally over tables alone are different quantities.\n"
     "        # Dividing the first by the count of the second is how a report came to say \"117 of 112 table paths are\n"
     "        # host tables\". Both are kept here, each named for what it counts, and a sentence about tables may only\n"
     "        # use the per-kind one.",
     "        # A tally over paths of every kind and a tally over tables alone are different quantities, so both are\n"
     "        # kept here, each named for what it counts. A sentence about tables may only use the per-kind one."),

    # ---------------------------------------------------------------- 4.8 preflight, hash and freeze
    (30,
     "# Profile preflight: the single profile is the member-reproducible default; the dual profile requires a recorded grant and both devices actually visible. Detected devices may exceed the single profile's expectation on an unconstrained admin session, and the lanes still use only the granted count.",
     "# Profile preflight. The single profile is the member-reproducible default; dual requires a recorded grant and\n"
     "# both devices visible. An unconstrained session may detect more, and the lanes still use the granted count."),
    (30,
     "# The shared team card is never taken whole: the site publishes it in slices, caps how many one job may hold, and this run stays inside both so the rest of the team keeps capacity while it runs.",
     "# The shared team card is never taken whole: the site publishes it in slices and caps how many one job may\n"
     "# hold, and this run stays inside both so the team keeps capacity while it runs."),
    (30,
     "# The cards this run may place work on and the cards CUDA can see are the same set, exactly. The old form of\n"
     "# this check was an inequality against the host's whole card count, which is satisfied by a two-card\n"
     "# workstation whatever the run is scoped to, and it is what let a kernel on the administrative card, a\n"
     "# telemetry sampler reading both cards, and a per-phase summary adding their memory together all pass.",
     "# The cards this run may place work on and the cards CUDA can see are the same set, exactly. An inequality\n"
     "# against the host's card count would pass on a two-card workstation whatever the run is scoped to, which is\n"
     "# how a kernel, a sampler and a per-phase summary can each read a card this run was never granted."),
    (30,
     "# Freeze the registry: from here on any knob() call raises, so the configuration table below is complete by construction. The canonical YAML serialization is hashed as the parameter hash every artifact records.",
     "# Freeze the registry: from here any knob() call raises, so the configuration table below is complete by\n"
     "# construction. Its canonical YAML serialization is hashed as the parameter hash every artifact records."),
    (30,
     "# Plan baseline resolution: the expected plan hash is not a knob, it is read from the hashed change-control record beside the published revision, so no environment variable can point the run at a different baseline. An override is allowed only when it agrees with the record.",
     "# Plan baseline resolution: the expected plan hash is not a knob but a field of the hashed change-control\n"
     "# record, so no environment variable can point the run at a different baseline. An override must agree."),
    (30,
     "# Ratified bar floors: a knob may make a bar stricter, never looser. The floors live in a hashed policy file beside the plan, so a reviewer can prove which bars were in force without reading source.",
     "# Ratified bar floors: a knob may make a bar stricter, never looser. The floors live in a hashed policy file\n"
     "# beside the plan, so a reviewer can prove which bars were in force without reading source."),
    (30,
     "# Identity-independent hash: the frozen config minus the run-identity and execution-context knobs, which legitimately differ between a run and its own resume. Artifact provenance, sidecar currency, and step checkpoints bind to this hash so pause-and-resume across Slurm submissions stays valid.\n"
     "# The hashed fields are value, units and valid: what the knob makes the run do. The note is deliberately not\n"
     "# among them. It is prose about why the value is what it is and cannot change a measurement, and while it was\n"
     "# hashed, correcting one tolerance's explanation invalidated six committed checkpoints and re-executed a\n"
     "# 150-second probe on the resume that was supposed to skip it. The note stays in CONFIG_YAML_TEXT and in\n"
     "# CONFIG_HASH, which is the record a reviewer reads; it is this hash, the one resume answers to, that it leaves.",
     "# Identity-independent hash: the frozen config minus the run-identity and execution-context knobs, which\n"
     "# legitimately differ between a run and its own resume. Artifact provenance, sidecar currency and step\n"
     "# checkpoints bind to it, so pause-and-resume across Slurm submissions stays valid.\n"
     "# The hashed fields are value, units and valid: what the knob makes the run do. A note is prose about why the\n"
     "# value is what it is and cannot change a measurement, so it stays in CONFIG_HASH, the record a reviewer\n"
     "# reads, and out of this one, the hash a resume answers to."),
    (30,
     "# What a knob leaves this hash for is that it cannot change a number the run reports: these say how an\n"
     "# attempt is made and reported, not what is measured, and they legitimately differ between a run and its\n"
     "# own continuation. RUN_CONTINUE is the case that proves it. A submission sets it to new and a resume sets\n"
     "# it to the run id being resumed, so with it in here every resume presented a configuration differing from\n"
     "# the run it was resuming in precisely the field that said it was resuming it, and was refused for being a\n"
     "# different scientific run. Continuation could not work at all until this list caught up with it.",
     "# A knob leaves this hash when it cannot change a number the run reports: these say how an attempt is made,\n"
     "# not what is measured. RUN_CONTINUE is the clearest case, since a submission sets it to new and a resume\n"
     "# sets it to the run id being continued, which is the one field a continuation must be allowed to differ in."),
    (30,
     "# 4.3.1 Which scientific run is this? The frozen configuration above names it, so the question of which\n"
     "# directory to write into is the same question as which configuration this is, asked one step earlier. Every\n"
     "# candidate is judged on the stable configuration text it recorded: byte-identical means the same scientific\n"
     "# run carried further, and anything else means a different one that gets its own tree.",
     "# Which scientific run is this? The frozen configuration above names it, so the directory to write into is\n"
     "# decided by which configuration this is. Every candidate is judged on the stable configuration text it\n"
     "# recorded: byte-identical is the same run carried further, anything else is a different run with its own tree."),
    (30,
     "# A run id from the environment was chosen by whoever set it, and three things outside this notebook are\n"
     "# already using it by the time the registry freezes: the submission banner, the log file the batch script\n"
     "# writes into, and the terminal accounting job launched beside the run to record that its parent exited\n"
     "# cleanly. Choosing a different one here would leave that record describing a run that does not exist.",
     "# A run id from the environment is already in use by three things outside this notebook when the registry\n"
     "# freezes: the submission banner, the log file the batch script writes, and the terminal accounting job\n"
     "# beside the run. Choosing a different one here would leave those describing a run that does not exist."),

    # ---------------------------------------------------------------- 4.10 run staging
    (32,
     "# Run isolation: a new run writes into its own fresh runs/<RUN_ID>/ staging tree, so a file from another run can never satisfy a current-run deliverable check or enter the current manifest. A continuation re-enters the tree of the run whose frozen configuration is identical to this one, decided in 4.3.1, and revalidates its checkpoints instead of recomputing them; releases/candidate and releases/approved receive promoted trees only through promote.sh after the gate.\n"
     "# The run's identity was decided at the configuration freeze in 4.3.1, which is the first moment the frozen\n"
     "# configuration that names a scientific run exists. RESUMING is that decision, not a separate one.",
     "# Run isolation: a new run writes into its own fresh runs/<RUN_ID>/ staging tree, so a file from another run\n"
     "# can never satisfy a deliverable check or enter the manifest. A continuation re-enters the tree whose frozen\n"
     "# configuration is identical to this one and revalidates its checkpoints instead of recomputing them, and\n"
     "# releases/candidate receives a promoted tree only through promote.sh after the gate."),
    (32,
     "# This tree is in use, restated on a timer for as long as this process lives. Another execution reads it and\n"
     "# declines to continue this run rather than committing checkpoints over it. A heartbeat rather than a lock:\n"
     "# nothing a killed process leaves behind can be trusted to have been cleaned up, and a tree no one can\n"
     "# continue because a dead run still claims it is the same outage as a tree two runs wrote at once.",
     "# This tree is in use, restated on a timer for as long as this process lives, so another execution declines\n"
     "# to continue the run rather than committing checkpoints over it. A heartbeat rather than a lock, because a\n"
     "# tree nobody can continue after a crash is the same outage as a tree two runs wrote at once."),
    (32,
     "# A dry tree starts as a copy of the donor's artifacts, because the cells downstream of a container step read\n"
     "# what that step wrote. The donor's own bookkeeping is left behind: the log, the launch journal, the artifact\n"
     "# registry and the checkpoints are this attempt's to write, and seeding them would let a dry run inherit a\n"
     "# provenance record it did not produce. The copy is a copy, never a link, so no dry run can write through to\n"
     "# the donor it is replaying.",
     "# A dry tree starts as a copy of the donor's artifacts, because the cells downstream of a container step read\n"
     "# what that step wrote. The donor's bookkeeping is left behind, since the log, journal, registry and\n"
     "# checkpoints are this attempt's to write, and the copy is never a link, so a dry run cannot write through."),
]

DOCSTRINGS = [
    (29, "dcolumn", "One computed array in the form the frame it is about to become a column of can hold."),
    (29, "dframe", "Build one data path's table on the backend the calibration says is cheaper, and log the choice."),
    (29, "dmerge", "Join two tables after moving the smaller operand onto the backend the larger one is already on."),
    (29, "dread_csv", "Parse one CSV on the fastest of pandas, Polars and cuDF, measured on the real file."),
    (29, "dbackend", "Return the array and ndimage modules for one array path, dispatched on that operation's break-even."),
    (29, "dispatch_accounting", "Aggregate the dispatch log as it stands, so acceptance and section 13.2 read one accounting."),
    (30, "continuation_candidates", "Every run on disk this configuration could continue, newest first, each with a verdict."),
]

if __name__ == "__main__":
    prose_edit.apply(EDITS)
    prose_edit.set_docstrings(DOCSTRINGS)
