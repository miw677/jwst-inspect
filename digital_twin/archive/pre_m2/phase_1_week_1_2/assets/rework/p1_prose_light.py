#!/usr/bin/env python3
"""Prose pass over sections 1, 3, 6, 10 and 12: shorter comments, one-line docstrings, reflowed markdown."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prose_edit

EDITS = [
    # ---------------------------------------------------------------- section 1: front matter
    (0,
     "This notebook executes the Phase 1 (weeks 1 and 2) plan of Group 1, Digital Twin and Asset Benchmark, end to end on the shared NVIDIA AI workstation: load and audit the frozen raw corpus, run every member workstream (appearance authored from the recovered Maya shading network record, component identity, physics reconstruction with a zero-gravity load test, contract validation on the NVIDIA Asset Validator engine), verify the phase experiments through the experiment loop, score every acceptance criterion against recorded review evidence, and report explicit technical states (never an approval tier) with every deliverable written to disk under registry provenance.",
     "This notebook executes the Phase 1 (weeks 1 and 2) plan of Group 1, Digital Twin and Asset Benchmark, end to end on the shared NVIDIA AI workstation.\n\n"
     "It loads and audits the frozen raw corpus, then runs every member workstream: appearance authored from the recovered Maya shading network record, component identity, physics reconstruction with a zero-gravity load test, and contract validation on the NVIDIA Asset Validator engine.\n\n"
     "It then verifies the phase experiments through the experiment loop, scores every acceptance criterion against recorded review evidence, and reports explicit technical states rather than an approval tier, with every deliverable written to disk under registry provenance."),
    (0,
     "The plan is an immutable baseline: the notebook hashes the frozen plan revision (revision 4 since 2026-08-07, the data-first rebaseline) against its change-control record and refuses a drifted plan; every measured value lands in the run's execution report, never in the plan. The pipeline consumes real data only and no interface stubs: every input is either the shared read-only corpus at `/data/shared/raw/` (verified against its manifest) or an artifact this notebook authors from that corpus plus cited published references. A self-containment audit asserts that no read leaves the shared roots or this folder and that every dependency is group-readable, which is what makes the run reproducible by any member, not just the author.",
     "The plan is an immutable baseline. The notebook hashes the frozen plan revision (revision 5 since 2026-08-10, which re-baselines week 3 on this phase's findings) against its change-control record and refuses a drifted plan, and every measured value lands in the run's execution report rather than in the plan.\n\n"
     "The pipeline consumes real data only, with no interface stubs. Every input is either the shared read-only corpus at `/data/shared/raw/`, verified against its manifest, or an artifact this notebook authors from that corpus plus cited published references.\n\n"
     "A self-containment audit asserts that no read leaves the shared roots or this folder and that every dependency is group-readable, which is what makes the run reproducible by any member rather than by its author alone."),
    (0,
     "Execution model: a scientific run is named by its frozen configuration, and an execution either continues the run on disk that shares it or is a new run in its own fresh `runs/<RUN_ID>/` staging tree. Interactive execution decides that for itself and says which it chose and why; a submission is a new run unless it names the one it continues with `DT_P1_RESUME_RUN_ID`, because the banner, the log and the terminal accounting record all name the run before the notebook starts. The kernel is the shared pinned environment at `/data/shared/env/miniforge3/envs/jwst-dt`, and every render or capture goes through Slurm `srun`. The member-reproducible default is the single-GPU profile; the dual profile needs a recorded grant. Run modes: `test` traverses every code path at reduced cost, `full_scientific` is the week 1-2 release run (audits, validators, the isolated render benchmark, validation visuals), and `extended_visuals` adds the presentation lane (4K hero, turntables, media). Dataframes run on GPU via cuDF, array math via CuPy, GPU telemetry via NVML with job-attributed columns beside host context; RTX path tracing runs through the pinned Isaac Sim container. After the notebook, `src/package_run.py` exports HTML and the review PDF, builds the final manifest, SHA256SUMS, and bundle, verifies by re-extraction, and closes the MLflow parent run that opened in the harness.",
     "Execution model: a scientific run is named by its frozen configuration, and an execution either continues the run on disk that shares it or is a new run in its own fresh `runs/<RUN_ID>/` staging tree.\n\n"
     "Interactive execution decides that for itself and says which it chose and why. A submission is a new run unless it names the one it continues with `DT_P1_RESUME_RUN_ID`, because the banner, the log and the terminal accounting record all name the run before the notebook starts.\n\n"
     "The kernel is the shared pinned environment at `/data/shared/env/miniforge3/envs/jwst-dt`, and every render or capture goes through Slurm `srun`. The member-reproducible default is the single-GPU profile; the dual profile needs a recorded grant.\n\n"
     "Run modes: `test` traverses every code path at reduced cost, `full_scientific` is the week 1-2 release run (audits, validators, the isolated render benchmark, validation visuals), and `extended_visuals` adds the presentation lane (4K hero, turntables, media).\n\n"
     "Dataframes run on GPU via cuDF, array math via CuPy, and GPU telemetry via NVML with job-attributed columns beside host context. RTX path tracing runs through the pinned Isaac Sim container.\n\n"
     "After the notebook, `src/package_run.py` exports HTML and the review PDF, builds the final manifest, SHA256SUMS, and bundle, verifies by re-extraction, and closes the MLflow parent run that opened in the harness."),

    # ---------------------------------------------------------------- 3.1 imports
    (3,
     "# All imports for the pipeline live in this cell; the notebook start time is captured first so total runtime covers everything below.",
     "# Every import the pipeline uses, with the notebook clock started first so elapsed time covers all of it."),
    (3,
     "# The one card this run may place work on, scoped before CuPy, Warp or RAPIDS can create a context. A CUDA\n"
     "# context binds the ordinal it was created with, so this has to happen above the imports below and cannot wait\n"
     "# for the knob registry in section 4; section 4.5 registers RUN_GPU_UUID from this same variable and asserts\n"
     "# the two agree, which is what keeps a frozen configuration honest about where the run ran.\n"
     "# It is a UUID and not an index because the two indices this workstation offers disagree: the site publishes\n"
     "# the shared Max-Q as /dev/nvidia0 (NVML minor 0, PCI F1:00.0) while CUDA enumerates the administrative\n"
     "# Workstation Edition as ordinal 0, and Slurm writes that ordinal into CUDA_VISIBLE_DEVICES for a shard\n"
     "# allocation. A run that trusted it measured itself on the card it was meant to leave alone.",
     "# The one card this run may place work on. A CUDA context binds the ordinal it was created with, so the scope\n"
     "# is set above every import that could create one, and section 4.5 asserts RUN_GPU_UUID still agrees with it.\n"
     "# A UUID rather than an index: the site publishes the shared Max-Q as /dev/nvidia0 (NVML minor 0) while CUDA\n"
     "# enumerates the administrative card as ordinal 0, so an index here can name either card."),
    (3, "# reading the Nsight range summary back for the frame-to-trace correlation",
        "# Nsight range summary rows for the frame-to-trace check"),
    (3, "# counters and per-key grouping in the material, geometry, and attribution audits",
        "# counters and grouping in the material and geometry audits"),
    (3, "# big-endian record unpacking for the Maya binary bump-amplitude recovery",
        "# big-endian records in the Maya binary bump recovery"),
    (3, "# quoting the diagnostic's argv for the shell that unsets its inherited device scope",
        "# quoting the diagnostic argv for the shell that runs it"),
    (3, "# code identity for step checkpoints, so a fix re-runs the steps it changed",
        "# code identity for step checkpoints"),
    (3, "# projected hull for the flat-to-flat and vertex-to-vertex scale landmarks",
        "# projected hull for the scale landmarks"),
    (3, "# GPU kernels for the per-face, per-normal and per-point geometry audit",
        "# GPU kernels for the per-face and per-point geometry audit"),
    (3, "# GPU estimators for weld-candidate and taxonomy clustering (NVIDIA RAPIDS)",
        "# GPU clustering for weld candidates and taxonomy (RAPIDS)"),
    (3, "# host dataframe the measured dispatcher selects for parsing below the cuDF break-even",
        "# host parsing below the measured cuDF break-even"),
    (3, "# NVIDIA nvImageCodec: GPU image decode and encode for the texture lane",
        "# NVIDIA nvImageCodec: GPU image decode for the texture lane"),
    (3, "# host dataframe below the measured break-even, which is where this run's tables live",
        "# host tables below the measured cuDF break-even"),
    (3, "# RAPIDS device memory resources, reported in the backend dispatch study (NVIDIA RAPIDS)",
        "# RAPIDS device memory pools, reported in the dispatch study"),
    (3, "# NVIDIA Asset Validator engine for the in-kernel contract rules (the engine omni.asset_validator.core ships)",
        "# NVIDIA Asset Validator engine for the contract rules"),
    (3, "# OpenUSD traversal, schemas, materials, geometry, physics, dependency analysis, asset resolution, diagnostics (usd-core)",
        "# OpenUSD schemas and dependency analysis (usd-core)"),

    # ---------------------------------------------------------------- 3.1.1 host and device tables
    (4,
     "The dispatcher two sections below hands a call site whichever table backend the measurement says is\ncheaper, which only works if the call site cannot tell. pandas and cuDF already agree on the surface this\nnotebook uses, with three exceptions: `to_pandas`, and `to_arrow` on a frame and on a column, all of which\nexist on cuDF alone. They are added to pandas here, before the first table is built, so that a data path can\nmove between host and device on a measurement without a single call site changing. `to_pandas` on a host frame\nreturns a copy rather than the frame itself, because that is what its cuDF twin returns and several call sites\nsort or reindex the result.",
     "The dispatcher two sections below hands a call site whichever table backend the measurement says is cheaper, which only works if the call site cannot tell the difference. pandas and cuDF already agree on the surface this notebook uses, with three exceptions that exist on cuDF alone: `to_pandas`, `to_arrow`, and `to_cupy`.\n\n"
     "Those three are added to pandas here, before the first table is built, so a data path can move between host and device on a measurement without a single call site changing. `to_pandas` on a host frame returns a copy rather than the frame itself, because that is what its cuDF twin returns and several call sites sort or reindex the result."),
    (5,
     "# The four cuDF-only methods this notebook calls, added to pandas so a data path can move between host and\n"
     "# device on a measurement instead of on a rewrite. Arrow is the interchange for values, which is what cuDF itself\n"
     "# returns, so a caller reading .to_arrow().to_pylist() gets the same Python objects either way; to_cupy is the\n"
     "# one direction that genuinely transfers, and it is spelled the same on both sides so the array code below a\n"
     "# dispatched table never learns which side the table came from.",
     "# The three cuDF-only methods this notebook calls, added to pandas so a data path can move between host and\n"
     "# device on a measurement instead of on a rewrite. Arrow carries the values either way, so .to_arrow().to_pylist()\n"
     "# returns the same Python objects on both sides; to_cupy is the one direction that genuinely transfers."),
    (5, "# cuDF returns a host copy; a view would alias the caller's frame",
        "# a view here would alias the caller's frame"),
    (5,
     "# What is deliberately not on the surface: any method whose return type differs between the two backends rather\n"
     "# than only its device. `unique()` is the one this notebook reached for; cuDF returns a Series and pandas a numpy\n"
     "# array, so a caller that chained `.to_arrow()` onto it worked on device and raised AttributeError on host, in a\n"
     "# cell far from here. Distinct values are read as `set(frame[column].to_arrow().to_pylist())` instead, and the\n"
     "# assertion below is what keeps the divergence documented where the surface is defined.",
     "# Deliberately not on the surface: any method whose return type differs between the backends rather than only\n"
     "# its device. cuDF's unique() returns a Series and pandas' returns a numpy array, so distinct values are read\n"
     "# as set(frame[column].to_arrow().to_pylist()) and the assertion below keeps that divergence documented here."),

    # ---------------------------------------------------------------- 3.2 environment report
    (7,
     "# Report the environment so a reader knows exactly what produced this run, and prove the interpreter itself is shared: a kernel under a home directory would make the run irreproducible for every other member, so it fails here. The GPU count assertion lives with the knob registry in section 4.",
     "# Report the environment that produced this run, and prove the interpreter is the shared one: a kernel under a\n"
     "# home directory would make the run irreproducible for every other member, so it fails here."),
    (7,
     "# NVIDIA Warp compiles its kernels to a cache directory; point it at the shared root so every member\n"
     "# reuses one warmed cache instead of writing a private one, then initialise before any kernel launch.",
     "# NVIDIA Warp compiles its kernels to a cache directory; point it at the shared root so every member reuses\n"
     "# one warmed cache instead of writing a private one, then initialize before any kernel launch."),
    (7,
     "# Which physical card the CUDA runtime actually handed this process, checked rather than assumed. Warp reports\n"
     "# the device UUID and PCI address of the ordinal it resolved, and NVML reports the same two for every card on\n"
     "# the host, so the scope set in 3.1 is provable here against an independent reading of the hardware. This is\n"
     "# the first line of the run that touches a GPU, and it is where a mis-scoped kernel now stops.",
     "# Which physical card the CUDA runtime actually handed this process, checked rather than assumed. Warp reports\n"
     "# the UUID and PCI address of the ordinal it resolved and NVML reports the same for every card on the host, so\n"
     "# the scope set in 3.1 is provable against an independent reading of the hardware before any kernel launches."),
    (7,
     "# Requirements audit: every imported third-party distribution must be pinned at its installed version in requirements.txt, so the file always reproduces this exact kernel.",
     "# Requirements audit: every imported distribution must be pinned in requirements.txt at its installed version,\n"
     "# so the file reproduces this exact kernel."),
    (7, "# the dispatcher is two sections away; both tables here are tens of rows, which is host by any measurement",
        "# tens of rows, which is host by any measurement"),
    (7,
     "# The static gate assets/run_checks.sh runs (tests/ under pytest, ruff over the maintained sources) is part of\n"
     "# this environment even though nothing in the notebook imports it, and an unchecked pin is a version claim\n"
     "# nobody verified.",
     "# The static gate assets/run_checks.sh runs (pytest over tests/, ruff over the maintained sources) is part of\n"
     "# this environment even though nothing here imports it, and an unchecked pin is an unverified version claim."),

    # ---------------------------------------------------------------- section 6: corpus audit
    (58,
     "# Load the provenance manifest on GPU and summarize every corpus: file count, on-disk gigabytes, and the retrieval window recorded at ingest.",
     "# Load the provenance manifest on GPU and summarize every corpus by file count, size, and retrieval window."),
    (60,
     "# Verify every input path exists, fully re-hash every file this run actually consumes against the manifest sha256, and spot-check a seeded sample of the rest of each corpus; any mismatch stops the run loudly.",
     "# Verify every input path exists, re-hash every file this run consumes against the manifest sha256, and\n"
     "# spot-check a seeded sample of the rest of each corpus. Any mismatch stops the run."),
    (60,
     "# Full integrity for consumed files, revision 4: every consumed file carries its own manifest row and is re-hashed against it, the extracted Maya members included, because the raw manifest gained per-member rows on 2026-08-06. The archive-chain fallback is retired; a consumed file without a manifest row is a hard stop reported to the data owner, never a workaround.",
     "# Full integrity for consumed files: every one carries its own manifest row and is re-hashed against it, the\n"
     "# extracted Maya members included. A consumed file without a manifest row is a hard stop for the data owner."),
    (60,
     "# Seeded per-corpus sample over the remaining corpus, restricted by the size-cap knob; selection is parameterized code, never a handpicked list.",
     "# Seeded per-corpus sample over the rest of the corpus, capped by knob and selected by code, never by hand."),
    (60,
     "# Self-containment audit: every dependency of this run (data, interpreter, platform binaries, container) must resolve under a group-readable allowed root or under this folder; a path outside that set means a member could not reproduce the run, so it fails here.",
     "# Self-containment audit: every dependency of this run, from data to interpreter to container, must resolve\n"
     "# under a group-readable allowed root or under this folder. A path outside that set is a run no member can\n"
     "# reproduce, so it fails here."),
    (62,
     "# Visualize the corpus: per-dataset size on a log scale and file counts, so the relative weight of each input is visible at a glance.",
     "# Visualize the corpus: per-dataset size on a log scale beside file counts, so the weight of each input shows."),

    # ---------------------------------------------------------------- section 10: experiment loop
    (265,
     "# Assemble the experiment loop record for the four Phase 1 experiments and decide each one from the states it\n"
     "# stands on. The decision used to be a boolean expression written beside the bar, over the same variables the\n"
     "# state vector reads two sections later but through a second copy of the logic; the copies agreed only because\n"
     "# nobody had yet edited one of them. The state values are computed once here, where every measurement that\n"
     "# feeds them exists, and section 11.3 builds the canonical state graph from this same mapping, so an experiment\n"
     "# and the release gate cannot read different values for one state.",
     "# Assemble the experiment loop record for the four Phase 1 experiments and decide each one from the states it\n"
     "# stands on. The state values are computed once here, where every measurement that feeds them exists, and\n"
     "# section 11.3 builds the state graph from this same mapping so the gate cannot read a different value."),
    (265,
     "# Decide each experiment, then bind it to the bytes it stands on. The evidence field used to be a comma-joined\n"
     "# sentence of file names, which is a claim a reader cannot check: nothing said the run wrote that file, and a\n"
     "# renamed sidecar would leave the citation reading plausibly forever. Every cited name is resolved against this\n"
     "# run's artifact registry and the decision log carries the digest, so a decision cites bytes this run hashed.",
     "# Decide each experiment, then bind it to the bytes it stands on: every cited name resolves against this run's\n"
     "# artifact registry and the decision log carries the digest, so a decision cites bytes this run hashed."),
    (265,
     '"""Decide one experiment: every named state at its required value and every measured condition true, or iterate naming what is off."""',
     '"""Decide one experiment from its named states and measured conditions, naming what is off when it iterates."""'),

    # ---------------------------------------------------------------- section 12: outputs and gate
    (279,
     "# Deliverable validation by provenance, never bare existence: every expected deliverable must have an artifact-registry row from THIS run (matching run id, parameter hash, and creation after notebook start) whose recorded hash still matches the bytes on disk. A stale file from a prior run can neither satisfy a check nor enter the manifest, because the run directory started empty and the registry is the manifest's source of truth.",
     "# Deliverable validation by provenance rather than by existence: every expected deliverable needs a registry\n"
     "# row from this run (matching run id and parameter hash, created after the notebook started) whose recorded\n"
     "# hash still matches the bytes on disk, so a stale file can neither satisfy a check nor enter the manifest."),
    (279,
     "# Closing sweep: control evidence authored by raw writes (validation control sets, control manifests, dependency audits) joins the registry with its owning workstream as producer, so coverage counts provenance rather than write style.",
     "# Closing sweep: evidence authored by raw writes joins the registry with its owning workstream as producer, so\n"
     "# coverage counts provenance rather than write style."),
    (279,
     "# Preliminary registry dump for in-notebook review; the final whole-tree manifest, SHA256SUMS, and bundle are built by src/package_run.py after the executed notebook and its exports exist, in the review's required order.",
     "# Preliminary registry dump for in-notebook review. The final manifest, SHA256SUMS and bundle are built by\n"
     "# src/package_run.py once the executed notebook and its exports exist."),
    (281,
     "# One authoritative release gate. Three places used to decide promotion independently (a state vector, an acceptance CSV, and a shell script reading a packaging report), which is how a run with a failing scene gate, a failing scale verdict, and a pending frame mapping could still be copied into releases/candidate. From here the gate file is the only authority: it names every required state with its exact required value, carries the hash chain a promotion must match, and fails closed on anything it cannot prove. The notebook resolves what it can and marks the packaging-decided states unevaluated, so a gate that never reaches the packaging script can never read as ready.",
     "# One authoritative release gate: the gate file names every required state with its exact required value,\n"
     "# carries the hash chain a promotion must match, and fails closed on anything it cannot prove. The notebook\n"
     "# resolves what it can and leaves the packaging-decided states unevaluated, so an unfinished run never reads\n"
     "# as ready."),
    (281,
     "# The promotion script reads the gate and nothing else, and it stages the candidate before removing the previous one so the published path is never briefly empty.",
     "# The promotion script reads the gate and nothing else, and it stages the candidate before removing the\n"
     "# previous one so the published path is never briefly empty."),
    (283,
     "# MLflow lifecycle summary: the parent has been open since the harness (plan, config, code, and input hashes logged before any work), the task children opened and closed at their workstream boundaries, and step metrics streamed incrementally. This cell logs the final state vector, metrics, and artifact sets onto the still-open parent; src/package_run.py closes it after exports and bundle verification, so a crash anywhere leaves a parent with incremental evidence rather than no run at all.",
     "# MLflow lifecycle summary. The parent has been open since the harness, with plan, config, code and input\n"
     "# hashes logged before any work, and the task children opened and closed at their workstream boundaries.\n"
     "# This cell logs the final states, metrics and artifact sets; src/package_run.py closes the parent."),
]

if __name__ == "__main__":
    prose_edit.apply(EDITS)
