#!/usr/bin/env python3
"""Prose pass over section 4.1 to 4.6: knob registry, plan baseline, textures, contract bars, render and capture."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prose_edit

EDITS = [
    # ---------------------------------------------------------------- 4.1 knob registry
    (10,
     "# Central knob registry: every parameter reads DT_P1_<NAME> from the environment first, then falls back to the run-mode default recorded here. The registry freezes once the config table is built; a knob registered after the freeze is a defect and raises, so no parameter can appear outside this cell.",
     "# Central knob registry: every parameter reads DT_P1_<NAME> from the environment first, then falls back to the\n"
     "# run-mode default recorded here. The registry freezes once the config table is built, so a knob registered\n"
     "# after the freeze raises and no parameter can appear outside this cell."),
    (10,
     "# Three run modes: test traverses every code path at reduced cost, full_scientific is the week 1-2 release run (all audits, validators, and benchmark plus validation visuals only), extended_visuals adds the presentation lane (hero, turntables, star composites, media). The legacy value full aliases to full_scientific.",
     "# Three run modes. test traverses every code path at reduced cost, full_scientific is the week 1-2 release run\n"
     "# (audits, validators, benchmark and validation visuals), and extended_visuals adds the presentation lane of\n"
     "# hero frames, turntables and media. The legacy value full aliases to full_scientific."),
    (10,
     "# Reproducibility and identity. RESUME_RUN_ID re-enters an existing run directory and loads its validated frame checkpoints; otherwise every run starts in a fresh empty staging directory.",
     "# Reproducibility and identity. RESUME_RUN_ID re-enters an existing run directory and loads its validated\n"
     "# frame checkpoints; otherwise every run starts in a fresh empty staging directory."),
    (10,
     '"""Return the env-overridable parameter value and record it (with units, valid range, and source) in the config table; raises after the registry freeze."""',
     '"""Return one parameter, env-overridable, recorded in the config table and refused after the freeze."""'),

    # ---------------------------------------------------------------- 4.2 plan baseline and inputs
    (12,
     "# Immutable plan baseline: the executing notebook proves which plan revision it ran against, and it reads that revision from a group-readable published snapshot so any member can verify the same baseline. The expected hash is not free to move: it comes from the hashed change-control record beside the snapshot, and an environment override has to agree with that record.",
     "# Immutable plan baseline: the notebook proves which plan revision it ran against, reading that revision from\n"
     "# a group-readable published snapshot so any member can verify the same baseline. The expected hash comes\n"
     "# from the change-control record beside the snapshot, and an environment override has to agree with it."),
    (12,
     "# Input paths: the shared read-only corpus is the only data source; no team-tree or stub inputs exist by owner decision (Group 1 authors everything else from this corpus plus cited references).",
     "# Input paths: the shared read-only corpus is the only data source, with no team-tree or stub inputs. Group 1\n"
     "# authors everything else from that corpus plus cited references."),
    (12,
     "# Output root: the shared Phase 1 weeks 1-2 folder (phase_1_week_1_2); members may also point DT_P1_P1_ROOT at a personal copy.",
     "# Output root: the shared phase_1_week_1_2 folder, or a personal copy through DT_P1_P1_ROOT."),
    (12,
     "# Self-containment: every path this notebook reads must resolve under one of these group-readable roots or under P1_ROOT itself; the section 6 audit enforces it.",
     "# Self-containment: every path read must resolve under one of these group-readable roots or under P1_ROOT,\n"
     "# which the section 6 audit enforces."),

    # ---------------------------------------------------------------- 4.3 textures and materials
    (14,
     "# G1-01 texture conversion knobs: convert at native resolution only, LDR to PNG and HDR to EXR, with pixel fidelity compared after decode against the tolerance. The dependency set comes from the composed OpenUSD stage through the asset resolver, and the binding set comes from the recovered shading network record, never from a name pattern.",
     "# G1-01 texture conversion knobs: native resolution only, LDR to PNG and HDR to EXR, pixel fidelity compared\n"
     "# after decode against the tolerance. The dependency set comes from the composed OpenUSD stage through the\n"
     "# asset resolver and the binding set from the recovered shading network record, never from a name pattern."),
    (14,
     "# Authored material library, plan revision 4: bindings come from the recovered Maya shading network record, role by role. Roles the modern renderer supersedes stay unbound and audited; nothing is inferred from a file name.",
     "# Authored material library: bindings come from the recovered Maya shading network record, role by role.\n"
     "# Roles the modern renderer supersedes stay unbound and audited, and nothing is inferred from a file name."),

    # ---------------------------------------------------------------- 4.3.1 BRDF calibration
    (16,
     "# G1-01 BRDF conversion knobs. Maya's Blinn \"eccentricity\" is the root-mean-square microfacet slope m of the\n"
     "# Beckmann facet-slope distribution in Blinn's 1977 model, which is what Maya's Blinn shader implements; the\n"
     "# release stage's UsdPreviewSurface specular lobe is GGX. The two distributions are not the same function, so\n"
     "# the conversion is a numeric lobe match (Beckmann m to GGX alpha) followed by an inversion of the renderer's\n"
     "# own measured roughness-to-alpha response. Both legs report a residual and both residuals gate the run.",
     "# G1-01 BRDF conversion knobs. Maya's Blinn eccentricity is the root-mean-square microfacet slope of Blinn's\n"
     "# 1977 Beckmann distribution and the release stage's specular lobe is GGX, so the conversion is a numeric\n"
     "# lobe match followed by an inversion of the renderer's measured response. Both legs gate the run."),
    (16,
     "# The renderer's own roughness convention is measured, not assumed: a row of spheres of known roughness is\n"
     "# rendered under a distant light of negligible angular size, the per-pixel half-angle geometry is reconstructed\n"
     "# analytically, and the GGX alpha each authored roughness actually produces is fitted from the rendered lobe.\n"
     "# The probed roughness values are not a hand-written list: they are laid down around the widths the recorded\n"
     "# eccentricities actually need, so the inversion below is always an interpolation and never an extrapolation.",
     "# The renderer's roughness convention is measured, not assumed: spheres of known roughness are rendered under\n"
     "# a distant light, the per-pixel half-angle geometry is reconstructed analytically, and the GGX alpha each\n"
     "# authored roughness produces is fitted from the lobe. The probed values bracket the recorded eccentricities."),
    (16,
     "# Probe illumination. A distant light is a delta source in the limit of zero angular size, but this RTX build was\n"
     "# measured to render a zero-angle distant light unreliably, so the probe uses the smallest angle that is sampled\n"
     "# and then proves the source is still negligible against the narrowest lobe it fits.",
     "# Probe illumination. A distant light is a delta source at zero angular size, but this RTX build renders that\n"
     "# unreliably, so the probe uses the smallest sampled angle and proves it negligible against the narrowest lobe."),
    (16,
     "# Every Maya linear working unit in metres. The scene's own unit is read from the LUNI chunk of its header rather\n"
     "# than assumed, because bumpDepth is a length in that unit and the slope derived from it divides by a distance\n"
     "# measured in stage units; the two are a hundred apart on this asset.",
     "# Every Maya linear working unit in meters. The scene's own unit is read from the LUNI chunk of its header,\n"
     "# because bumpDepth is a length in that unit and the derived slope divides by a distance in stage units, and\n"
     "# the two are a hundred apart on this asset."),
    (16,
     "# Normal-map convention probe: five patches of known tilt, each a solid-colour tangent-space normal texture read\n"
     "# through the same UsdUVTexture scale and bias the authored materials use, lit from four directions in turn.",
     "# Normal-map convention probe: five patches of known tilt, each a solid-color tangent-space normal texture\n"
     "# read through the same UsdUVTexture scale and bias the authored materials use, lit from four directions."),
    (16,
     "# MDL tier. Authored into its own layer, so the release stage keeps one renderable surface definition and the\n"
     "# comparison is an explicit pair of renders rather than a silent substitution of one shading language for another.",
     "# MDL tier, authored into its own layer, so the release stage keeps one renderable surface definition and the\n"
     "# comparison is an explicit pair of renders rather than a silent substitution of shading languages."),
    (16,
     "# Lighting-versus-BRDF factorial. Four two-level factors crossed completely, every cell rendered from the same\n"
     "# camera at the same sample count, and scored on the calibrated frame metrics so the attribution is a measured\n"
     "# decomposition of the frame's log-luminance rather than a narrative about which change mattered.",
     "# Lighting-versus-BRDF factorial: four two-level factors crossed completely, every cell rendered from one\n"
     "# camera at one sample count and scored on the calibrated metrics, so the attribution is a measured\n"
     "# decomposition of the frame's log-luminance."),

    # ---------------------------------------------------------------- 4.4 contract bars and references
    (18,
     "# Contract and validation bars, ratified defaults from the Phase 1 plan (raise freely, lowering needs the Program Director).",
     "# Contract and validation bars, ratified in the Phase 1 plan. Raising one is free, lowering needs the\n"
     "# Program Director."),
    (18,
     "# Authored component specification (class:min_instances:name-patterns), the single source for the contract and the taxonomy. Classes and counts come from the published observatory composition (DIMS_CITATION, north star 5.1); the match patterns are the parameterized selection rule authored from the measured model A prim vocabulary (hga is the high-gain antenna family, iec the ISIM electronics compartment, wing the solar array structure, midstr and tube the deployable structure), ordered specific to generic because claim order is the deterministic tie-break. Hit counts are reported as evidence, never assumed.",
     "# Authored component specification (class, minimum instances, name patterns), the single source for both the\n"
     "# contract and the taxonomy. Classes and counts come from the published observatory composition; the patterns\n"
     "# are authored from the measured model A prim vocabulary (hga the high-gain antenna, iec the ISIM electronics\n"
     "# compartment, wing the solar array, midstr and tube the deployable structure) and ordered specific to generic\n"
     "# because claim order is the tie-break. Hit counts are reported as evidence, never assumed."),
    (18,
     "# Documented real gaps of the delivered model A stage, each carried as a governed allowlist entry with owner and expiry: the three classes with zero prim-name evidence in the measured vocabulary, the inspector (a separate authoring task, not part of the target stage), the label coverage floor (unmatched prims are the rebuild's workload), and the one unresolved asset reference inside the delivered usdc.",
     "# Documented gaps of the delivered model A stage, each a governed allowlist entry with owner and expiry: the\n"
     "# three classes with zero prim-name evidence, the inspector (a separate authoring task), the label coverage\n"
     "# floor (unmatched prims are the rebuild's workload), and one unresolved reference inside the delivered usdc."),
    (18,
     "# Safety zone design: radii derive from the measured target envelope (real geometry) times these documented ratios; the ratio provenance is the heritage proximity-operations literature staged in the raw corpus (HERITAGE_REFS, including the commissioning report PDF under inspector_refs).",
     "# Safety zone design: radii derive from the measured target envelope times these documented ratios, whose\n"
     "# provenance is the heritage proximity-operations literature staged in the raw corpus as HERITAGE_REFS."),
    (18,
     "# Published reference dimensions used as scale hypotheses, never asserted blindly; provenance strings travel with the values. Two primary-mirror figures exist in the literature and are carried as separate cited knobs.",
     "# Published reference dimensions used as scale hypotheses, never asserted blindly, with provenance strings\n"
     "# travelling beside the values. The two primary-mirror figures in the literature are separate cited knobs."),
    (18,
     "# The sunshield investigation. The membranes were measured only as a stack union against a published\n"
     "# length and width, which reported a 6.7 percent aspect error and stopped there. These knobs let the\n"
     "# study say what the error is made of.",
     "# The sunshield investigation. A stack union measured against a published length and width reports an aspect\n"
     "# error and stops there; these knobs let the study say what that error is made of."),
    (18,
     "# G1-20 physics reconstruction knobs: the cited total mass, the collider approximation, and the zero-gravity smoke bars. The mass citation is a stored reference in docs/refs with its sha256 recorded beside it.",
     "# G1-20 physics reconstruction knobs: cited total mass, collider approximation, and the zero-gravity smoke\n"
     "# bars. The mass citation is a stored reference in docs/refs with its sha256 recorded beside it."),
    (18,
     "# Tier 2 physics: the dynamics that make the mass properties measurable, and the collider audit. Every closed form\n"
     "# below is the one for semi-implicit (symplectic) Euler at a fixed step, not the continuum solution, because that is\n"
     "# the integrator PhysX runs; the continuum value is reported beside it so the discretization term is visible rather\n"
     "# than hidden inside a tolerance.",
     "# Tier 2 physics: the dynamics that make the mass properties measurable, and the collider audit. Every closed\n"
     "# form below is the one for semi-implicit Euler at a fixed step, the integrator PhysX runs, with the continuum\n"
     "# value reported beside it so the discretization term is visible rather than hidden inside a tolerance."),

    # ---------------------------------------------------------------- 4.5 render baseline and GPU profile
    (20,
     "# Week 2 render throughput baseline knobs (validation preset). One cold launch plus one cache-warm launch per stage, each holding a persistent renderer for its timed frames; repeated whole-process startups measured startup cost over and over and told us nothing about the renderer.",
     "# Week 2 render throughput baseline knobs, validation preset: one cold launch plus one cache-warm launch per\n"
     "# stage, each holding a persistent renderer for its timed frames, so launch cost and frame cost stay apart."),
    (20,
     "# Latency waterfall: one probe process per stage per launch kind resolves where end-to-end latency actually goes, then holds the renderer open for the frame statistics.",
     "# Latency waterfall: one probe process per stage per launch kind resolves where end-to-end latency goes, then\n"
     "# holds the renderer open for the frame statistics."),
    (20,
     "# Kit application knobs. Every contained step starts from one application configuration this run authors, and\n"
     "# these are the four decisions that configuration makes: which file to start from, what must be enabled, what may\n"
     "# be missing, and how much error-severity output a start may produce and still count as clean.",
     "# Kit application knobs. Every contained step starts from one application configuration this run authors, and\n"
     "# these are its four decisions: which file to start from, what must be enabled, what may be missing, and how\n"
     "# much error-severity output a start may produce and still count as clean."),
    (20,
     "# The card or cards this run may place work on, by UUID, which is the one name NVML, CUDA, Warp and DCGM all\n"
     "# spell the same way. Section 3.1 exported it into CUDA_VISIBLE_DEVICES before any CUDA context existed and\n"
     "# read it from this same DT_P1_RUN_GPU_UUID variable, so the frozen configuration and the live process cannot\n"
     "# describe different hardware; the assertion below is what makes that a fact rather than an intention.",
     "# The card or cards this run may place work on, by UUID, the one name NVML, CUDA, Warp and DCGM spell alike.\n"
     "# Section 3.1 exported this same DT_P1_RUN_GPU_UUID into CUDA_VISIBLE_DEVICES before any CUDA context\n"
     "# existed, and the assertion below proves the frozen configuration and the live process agree."),
    (20,
     "# Member-reproducible GPU profile: single (default, one device, any member reproduces the principal findings) or dual (both devices, requires an explicitly recorded grant). Lanes derive from the profile and never exceed detected devices.",
     "# Member-reproducible GPU profile: single is the default and reproduces the principal findings on one device,\n"
     "# dual needs a recorded grant. Lanes derive from the profile and never exceed the detected devices."),
    (20,
     "# Allocation shape. Inside a Slurm allocation every GPU step overlaps the parent's already-held resources: a step that requests a generic resource the parent never held cannot be scheduled, which is exactly how the previous run's inner steps and its allocation disagreed. Outside an allocation the notebook requests its own, and it requests slices of the shared team card rather than a card held whole: the run's measured peak is 27.1 GiB, so a whole 95 GiB card would be idle capacity nobody else could reach for the length of the run.",
     "# Allocation shape. Inside a Slurm allocation every GPU step overlaps the parent's already-held resources, so\n"
     "# a step requesting a generic resource the parent never held cannot be scheduled. Outside an allocation the\n"
     "# notebook requests slices of the shared team card rather than the whole card: this run peaks at 27.1 GiB, so\n"
     "# holding all 95 GiB would idle capacity nobody else could reach."),
    (20,
     "# Where a contained render finds its cache. The builder has always owned this string; the process inside\n"
     "# now has to read the directory as well as be given it, and a second copy of the path would fail open --\n"
     "# a reader looking at a mount point nothing is bound to finds an empty directory and calls the cache clean.",
     "# Where a contained render finds its cache. The builder owns this string and the process inside reads the\n"
     "# directory rather than being told about it, because a second copy of the path fails open: a reader looking\n"
     "# at an unbound mount point finds an empty directory and calls the cache clean."),
    (20,
     "# Lane starts stagger so a user's first-ever container bootstrap (per-user enroot state) is never created by two concurrent steps at once; a render that exits clean without its file (the renderer's cold-cache startup race) is retried loudly up to the retry knob.",
     "# Lane starts stagger so a user's first container bootstrap is never created by two concurrent steps. A render\n"
     "# that exits clean without its file, the renderer's cold-cache startup race, retries loudly up to the knob."),
    (20,
     "# G1-06 renderer benchmark validity knobs. The old readiness condition was a non-black frame, which a stage\n"
     "# whose materials are still compiling satisfies immediately; these are the conditions that say the renderer is\n"
     "# resident, plus the tolerances the launch regimes have to agree inside before any of them is called a render cost.",
     "# G1-06 renderer benchmark validity knobs: the conditions that say the renderer is resident, plus the\n"
     "# tolerances the launch regimes must agree inside before any of them is called a render cost. A non-black\n"
     "# frame is not one of them, because a stage whose materials are still compiling produces one immediately."),
    (20,
     '"""Remove the cold shader caches that no run can still be using, and report what came back.\n\n    Two kinds are candidates. The render baseline\'s `latency_<run id>_<stage>` directories are named after a\n    single run, and a keyed directory whose key is not this run\'s was derived from a configuration, an input\n    manifest or a container image that nothing here answers to any more. Keying the caches is what makes them\n    correct and it is also what makes them accumulate, so the same pass that benefits collects the cost.\n\n    This run\'s own are excluded by name and anything younger than the threshold is excluded by age, which is\n    what leaves a concurrently executing run\'s cache alone.\n    """',
     '"""Remove the cold shader caches no run can still be using, keeping this run\'s own and anything recent."""'),
    (20,
     '"""The mounts a contained Kit render needs, so no step has to remember all three.\n\n    Three things are always true of a render container and were previously true of it only per call site: the\n    data tree is visible, the shader and pipeline cache lives on a host path that outlives the container, and the\n    denoiser weights are bound in. The cache is created here because an absent directory is bound as an empty one\n    and a cold compile is then paid on every launch forever, which looks like a slow renderer rather than a\n    missing mount.\n    """',
     '"""The three mounts a contained Kit render needs: the data tree, the persistent cache, and the denoiser weights."""'),

    # ---------------------------------------------------------------- 4.6 capture suite and benchmark
    (22,
     "# Capture suite knobs (section 9): hero preset, turntables, sensor mosaic, and the persistent render sweep, split across the per-GPU lanes; the hero preset never feeds scientific difference metrics.",
     "# Capture suite knobs for section 9: hero preset, turntables, sensor mosaic and the persistent render sweep,\n"
     "# split across the per-GPU lanes. The hero preset never feeds a scientific difference metric."),
    (22,
     "# Camera framing knobs: the capture camera solves its distance from the target bounding sphere and the authored field of view (distance = radius / sin(fov/2) * margin), so occupancy stays constant across every frame; margin 1.0 fits the whole bounding sphere, so nothing can crop at or above it, and the hero preset runs slightly tighter because the silhouette sits inside the sphere.",
     "# Camera framing knobs. The capture camera solves its distance from the target bounding sphere and the\n"
     "# authored field of view as radius / sin(fov/2) * margin, so occupancy stays constant across frames. Margin\n"
     "# 1.0 fits the whole sphere and cannot crop; the hero preset runs tighter because the silhouette sits inside."),
    (22,
     "# Blocked samples-per-pixel benchmark: an independent Kit process per block per device, each thermally settled before timing and each presenting the sample counts in its own Latin-square order, so a sample count is never confounded with cache or thermal state. Capture-on-play off, subframe count constant, zero-delta static steps, wait-for-complete inside the timed region, warm-up frames discarded, energy read from the device counter around each frame, and the confidence interval resampling blocks rather than consecutive frames.",
     "# Blocked samples-per-pixel benchmark: an independent Kit process per block per device, each thermally settled\n"
     "# before timing and each presenting the sample counts in its own Latin-square order, so a sample count is\n"
     "# never confounded with cache or thermal state. The interval resamples blocks rather than frames."),
    (22,
     "# Retired as a deciding metric: a peak-normalised signal-to-noise ratio divides the error by the brightest pixel\n"
     "# in the frame and averages it over a frame that is mostly empty sky, which is how 16 spp came to be reported at\n"
     "# 53 dB while carrying a four-fold error on the target. It is still computed and reported for continuity with the\n"
     "# previous revision, and this knob is now only the label on that legacy row.",
     "# Retired as a deciding metric: a peak-normalized signal-to-noise ratio divides the error by the brightest\n"
     "# pixel and averages over a frame that is mostly empty sky, which reads 53 dB while the target carries a\n"
     "# four-fold error. It is still computed for continuity, and this knob is only the label on that row."),
    (22,
     "# Capture-lane scheduling and in-scene lighting constants consumed by the generated capture script through its jobs JSON; the script itself carries no numeric defaults.",
     "# Capture-lane scheduling and in-scene lighting constants, passed to the generated capture script through its\n"
     "# jobs JSON so the script itself carries no numeric defaults."),
    (22,
     "# Subprocess containment: every child runs in its own process group with a hard deadline; on timeout the group gets SIGTERM, a grace period, then SIGKILL, partial output is saved, and the job is marked failed with retries governed here.",
     "# Subprocess containment: every child runs in its own process group with a hard deadline. On timeout the group\n"
     "# gets SIGTERM, a grace period, then SIGKILL; partial output is saved and the job is marked failed."),
    (22,
     "# Capture lane restart budget: Kit startup inside the container is occasionally flaky on this box (the render tool documents the same cold-cache startup race and retries loudly), so a crashed lane relaunches with resume enabled, skipping every frame whose checkpoint validates; the crash tail prints inline in the notebook every time.",
     "# Capture lane restart budget. Kit startup inside the container hits a cold-cache race often enough that a\n"
     "# crashed lane relaunches with resume enabled, skipping every frame whose checkpoint validates, and the\n"
     "# crash tail prints inline every time."),
    (22,
     "# Kill-and-resume drill sizing: the first pass must outlive its first frame checkpoint long enough for the watcher to SIGTERM the lane mid-job, so the drill renders several deliberately non-trivial frames and the watcher polls fast.",
     "# Kill-and-resume drill sizing: the first pass must outlive its first frame checkpoint long enough for the\n"
     "# watcher to SIGTERM the lane mid-job, so the drill renders several non-trivial frames and polls fast."),
]

if __name__ == "__main__":
    prose_edit.apply(EDITS)
