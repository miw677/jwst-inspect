"""The folder README is generated, so revision 5 has to be told to the generator.

Section 7.5.3 writes `README.md` at the folder root from a template inside the notebook, which means the file
is an output and editing it by hand is editing a build product: the next run overwrites it at step 24 of 65,
about eleven minutes in, and the edit is gone before anyone reads it. That is exactly what happened to the
first attempt at this documentation pass. So every statement the reader should find in the README goes into
the template, and the only prose maintained by hand is `digitaltwin_phase1_readme.md`, which no cell writes.

Five statements were missing from the template after the revision 5 rework. The helper list named four scripts
out of a directory that now holds the decimator, the two PDF builders and the bundle script. The GPU profile
section described a device count when the defect the rework fixed was a device *identity* -- this workstation
enumerates its two cards in opposite orders under NVML and CUDA, so a profile expressed as a count is what
allowed work to land on the administrative card. The release layout listed nine directories and not the one
the reviewer is sent to. The per-member line still implied two release-tier rows. And nothing in it said what
the current plan revision changed, which is the first thing a member returning after a week needs.
"""
from __future__ import annotations

from nbedit import Notebook

README_CELL = 'readme_text = f"""# Digital Twin Phase 1 Weeks 1 and 2'
LAYOUT_CELL = "RELEASE_LAYOUT = ["


def _the_helper_list_names_what_is_in_the_directory(nb: Notebook) -> None:
    nb.sub(
        "- `assets/` — operational helpers (`testloop.sh`, `watch_run.sh`, drill, PDF/offline builders)",
        "- `assets/` — operational helpers: `run_checks.sh` (the static gate), `testloop.sh`, `watch_run.sh`, "
        "the reproduction drill, `lod_decimate.py` (GPU vertex-clustering decimation for the level-of-detail "
        "candidates), `notebook_to_pdf.py` and `pdf/build_review_pdf.py` (the two thin-margin PDFs), "
        "`bundle_review.py` (the reviewer's slim bundle and its exclusion record), `slurm_terminal_accounting.py`, "
        "and `rework/` (one module per applied workstream, each edit exact-match asserted against the notebook)",
        cell=README_CELL,
    )


def _a_profile_names_a_card_not_a_count(nb: Notebook) -> None:
    nb.sub(
        "- `single` (default): one GPU, reproducible by any member on a standard student allocation; all principal findings come from this profile.\n"
        "- `dual`: both GPUs for lane-parallel renders and the scaling comparison; requires `DT_P1_GPU_PROFILE=dual` plus `DT_P1_DUAL_GPU_GRANT` recording who granted the second device and when.",
        "- `single` (default): one GPU, reproducible by any member on a standard student allocation; all principal findings come from this profile.\n"
        "- `dual`: both GPUs for lane-parallel renders and the scaling comparison; requires `DT_P1_GPU_PROFILE=dual` plus `DT_P1_DUAL_GPU_GRANT` recording who granted the second device and when.\n"
        "- Which card, not how many: this workstation holds two RTX PRO 6000 Blackwell cards whose two enumerations "
        "disagree — the shared Max-Q is NVML minor 0 and CUDA ordinal 1, the administrative card the reverse — so a "
        "run that selects by index selects a different card depending on which library is asking. Every workload here "
        "names its card by UUID: `run_full.sbatch` resolves `DT_P1_GPU_UUID` and exports it as `CUDA_VISIBLE_DEVICES` "
        "before the kernel starts, and the notebook asserts that Slurm's allocation, CUDA's visible set, the NVML "
        "handles telemetry samples, Warp's device by PCI bus id, DCGM's watched devices and every container step's "
        "device request all resolve to that one UUID. A mismatch fails the run rather than quietly measuring a "
        "neighbour's work.\n"
        "- The profile check compares sets, not sizes: the cards this run may use against the cards CUDA can see. "
        "Written as an inequality against the host's card count it was true on any two-card workstation, which is what "
        "let a kernel, a telemetry sampler and a per-phase memory summary each land on the wrong device while every "
        "check still passed.",
        cell=README_CELL,
    )


def _the_layout_names_where_the_reviewer_is_sent(nb: Notebook) -> None:
    nb.sub(
        '    ("releases/candidate/", "the atomically promoted run tree awaiting approval (promote.sh, only after the gate)"),',
        '    ("bundles/", "what leaves the workstation: the verified release tarball and its sha256, the reviewer\'s slim '
        "bundle (raw buffers, Nsight reports and the two notebook exports dropped, with a sidecar naming every exclusion "
        "and where those bytes still are), the findings-first review PDF, the whole executed notebook as a PDF at A4 "
        'with 8mm margins, and the terminal Slurm accounting record written after the job leaves the queue"),\n'
        '    ("releases/candidate/", "the atomically promoted run tree awaiting approval (promote.sh, only after the gate)"),',
        cell=LAYOUT_CELL,
    )


def _the_member_line_says_which_tier_it_reports_to(nb: Notebook) -> None:
    nb.sub(
        "- Every member: W1-A access checklist evidence and W2-D M1 evidence (one Slurm GPU job and one MLflow run under your own account); both stay `to_review` until provided.",
        "- Every member: W1-A access checklist evidence and W2-D M1 evidence (one Slurm GPU job and one MLflow run under "
        "your own account); both stay `to_review` until provided. Under plan revision 5 these are evidence tier: they are "
        "measured and reported on every run, and an account still being set up is reported as what it is rather than "
        "holding the technical release gate closed.",
        cell=README_CELL,
    )


def _the_readme_says_what_the_current_revision_changed(nb: Notebook) -> None:
    nb.sub(
        "## Next Steps Per Member",
        """## What Plan Revision 5 Changed

The phase 1 review of run `20260809T191423Z_full_scientific` found six defects that were not arithmetic errors but
measurements of the wrong thing, and revision 5 is the re-baseline that answers them. Each is now a mechanism in the
notebook rather than a note in a document.

- **Attribution.** Per-phase GPU memory is this job's own footprint, reported by each containerized child; the device
  total and the co-tenants' share are separate columns with a sentinel recording who else was resident. The previous
  column was a whole-device reading on a shared card, so it measured the neighbour as much as the run, and GPU-active
  seconds were summed across two devices as though time were additive.
- **The render instrument.** Convergence is judged per band, with separate tolerances for highlights and shadows,
  because a single whole-image error is dominated by whichever band has more pixels. The OptiX denoiser is a declared
  condition with an off arm, the reference is rendered in independent launches with recorded seeds, and a 256-sample
  rung scores the hero preset. A level-of-detail noise-floor pilot measures the spread of repeats of one candidate, so
  week 3's sweep knows what difference its instrument can resolve before it reports one.
- **Physics.** `PhysxSceneAPI` is authored on the scene, the device is chosen and asserted at runtime against the
  simulation manager's own answer, collider candidates are de-duplicated, the overlap ceiling is a real bar rather than
  1.0, and fidelity limits are per class. The previous run reported `cpu` with nothing in the notebook requesting it.
- **The external render path.** `jwst-gui render` starts the same governed Kit experience against the run's published
  render specification and is held to the same error policy and image gates; the exemption that used to cover the
  difference is gone.
- **The report.** Every published count is regenerated at close-out from the artifact it names, and the document lint
  reads the shipped files off disk, compares numbers as numbers, and runs last.
- **The frame.** The Horizons query is recorded with a provenance sidecar derived from the tables themselves, and the
  lighting attitude is a declared synthetic pitch and roll composed with the measured observatory-to-stage rotation
  rather than an implied identity.

Week 3 inherits the entry conditions those mechanisms create: the level-of-detail sweep waits on the noise-floor pilot,
the metrics pipeline's memory column is wired to the per-child measurement, and the scale study needs off-plane
landmarks before it may claim a per-axis result.

## Next Steps Per Member""",
        cell=README_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_helper_list_names_what_is_in_the_directory(nb)
    _a_profile_names_a_card_not_a_count(nb)
    _the_layout_names_where_the_reviewer_is_sent(nb)
    _the_member_line_says_which_tier_it_reports_to(nb)
    _the_readme_says_what_the_current_revision_changed(nb)
