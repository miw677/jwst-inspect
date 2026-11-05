#!/usr/bin/env python3
"""Publish plan revision 5 from revision 4, re-baselined on the phase 1 full scientific review.

A plan revision is an immutable file plus a change-control record that names its hash, so publishing one is a
script rather than an edit: the same input produces the same bytes, every substitution has to match exactly
once, and the record is written from the file that was actually created. Revision 4 is read and never touched.

Six things move, and each is a place where the review found the plan telling week 3 to do something the phase 1
evidence no longer supports:

  1. The G1-17 render harness is told to run a noise-floor pilot before it spends sweep hours, because the
     phase 1 sample-count study did not resolve its own reference and a fidelity-versus-compute curve measured
     on an unresolved instrument is a curve of the instrument.
  2. The same lane's fidelity-versus-compute conclusion gains an entry condition rather than only a deadline.
  3. The G1-17 metrics pipeline's peak-GPU-memory column is marked as depending on the resource-attribution
     fix, because a column that reports the whole device reports the co-tenant for every candidate equally.
  4. G1-20 gains an explicit physics device decision: not a requirement to use the GPU, a requirement to choose.
  5. The G1-02 scale work gains off-plane, independently sourced landmarks as the precondition for any
     anisotropic claim, which is the one scale action the review left standing.
  6. Member onboarding evidence is re-tiered to evidence_only, because a technical release cannot be gated on
     six people's account setup and phase 1 already holds that gap open with an owner and a date.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

PLANS = Path("/data/groups/digital_twin/plans")
REV4 = PLANS / "digital_twin_plan_rev4.md"
REV5 = PLANS / "digital_twin_plan_rev5.md"
RECORD = PLANS / "plan_revision.json"
AUTHORISER = "apmc5"

REVISION_5_NOTE = (
    " Revision 5 re-baselines on the phase 1 weeks 1-2 full scientific review dated 2026-08-09, which validated "
    "the measurement layer and found the reporting and attribution layers wanting: the G1-17 render harness now "
    "runs a noise-floor pilot before it commits sweep hours and its fidelity-versus-compute conclusion has an "
    "entry condition rather than only a date; the G1-17 metrics pipeline's peak-GPU-memory column is gated on "
    "per-child resource attribution, because a whole-device figure records the co-tenant equally for every "
    "candidate; G1-20 requires the physics device to be an explicit asserted decision rather than an inherited "
    "default, with de-duplicated collider candidates and class-specific fidelity limits; the G1-02 scale work "
    "requires off-plane, independently sourced landmarks before any anisotropic claim; and member onboarding "
    "evidence moves to the evidence-only tier, since a technical release cannot be gated on account setup."
)

EDITS: list[tuple[str, str]] = [
    # ---------------------------------------------------------------- the revision's own header
    ("and physics reconstruction enters the baseline as G1-20.",
     "and physics reconstruction enters the baseline as G1-20." + REVISION_5_NOTE),

    # ---------------------------------------------------------------- G1-17, the entry condition
    ("- **G1-17 LOD fidelity study (new, baseline):** the proposal's RQ1 experiment, run in weeks 3-5: two to "
     "three LOD candidates by quadric-edge-collapse decimation preserving UVs, rendered at a fixed "
     "configuration, producing the fidelity-versus-compute curve that picks the working LOD for downstream "
     "consumers while the non-negotiable structures (18 segments, secondary struts, 5 layers) stay individually "
     "labeled at every LOD.",
     "- **G1-17 LOD fidelity study (baseline, entry-gated in revision 5):** the proposal's RQ1 experiment, run "
     "in weeks 3-5: two to three LOD candidates by quadric-edge-collapse decimation preserving UVs, rendered at "
     "a fixed configuration, producing the fidelity-versus-compute curve that picks the working LOD for "
     "downstream consumers while the non-negotiable structures (18 segments, secondary struts, 5 layers) stay "
     "individually labeled at every LOD. Candidate generation and harness construction start on schedule; the "
     "sweep and the curve do not start until the render instrument's resolution is known, which is either the "
     "phase 1 convergence redesign passing or a noise-floor pilot showing that the difference between two LODs "
     "at the working sample count exceeds the measured within-condition repeat noise, with that noise floor "
     "published as the instrument's resolution. A curve measured below its instrument's noise floor is a "
     "picture of the instrument."),

    # ---------------------------------------------------------------- the week 3 lane text
    ("  - **Seema (G1-17, G1-06):** build the LOD metrics pipeline (triangle and vertex counts, render time, "
     "peak GPU memory, per-camera image deltas into parquet); freeze contract v1 after the review round "
     "[quantitative validation; data governance].",
     "  - **Seema (G1-17, G1-06):** build the LOD metrics pipeline (triangle and vertex counts, render time, "
     "peak GPU memory, per-camera image deltas into parquet); freeze contract v1 after the review round "
     "[quantitative validation; data governance]. The peak-GPU-memory column may only be wired to a per-child, "
     "job-scoped measurement reported by the containerized render step itself. On a shared card a whole-device "
     "figure records whatever else is resident, which is the same number for every candidate and is not a "
     "property of the candidate; the memory axis of the curve is worthless until this column is job-scoped, so "
     "the sidecar schema carries the corrected fields from the outset rather than being migrated later."),

    ("  - **Sarthak (G1-17, G1-06):** run the LOD render harness at the fixed configuration (1024x1024, 64 spp, "
     "path-traced; knobs) across candidates and fixed cameras; scaffold the render-validate stage with the "
     "sidecar schema [quantitative validation; data governance].",
     "  - **Sarthak (G1-17, G1-06):** build the LOD render harness at the fixed configuration (1024x1024, 64 "
     "spp, path-traced; knobs) across candidates and fixed cameras, and run the noise-floor pilot on it first: "
     "the same candidate rendered twice under identical settings gives the within-condition noise, and the "
     "difference between two candidates has to clear it before any sweep hours are committed. The sample count "
     "is a knob and 64 is where the harness starts, not where it is fixed: phase 1 measured a masked "
     "log-luminance error falling as roughly the minus-first-fifth power of samples rather than the minus-half "
     "power independent sampling gives, so the count that resolves an LOD difference is a measurement this lane "
     "makes rather than a preset it inherits. Scaffold the render-validate stage with the sidecar schema "
     "[quantitative validation; data governance]."),

    ("  - **G1-17 LOD study.** Hypothesis: beyond a mid-tier LOD, added geometric detail does not measurably "
     "change fixed-camera validation renders (SSIM and mean absolute pixel difference and embedding-RMSE below "
     "knob thresholds against the highest-detail reference) while render time and GPU memory drop materially. "
     "Deciding metric: the fidelity-versus-compute curve.",
     "  - **G1-17 LOD study.** Hypothesis: beyond a mid-tier LOD, added geometric detail does not measurably "
     "change fixed-camera validation renders (SSIM and mean absolute pixel difference and embedding-RMSE below "
     "knob thresholds against the highest-detail reference) while render time and GPU memory drop materially. "
     "Deciding metric: the fidelity-versus-compute curve, admissible only once the instrument's resolution is "
     "published beside it. \"No measurable change\" is a claim about the instrument as much as about the "
     "geometry, so a null result is reportable only against a stated noise floor; below that floor the "
     "experiment has not run."),

    ("- **Feeds:** the curve shape drives the working-LOD decision DP-G1-A in week 5; exposure results set the "
     "render preset defaults for G1-14 and Group 2's exposure randomization ranges.",
     "- **Feeds:** the curve shape drives the working-LOD decision DP-G1-A in week 5, and does so only if it "
     "cleared its entry condition; exposure results set the render preset defaults for G1-14 and Group 2's "
     "exposure randomization ranges, with the sample count in those presets carried from the measured "
     "convergence rather than from the value the harness was built at."),

    # ---------------------------------------------------------------- G1-20, the device is a decision
    ("- **G1-20 physics reconstruction enters the baseline.** UsdPhysics collision approximations per component "
     "class, mass properties cited to stored references, and a zero-gravity load-and-step smoke in Isaac Sim "
     "headless, validated by the `Usd:Physics` rule category; windows and bars in sections 5 and 7.",
     "- **G1-20 physics reconstruction enters the baseline.** UsdPhysics collision approximations per component "
     "class, mass properties cited to stored references, and a zero-gravity load-and-step smoke in Isaac Sim "
     "headless, validated by the `Usd:Physics` rule category; windows and bars in sections 5 and 7. Revision 5 "
     "adds that the simulation device is a decision this group makes and records, not one it inherits: the "
     "scene authors `PhysxSceneAPI`, the device is set deliberately, the runtime device is asserted against the "
     "request, and the rationale is written down. Nothing here requires GPU dynamics; a scene of this size on "
     "the processor is a defensible answer. What is not defensible is not knowing which one ran."),

    ("  - **Michal with Swapnil (G1-20):** author the UsdPhysics overlay: knob-selected collision approximations "
     "per component class, `MassAPI` with the cited observatory mass and the distribution method documented, "
     "validated by the `Usd:Physics` rule category [feature engineering; simulation parametrization].",
     "  - **Michal with Swapnil (G1-20):** author the UsdPhysics overlay: knob-selected collision approximations "
     "per component class, `MassAPI` with the cited observatory mass and the distribution method documented, "
     "validated by the `Usd:Physics` rule category [feature engineering; simulation parametrization]. Author "
     "`PhysxSceneAPI` in the same pass and record the device decision with it. Selectable collider candidates "
     "are de-duplicated before they are compared, since two levels whose distance arrays are bit-identical are "
     "one level under two names and recommending either over the other measures nothing; and the fidelity limit "
     "is per component class rather than one scalar, because a tolerance that a mirror segment passes trivially "
     "is one a sunshield membrane cannot fail."),

    # ---------------------------------------------------------------- G1-02 scale, off-plane landmarks
    ("  - **Seema (G1-02 support, G1-06):** run the scale and frames validation notebook (measured prim extents "
     "against published JWST dimensions, 6.5 m primary, with citations); dry-run the full gate on the candidate "
     "[quantitative validation; data modeling].",
     "  - **Seema (G1-02 support, G1-06):** run the scale and frames validation notebook (measured prim extents "
     "against published JWST dimensions, 6.5 m primary, with citations); dry-run the full gate on the candidate "
     "[quantitative validation; data modeling]. Add off-plane, independently sourced landmarks before the "
     "notebook is asked for any per-axis conclusion. Phase 1's landmark set lies close to one plane, which "
     "leaves one axis carrying about a hundredth of the leverage of the others and one landmark family holding "
     "a single member, so a leave-one-family-out interval there is a single-landmark fit. The isotropy test can "
     "return a small p-value on that population and still not license an anisotropic claim, and phase 1 "
     "correctly declined to make one; adding leverage off the plane is what turns declining into deciding."),

    # ---------------------------------------------------------------- the member evidence tier
    ("  - [ ] Every member has SSH, JupyterHub, a Slurm GPU job, and an MLflow run working, or a dated blocker "
     "in front of Arthur; members provide their own evidence and the release run scores the row from live "
     "accounting on each rerun.",
     "  - [ ] Every member has SSH, JupyterHub, a Slurm GPU job, and an MLflow run working, or a dated blocker "
     "in front of Arthur; members provide their own evidence and the release run scores the row from live "
     "accounting on each rerun. Revision 5 tiers this row as evidence rather than as release acceptance: it "
     "measures whether six people have finished setting up their accounts, which is a real management item with "
     "an owner and a date and is not a property of the asset a release publishes. It is scored on every run, it "
     "is reported openly when it is short, and it does not hold a technical gate closed."),

    ("  - [ ] M1 exit: every member ran a Slurm GPU job and logged an MLflow run; the decision log exists with "
     "entries.",
     "  - [ ] M1 exit: every member ran a Slurm GPU job and logged an MLflow run; the decision log exists with "
     "entries. As with the week 1 access row, revision 5 tiers the per-member half of this as evidence rather "
     "than as release acceptance; the decision log's existence stays a release row, because it is an artifact "
     "the run produces."),
]


def main() -> None:
    source = REV4.read_text()
    text = source
    for old, new in EDITS:
        count = text.count(old)
        assert count == 1, f"the revision 4 text to replace appears {count} time(s), need exactly 1:\n  {old[:160]}..."
        text = text.replace(old, new)
    assert text != source, "revision 5 is byte-identical to revision 4"

    text = text.replace("Group 1 execution master, revision 4, dated 2026-08-06,",
                        f"Group 1 execution master, revision 5, dated {dt.date.today():%Y-%m-%d},", 1)

    REV5.write_text(text)
    REV5.chmod(0o444)
    digest = hashlib.sha256(REV5.read_bytes()).hexdigest()

    previous = json.loads(RECORD.read_text())
    assert previous["revision"] == 4, f"the change-control record is at revision {previous['revision']}, not the 4 this supersedes"
    assert hashlib.sha256(REV4.read_bytes()).hexdigest() == previous["sha256"], \
        "revision 4 on disk does not hash to what the change-control record says it does, so the baseline this revision is built from is not the ratified one"

    git = subprocess.run(["git", "-C", str(PLANS.parent), "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(PLANS.parent), "status", "--porcelain"], capture_output=True, text=True)
    record = {
        "revision": 5,
        "path": str(REV5),
        "sha256": digest,
        "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git.stdout.strip() or "not_a_git_worktree",
        "git_worktree_state": "clean" if git.returncode == 0 and not dirty.stdout.strip() else "dirty",
        "supersedes": {"revision": previous["revision"], "sha256": previous["sha256"]},
        "change": ("re-baseline on the phase 1 weeks 1-2 full scientific review of 2026-08-09: the G1-17 sweep and "
                   "curve gain a noise-floor entry condition and lose the inherited sample-count preset, the G1-17 "
                   "peak-GPU-memory column is gated on per-child resource attribution, G1-20 requires an explicit "
                   "asserted physics device decision with de-duplicated collider candidates and class-specific "
                   "fidelity limits, G1-02 scale requires off-plane independently sourced landmarks before any "
                   "anisotropic claim, and member onboarding evidence is tiered evidence_only"),
        "authoriser": AUTHORISER,
    }
    RECORD.chmod(0o644)
    RECORD.write_text(json.dumps(record, indent=2) + "\n")
    RECORD.chmod(0o444)

    print(f"{REV5.name} written: {len(text):,} characters, {len(REV5.read_bytes()):,} bytes, sha256 {digest}")
    print(f"{RECORD.name} rewritten: revision 5 superseding {previous['sha256'][:16]}, frozen {record['frozen_utc']}")


if __name__ == "__main__":
    main()
