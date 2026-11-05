"""The run executes against plan revision 5, and account setup stops holding a technical gate closed.

Revision 5 is the re-baseline the phase 1 review asked for: the G1-17 sweep gains a noise-floor entry
condition, the peak-memory column is gated on per-child attribution, the physics device becomes a recorded
decision, the scale study needs off-plane landmarks, and member onboarding evidence moves off the release tier.
The notebook's side of that is small, because the plan is read rather than restated: one knob names the
revision, and the change-control record beside the published file supplies the hash the run verifies against,
so bumping the number is the whole of the baseline change.

The tier move is the substantive part. W1-A asks whether six people have SSH, JupyterHub, a Slurm job and an
MLflow run; W2-D asks the same of the milestone. Both are real management items with an owner and a date, and
neither is a property of the asset a release publishes: the run can author a valid, validated, physically
grounded stage while a member is still waiting on an account, and the previous tiering meant that person's
account held the release gate closed. Evidence tier keeps both rows measured on every run and reported when
they are short, and stops them standing in for a technical result. This is the tiering the notebook already
applies to admin-recorded reviews and schema definitions, so the rows move into a category that exists rather
than into an exception written for them.
"""
from __future__ import annotations

from nbedit import Notebook

KNOB_CELL = 'PLAN_REVISION = knob("PLAN_REVISION"'
ACCEPTANCE_CELL = '{"id": "W1-A", "tier":'
CHECKLIST_CELL = "- [ ] W1-A Access checklist per member"


def _the_run_names_revision_five(nb: Notebook) -> None:
    nb.sub(
        'PLAN_REVISION = knob("PLAN_REVISION", 4, int, units="revision", source_note="frozen Group 1 plan revision this run executes against")',
        'PLAN_REVISION = knob("PLAN_REVISION", 5, int, units="revision", source_note="frozen Group 1 plan revision this run executes against. Revision 5 re-baselines week 3 on this phase\'s findings: the level-of-detail sweep may not start before the noise-floor pilot publishes the render instrument\'s resolution, the peak-memory column of the metrics pipeline is gated on per-child attribution, the physics device is a recorded decision rather than an inherited default, the scale study needs off-plane landmarks before any per-axis claim, and member onboarding evidence is tiered as evidence. The expected hash is not read from here; it comes from the change-control record beside the published file, so this knob selects a baseline and cannot invent one")',
        cell=KNOB_CELL,
    )


def _account_setup_is_evidence_not_a_release_bar(nb: Notebook) -> None:
    nb.sub(
        '{"id": "W1-A", "tier": "release", "criterion": "access checklist per member (SSH, JupyterHub, Slurm GPU job, MLflow run)"',
        '{"id": "W1-A", "tier": "evidence_only", "criterion": "access checklist per member (SSH, JupyterHub, Slurm GPU job, MLflow run); tiered as evidence under plan revision 5 because it measures whether six people finished setting up their accounts, which is an owned and dated management item and not a property of the asset a release publishes"',
        cell=ACCEPTANCE_CELL,
    )
    nb.sub(
        '{"id": "W2-D", "tier": "release", "criterion": "M1 evidence: Slurm GPU job and MLflow run per member, decision log live"',
        '{"id": "W2-D", "tier": "evidence_only", "criterion": "M1 evidence: Slurm GPU job and MLflow run per member, decision log live; tiered as evidence under plan revision 5 for the same reason as W1-A, the per-member half being account setup. The decision log half is an artifact this run produces and is scored in the measurement below rather than dropped"',
        cell=ACCEPTANCE_CELL,
    )


def _the_checklist_says_which_tier_it_reports_to(nb: Notebook) -> None:
    nb.sub(
        "- [ ] W1-A Access checklist per member (owner Arthur; members provide their own evidence)",
        "- [ ] W1-A Access checklist per member (owner Arthur; members provide their own evidence; evidence tier under plan revision 5, so a missing account is reported rather than holding the release gate closed)",
        cell=CHECKLIST_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_run_names_revision_five(nb)
    _account_setup_is_evidence_not_a_release_bar(nb)
    _the_checklist_says_which_tier_it_reports_to(nb)
