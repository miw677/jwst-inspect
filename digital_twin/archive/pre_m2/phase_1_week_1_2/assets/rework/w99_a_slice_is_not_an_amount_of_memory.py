"""The run asks for the memory it measured, and the site says how many slices that is today.

At 2026-08-10T18:50Z the shared card was republished from 16 slices to 32. Nothing about the hardware changed
and nothing in this repository changed, but every `--gres=shard:user:8` in it went from meaning 45.8 GiB to
meaning 23.4 GiB, and went from sitting at the site per-job ceiling to sitting at twice it. A member submitting
that string now has it clamped to four slices at submit, silently, and finds out when a render cannot allocate
its textures. That is the same failure `w95` chased through the deployment path, arriving this time through the
site rather than through a second copy of the flags.

The defect is that a slice count was written down as though it were an amount of memory. It is not: it is a
fraction of a card whose size is a site knob, and a run that names the fraction inherits whatever the site
decides the fraction is worth. So the run names the memory instead, and the slice count is derived from
`GPU_SHARD_BUDGET_MIB` at preflight. A future re-slicing then changes how many slices this run asks for and
leaves what it holds alone, which is the invariant that matters.

The amount itself was wrong too, and in the expensive direction. `TEAM_SHARDS` justified eight slices against
"a measured 27.1 GiB peak", but that reading is device-scoped: it is what the card held, including the desktop
session and whatever else was resident, and it is the same conflation the per-phase accounting separated into
job, device and co-tenant columns a revision later. The job-scoped evidence from the last complete full run is
that the largest governed Kit launch peaked at 7735 MiB and the sweep at 6256 MiB. The run has been reserving
45.8 GiB to use under 8, on a card three other members are on.

Above the site ceiling the run needs a grant, recorded the way the second GPU is: not because the scheduler
will refuse it here, since the owner's uid is in the submit filter's admin list and is exempt from the clamp,
but because an allocation nobody has to justify is how the 27.1 GiB figure survived four months without anyone
reading it. The default stays under the ceiling so the artifact a member reproduces needs no privilege at all.
"""
from __future__ import annotations

from nbedit import Notebook

KNOB_CELL = 'GPU_SHARD_ENV = knob("GPU_SHARD_ENV"'
PREFLIGHT_CELL = "# Profile preflight: the single profile is the member-reproducible default"

OLD_TEAM_SHARDS = (
    'TEAM_SHARDS = knob("TEAM_SHARDS", 8, int, units="slices", valid="at or below the site per-job ceiling", '
    'source_note="slices of the shared team card this run holds; eight of sixteen budgets 45.8 GiB against a '
    'measured 27.1 GiB peak, and leaves half the card for the rest of the team")\n'
)

NEW_TEAM_SHARDS = (
    "# The site file is read here rather than at the preflight below because the slice count is derived from it,\n"
    "# and a derived knob has to be derived before the registry freezes or it is not part of the configuration.\n"
    "_shard_site = dict(line.split(\"=\", 1) for line in GPU_SHARD_ENV.read_text().splitlines()\n"
    "                   if \"=\" in line and not line.lstrip().startswith(\"#\")) if GPU_SHARD_ENV.exists() else {}\n"
    "_slice_mib = int(_shard_site.get(\"GPU_SHARD_BUDGET_MIB\", 0))\n"
    'RUN_GPU_MEM_MEASURED_MIB = knob("RUN_GPU_MEM_MEASURED_MIB", 7735, int, units="MiB", '
    'source_note="the largest GPU memory this run has been measured to hold, process-scoped: the cold launch of '
    'scene_check_model_a in run 20260809T191423Z, against 7675 for material_check and 6256 for the widest sweep '
    'setting. It is process-scoped on purpose. The 27.1 GiB this allocation was sized from until this revision '
    'was a device reading, which on this workstation includes the desktop session and every co-tenant, and the '
    'per-phase accounting has reported job, device and co-tenant separately since it was written down")\n'
    'GPU_MEM_HEADROOM = knob("GPU_MEM_HEADROOM", 1.5, float, units="multiple of the measured peak", '
    'source_note="how much more than the largest measured launch the run asks for. A launch that path-traces a '
    'scene it has not rendered before is not bounded by the one it has, and the cost of asking for half a slice '
    'too little is a render that cannot allocate its textures an hour in")\n'
    'RUN_GPU_MEM_MIB = knob("RUN_GPU_MEM_MIB", round(RUN_GPU_MEM_MEASURED_MIB * GPU_MEM_HEADROOM), '
    'int, units="MiB", source_note="GPU memory this run asks the site for. This is the number the allocation '
    'means; the slice count below is only how many of today\'s slices add up to it")\n'
    "# Slices are a fraction of a card, not an amount of memory: the site republished the same card from 16\n"
    "# slices to 32 on 2026-08-10 and every slice count written down anywhere came to mean half what it had.\n"
    "# Deriving the count here is what makes the next re-slicing change the request rather than the run.\n"
    'TEAM_SHARDS = knob("TEAM_SHARDS", -(-RUN_GPU_MEM_MIB // _slice_mib) if _slice_mib else 0, int, units="slices", '
    'valid="at or below the site per-job ceiling unless a grant is recorded", '
    'source_note="slices of the shared team card this run holds, derived from RUN_GPU_MEM_MIB and the site\'s '
    'per-slice budget rather than chosen. Written down as a number it silently changes meaning whenever the '
    'card is republished, which is exactly what happened to the eight this used to be")\n'
    'SHARD_CEILING_GRANT = knob("SHARD_CEILING_GRANT", "", '
    'source_note="who granted an allocation above the site per-job ceiling, when, and under which qos. Required '
    'to be non-empty only when the derived slice count exceeds the ceiling, and recorded for the same reason the '
    'second GPU is: the owner\'s uid is exempt from the submit filter\'s clamp, so nothing outside this run would '
    'ever ask why it holds more of a shared card than the site publishes to a member")\n'
)

OLD_STEP_QOS = (
    'SLURM_STEP_QOS = knob("SLURM_STEP_QOS", "normal", source_note="quality of service for standalone steps; '
    'team slices need no elevated qos, which is what lets a member reproduce this run unchanged")\n'
)

NEW_STEP_QOS = (
    'SLURM_STEP_QOS = knob("SLURM_STEP_QOS", "normal" if not SHARD_CEILING_GRANT.strip() else "admin", '
    'source_note="quality of service for standalone steps. Ordinary qos carries the site per-job ceiling and is '
    'what lets a member reproduce this run unchanged, so it is the default and the grant is what moves off it: '
    'the normal qos denies a request above the ceiling outright rather than clamping it, so a granted allocation '
    'that kept this at normal would be rejected at submit with the grant sitting unused in the record")\n'
)

OLD_CEILING = (
    "assert 0 < TEAM_SHARDS < GPU_SHARD_COUNT, f\"TEAM_SHARDS {TEAM_SHARDS} must sit strictly between zero and "
    "the site slice count {GPU_SHARD_COUNT}; requesting every slice takes the shared team card whole\"\n"
    "# The ceiling is enforced by clamping at submit, not by rejection, so a request above it becomes a smaller\n"
    "# allocation than the run was configured for and the shortfall surfaces later as an out-of-memory render.\n"
    "assert TEAM_SHARDS <= GPU_SHARD_MAX_PER_JOB, f\"TEAM_SHARDS {TEAM_SHARDS} is above the site ceiling of "
    "{GPU_SHARD_MAX_PER_JOB} slice(s) per job; the scheduler would clamp the request and the run would hold less "
    "memory than it was configured for\"\n"
)

NEW_CEILING = (
    "assert _slice_mib > 0, (\n"
    "    f\"{GPU_SHARD_ENV} publishes no GPU_SHARD_BUDGET_MIB, so a slice is an unknown amount of memory and the \"\n"
    "    \"allocation this run derived from it means nothing\")\n"
    "assert 0 < TEAM_SHARDS < GPU_SHARD_COUNT, f\"TEAM_SHARDS {TEAM_SHARDS} must sit strictly between zero and "
    "the site slice count {GPU_SHARD_COUNT}; requesting every slice takes the shared team card whole\"\n"
    "# Above the ceiling the scheduler's two answers are both bad and neither is loud: the submit filter clamps\n"
    "# an ordinary member's request to the ceiling, and the ordinary qos denies it outright. The owner's uid is\n"
    "# exempt from the clamp, which is why this is checked here rather than left to the scheduler to catch.\n"
    "assert TEAM_SHARDS <= GPU_SHARD_MAX_PER_JOB or SHARD_CEILING_GRANT.strip(), (\n"
    "    f\"this run asks for {RUN_GPU_MEM_MIB} MiB, which is {TEAM_SHARDS} of the site's {GPU_SHARD_BUDGET_MIB} MiB \"\n"
    "    f\"slice(s), above the ceiling of {GPU_SHARD_MAX_PER_JOB} per job. Either ask for \"\n"
    "    f\"{GPU_SHARD_MAX_PER_JOB * GPU_SHARD_BUDGET_MIB} MiB or less, which is above the {RUN_GPU_MEM_MEASURED_MIB} MiB \"\n"
    "    f\"this run has been measured to hold, or record who granted the larger allocation in \"\n"
    "    \"DT_P1_SHARD_CEILING_GRANT\")\n"
    "if TEAM_SHARDS > GPU_SHARD_MAX_PER_JOB:\n"
    "    print(f\"allocation above the site ceiling of {GPU_SHARD_MAX_PER_JOB} slice(s) on a recorded grant: \"\n"
    "          f\"{SHARD_CEILING_GRANT}. The default configuration asks for \"\n"
    "          f\"{-(-int(round(RUN_GPU_MEM_MEASURED_MIB * GPU_MEM_HEADROOM)) // GPU_SHARD_BUDGET_MIB)} slice(s), which \"\n"
    "          \"needs no grant, and this run's own job-scoped peak is the evidence for whether that is enough\")\n"
)

OLD_ALLOC_PRINT = (
    'print(f"allocation shape: {\'step of parent allocation \' + SLURM_PARENT_JOB if SLURM_PARENT_JOB else '
    "'standalone steps requesting ' + STANDALONE_GRES}; {GPU_PROFILE} profile over {len(_gpus)} visible device(s), "
    'team card held at {TEAM_SHARDS} of {GPU_SHARD_COUNT} slice(s), ceiling {GPU_SHARD_MAX_PER_JOB}, '
    '{TEAM_SHARDS * GPU_SHARD_BUDGET_MIB / 1024:.1f} GiB budgeted")\n'
)

NEW_ALLOC_PRINT = (
    'print(f"allocation shape: {\'step of parent allocation \' + SLURM_PARENT_JOB if SLURM_PARENT_JOB else '
    "'standalone steps requesting ' + STANDALONE_GRES}; {GPU_PROFILE} profile over {len(_gpus)} visible device(s), "
    'team card held at {TEAM_SHARDS} of {GPU_SHARD_COUNT} slice(s), ceiling {GPU_SHARD_MAX_PER_JOB}, '
    '{TEAM_SHARDS * GPU_SHARD_BUDGET_MIB / 1024:.1f} GiB budgeted for a {RUN_GPU_MEM_MIB / 1024:.1f} GiB request '
    'against a {RUN_GPU_MEM_MEASURED_MIB / 1024:.1f} GiB measured peak")\n'
)

OLD_SITE_READ = (
    "assert GPU_SHARD_ENV.exists(), f\"site slice definition missing at {GPU_SHARD_ENV}; the run cannot prove it "
    "left team capacity free\"\n"
    '_shard_site = dict(line.split("=", 1) for line in GPU_SHARD_ENV.read_text().splitlines() if "=" in line and not line.startswith("#"))\n'
)

NEW_SITE_READ = (
    "assert GPU_SHARD_ENV.exists(), f\"site slice definition missing at {GPU_SHARD_ENV}; the run cannot prove it "
    "left team capacity free\"\n"
    "# Parsed in the registry above, because the slice count is derived from it and had to be derived before the\n"
    "# freeze. Re-read here it would be a second reading of a file that can change between the two.\n"
)


def _the_run_names_the_memory_and_derives_the_slices(nb: Notebook) -> None:
    nb.sub(OLD_TEAM_SHARDS, NEW_TEAM_SHARDS, cell=KNOB_CELL)
    nb.sub(OLD_STEP_QOS, NEW_STEP_QOS, cell=KNOB_CELL)


def _the_preflight_checks_the_amount_rather_than_the_count(nb: Notebook) -> None:
    nb.sub(OLD_SITE_READ, NEW_SITE_READ, cell=PREFLIGHT_CELL)
    nb.sub(OLD_CEILING, NEW_CEILING, cell=PREFLIGHT_CELL)
    nb.sub(OLD_ALLOC_PRINT, NEW_ALLOC_PRINT, cell=PREFLIGHT_CELL)


def _the_allocation_record_carries_what_was_asked_for_and_why(nb: Notebook) -> None:
    """The provenance record holds the slice count; a reader a month from now needs the memory and the grant too.

    This is the record that would have shown the 27.1 GiB claim was device-scoped, had it carried the number the
    allocation was sized from beside the number the run actually held.
    """
    nb.sub(
        '    "team_shards_requested": TEAM_SHARDS, "site_shard_count": GPU_SHARD_COUNT, "standalone_gres": STANDALONE_GRES,\n',
        '    "team_shards_requested": TEAM_SHARDS, "site_shard_count": GPU_SHARD_COUNT, "standalone_gres": STANDALONE_GRES,\n'
        '    "gpu_mem_requested_mib": RUN_GPU_MEM_MIB, "gpu_mem_measured_mib": RUN_GPU_MEM_MEASURED_MIB,\n'
        '    "site_slice_budget_mib": GPU_SHARD_BUDGET_MIB, "site_shard_ceiling": GPU_SHARD_MAX_PER_JOB,\n'
        '    "shard_ceiling_grant": SHARD_CEILING_GRANT, "step_qos": SLURM_STEP_QOS,\n',
    )


def apply(nb: Notebook) -> None:
    _the_run_names_the_memory_and_derives_the_slices(nb)
    _the_preflight_checks_the_amount_rather_than_the_count(nb)
    _the_allocation_record_carries_what_was_asked_for_and_why(nb)
