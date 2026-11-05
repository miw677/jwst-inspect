#!/usr/bin/env python3
"""W24: the run asks for slices of the shared team card, not the administrative card.

Three things were wrong with the allocation knobs, and all three only show up when someone else wants the box:

  - The single profile requested `gpu:admin:1`, a whole 600 W card held exclusively for the length of the run.
    Nothing in the run needs a whole card: the last full run peaked at 27.1 GiB of the 95 GiB, and eight of the
    sixteen team slices budget 45.8 GiB.
  - The dual profile's extra slices were requested as `shard:{n}`, untyped. gres.conf types the shards precisely
    so an untyped request cannot silently land on the administrative card, and the submit plugin only adds the
    type for members, not for an admin request that already spells out a type for the whole-card half.
  - `SLURM_STEP_QOS` defaulted to `admin` because the administrative card is reachable only under it. A request
    for team slices needs no elevated QoS, and a member reproducing the run does not have one.

Per gres.conf the user-typed shards are /dev/nvidia0, which is the Max-Q at PCI F1:00.0, CUDA index 1; the
administrative card is CUDA index 0. So the default configuration now stays off the administrative card
entirely, and the preflight checks the request against the site's per-job ceiling rather than only against the
slice count, because exceeding the ceiling is the failure a member actually hits (submission clamps it silently).
"""
KNOBS_OLD = '''# Allocation shape. Inside a Slurm allocation every GPU step overlaps the parent's already-held resources: a step that requests a generic resource the parent never held cannot be scheduled, which is exactly how the previous run's inner steps and its allocation disagreed. Outside an allocation the notebook requests its own, and the shared team card is only ever taken in slices, never whole.
SLURM_PARENT_JOB = knob("SLURM_PARENT_JOB", os.environ.get("SLURM_JOB_ID", ""), source_note="parent allocation id when the notebook runs inside sbatch; empty means interactive and steps request their own resources")
GPU_SHARD_ENV = knob("GPU_SHARD_ENV", Path("/etc/jwst/gpu-shard.env"), Path, source_note="site definition of how many slices the shared team card is published as")
TEAM_SHARDS = knob("TEAM_SHARDS", moded(2, 1), int, units="slices", valid="strictly below the site slice count", source_note="slices requested on the shared team card; the exclusive administrative card carries the benchmark and the team card is only ever partially taken")
SLURM_STEP_PARTITION = knob("SLURM_STEP_PARTITION", "interactive", source_note="partition used only when the notebook is not already inside an allocation")
SLURM_STEP_QOS = knob("SLURM_STEP_QOS", "admin", source_note="quality of service for standalone steps; the administrative card is reachable only under this qos")
STANDALONE_GRES = knob("STANDALONE_GRES", f"gpu:admin:1,shard:{TEAM_SHARDS}" if GPU_PROFILE == "dual" else "gpu:admin:1", source_note="generic resources a standalone step requests: the exclusive administrative card, plus team-card slices only in the dual profile")'''

KNOBS_NEW = '''# Allocation shape. Inside a Slurm allocation every GPU step overlaps the parent's already-held resources: a step that requests a generic resource the parent never held cannot be scheduled, which is exactly how the previous run's inner steps and its allocation disagreed. Outside an allocation the notebook requests its own, and it requests slices of the shared team card rather than a card held whole: the run's measured peak is 27.1 GiB, so a whole 95 GiB card would be idle capacity nobody else could reach for the length of the run.
SLURM_PARENT_JOB = knob("SLURM_PARENT_JOB", os.environ.get("SLURM_JOB_ID", ""), source_note="parent allocation id when the notebook runs inside sbatch; empty means interactive and steps request their own resources")
GPU_SHARD_ENV = knob("GPU_SHARD_ENV", Path("/etc/jwst/gpu-shard.env"), Path, source_note="site definition of how many slices the shared team card is published as, and how many one job may hold")
TEAM_SHARDS = knob("TEAM_SHARDS", 8, int, units="slices", valid="at or below the site per-job ceiling", source_note="slices of the shared team card this run holds; eight of sixteen budgets 45.8 GiB against a measured 27.1 GiB peak, and leaves half the card for the rest of the team")
SLURM_STEP_PARTITION = knob("SLURM_STEP_PARTITION", "batch", source_note="partition used only when the notebook is not already inside an allocation; batch queues behind other work rather than pre-empting it")
SLURM_STEP_QOS = knob("SLURM_STEP_QOS", "normal", source_note="quality of service for standalone steps; team slices need no elevated qos, which is what lets a member reproduce this run unchanged")
STANDALONE_GRES = knob("STANDALONE_GRES", (f"gpu:admin:1,shard:user:{TEAM_SHARDS}" if GPU_PROFILE == "dual" else f"shard:user:{TEAM_SHARDS}"), source_note="generic resources a standalone step requests. The shards are typed: gres.conf types them so an untyped request cannot land on the administrative card, which is the card the dual profile takes whole and the single profile never touches")'''

PREFLIGHT_OLD = '''# The shared team card is never taken whole: the site publishes it in slices and this run stays strictly below that count so members keep capacity while the run holds the exclusive card.
assert GPU_SHARD_ENV.exists(), f"site slice definition missing at {GPU_SHARD_ENV}; the run cannot prove it left team capacity free"
GPU_SHARD_COUNT = int(dict(line.split("=", 1) for line in GPU_SHARD_ENV.read_text().splitlines() if "=" in line and not line.startswith("#"))["GPU_SHARD_COUNT"])
assert 0 < TEAM_SHARDS < GPU_SHARD_COUNT, f"TEAM_SHARDS {TEAM_SHARDS} must sit strictly between zero and the site slice count {GPU_SHARD_COUNT}; requesting every slice takes the shared team card whole"'''

PREFLIGHT_NEW = '''# The shared team card is never taken whole: the site publishes it in slices, caps how many one job may hold, and this run stays inside both so the rest of the team keeps capacity while it runs.
assert GPU_SHARD_ENV.exists(), f"site slice definition missing at {GPU_SHARD_ENV}; the run cannot prove it left team capacity free"
_shard_site = dict(line.split("=", 1) for line in GPU_SHARD_ENV.read_text().splitlines() if "=" in line and not line.startswith("#"))
GPU_SHARD_COUNT = int(_shard_site["GPU_SHARD_COUNT"])
GPU_SHARD_MAX_PER_JOB = int(_shard_site.get("GPU_SHARD_MAX_PER_JOB", GPU_SHARD_COUNT))
GPU_SHARD_BUDGET_MIB = int(_shard_site.get("GPU_SHARD_BUDGET_MIB", 0))
assert 0 < TEAM_SHARDS < GPU_SHARD_COUNT, f"TEAM_SHARDS {TEAM_SHARDS} must sit strictly between zero and the site slice count {GPU_SHARD_COUNT}; requesting every slice takes the shared team card whole"
# The ceiling is enforced by clamping at submit, not by rejection, so a request above it becomes a smaller
# allocation than the run was configured for and the shortfall surfaces later as an out-of-memory render.
assert TEAM_SHARDS <= GPU_SHARD_MAX_PER_JOB, f"TEAM_SHARDS {TEAM_SHARDS} is above the site ceiling of {GPU_SHARD_MAX_PER_JOB} slice(s) per job; the scheduler would clamp the request and the run would hold less memory than it was configured for"'''

PRINT_OLD = '''print(f"allocation shape: {'step of parent allocation ' + SLURM_PARENT_JOB if SLURM_PARENT_JOB else 'standalone steps requesting ' + STANDALONE_GRES}; {GPU_PROFILE} profile over {len(_gpus)} visible device(s), team card held at {TEAM_SHARDS} of {GPU_SHARD_COUNT} slice(s)")'''

PRINT_NEW = '''print(f"allocation shape: {'step of parent allocation ' + SLURM_PARENT_JOB if SLURM_PARENT_JOB else 'standalone steps requesting ' + STANDALONE_GRES}; {GPU_PROFILE} profile over {len(_gpus)} visible device(s), team card held at {TEAM_SHARDS} of {GPU_SHARD_COUNT} slice(s), ceiling {GPU_SHARD_MAX_PER_JOB}, {TEAM_SHARDS * GPU_SHARD_BUDGET_MIB / 1024:.1f} GiB budgeted")'''


def apply(nbk):
    nbk.sub(KNOBS_OLD, KNOBS_NEW)
    nbk.sub(PREFLIGHT_OLD, PREFLIGHT_NEW)
    nbk.sub(PRINT_OLD, PRINT_NEW)
