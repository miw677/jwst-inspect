#!/usr/bin/env python3
"""W20: the per-run cold shader caches are never reusable, so a run reclaims the ones it can no longer be using.

The render baseline measures a cold launch honestly by creating a shader cache that is empty for this run, which
means its directory name carries `RUN_ID` and can never be reused by any later run. Nothing ever removed them:
fourteen abandoned directories at roughly 240 MB each were sitting in the shared per-user cache root, which is
3.4 GB of a shared filesystem held by measurements that were finished days ago.

Reclaiming is only safe with a rule about what a concurrent run might still be holding, so the age threshold is a
knob and this run's own directories are never candidates. A directory younger than the threshold belongs to a run
that could still be launching into it, and the reclaim says how much it took back rather than doing it silently.
"""
RECLAIM_OLD = '''def render_mounts(cache, extra=""):'''

RECLAIM_NEW = '''OV_CACHE_RETIRE_AFTER_H = knob("OV_CACHE_RETIRE_AFTER_H", 24.0, float, units="h", source_note="age past which a previous run's per-run cold shader cache is reclaimed. The render baseline names those directories after RUN_ID so a cold launch is measured against an empty cache, which makes them unreusable the moment their run ends; the threshold is what keeps the reclaim clear of a concurrent run still launching into its own")

def reclaim_cold_caches():
    """Remove the per-run cold shader caches that no run can still be using, and report what came back.

    Only the render baseline's own `latency_<run id>_<stage>` directories are candidates, because those are the only
    ones named after a single run. This run's are excluded by name and anything younger than the threshold is
    excluded by age, which is what leaves a concurrently executing run's cache alone.
    """
    cutoff = time.time() - OV_CACHE_RETIRE_AFTER_H * 3600.0
    reclaimed, freed = [], 0
    for path in sorted(Path(OV_CACHE_ROOT).glob("latency_*")):
        if not path.is_dir() or RUN_ID in path.name or path.stat().st_mtime > cutoff:
            continue
        freed += sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        shutil.rmtree(path, ignore_errors=True)
        reclaimed.append(path.name)
    return reclaimed, freed

def render_mounts(cache, extra=""):'''

CALL_OLD = '''t_baseline = time.time()
stage_list = [s.strip() for s in RENDER_STAGES if s.strip()]'''

CALL_NEW = '''t_baseline = time.time()
_reclaimed, _freed = reclaim_cold_caches()
print(f"cold shader caches: {len(_reclaimed)} directory(ies) from earlier runs reclaimed, {_freed / 1024**3:.2f} GiB "
      f"returned to {OV_CACHE_ROOT} (kept: this run's own and anything under {OV_CACHE_RETIRE_AFTER_H:g}h old)")
stage_list = [s.strip() for s in RENDER_STAGES if s.strip()]'''


def apply(nbk):
    nbk.sub(RECLAIM_OLD, RECLAIM_NEW)
    nbk.sub(CALL_OLD, CALL_NEW)
