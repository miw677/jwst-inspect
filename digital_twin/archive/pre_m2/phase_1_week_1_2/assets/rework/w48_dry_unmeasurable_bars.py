"""w48: the dry gate records the bars a replay cannot evaluate instead of failing on them.

The gate replays a container child by handing back what the donor's child returned and restoring the files it
wrote into the run tree. That covers everything a child leaves inside `runs/<id>/`, which is nearly everything
it leaves. It does not cover the side effects a child has outside that tree, and the shader cache is one: the
baseline lane creates an empty cache directory keyed by this run's id, the real child fills it with several
gigabytes of compiled shaders, and the Nsight step then refuses to profile against a cache that is empty
because a cold trace measures shader compilation rather than the renderer.

Under replay that cache stays empty, so the bar is correct and unsatisfiable at once. Copying gigabytes of a
donor's compiled shaders to get past it would be absurd, and deleting the bar would remove a real check from
real runs.

What is left is to say so. A bar that a replay cannot evaluate is skipped only through `dry_unmeasurable`,
which returns true only in a dry run, names the bar and the reason, and appends the pair to the tree's
DRY_RUN.json. A dry tree therefore carries the list of the checks it did not perform, alongside the marker that
already says none of its numbers are measurements, and a reader of that tree does not have to reconstruct the
list from the code.
"""

HELPER_OLD = '''    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    _dry_seeded = dry_reseed()'''
HELPER_NEW = '''    DRY_UNMEASURABLE = []

    def dry_unmeasurable(bar, reason):
        """True when this bar cannot be evaluated under replay, recording which bar and why. False in a real run.

        A replayed child returns its donor's output and its donor's files, so a bar over what the child returned
        or wrote holds. A bar over a side effect the child had somewhere else does not, and the shader cache the
        Nsight step insists on is the case that exists: it lives outside the run tree, it is keyed by run id, and
        it is filled by the launch this gate is standing in for. Every such skip is listed in DRY_RUN.json, so
        the tree states which of its checks did not run rather than leaving that to be inferred.
        """
        if not DRY_RUN:
            return False
        DRY_UNMEASURABLE.append({"bar": bar, "reason": reason, "step": globals().get("CURRENT_STEP")})
        note(f"dry execution: not checking {bar}, because {reason}. Recorded in DRY_RUN.json; a real run checks it")
        _marker = RUN_ROOT / "DRY_RUN.json"
        _payload = json.loads(_marker.read_text())
        _payload["unevaluated_bars"] = DRY_UNMEASURABLE
        _marker.write_text(json.dumps(_payload, indent=2))
        return True

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    _dry_seeded = dry_reseed()'''

# The helper has to exist under both modes, because the call sites are not guarded: the point of the gate is
# that the notebook takes one path and the helper answers differently on it.
REAL_OLD = '''DIR_BASELINE = RUN_ROOT / "baseline"'''
REAL_NEW = '''else:
    def dry_unmeasurable(bar, reason):
        """In a real run every bar is evaluated, so this is the constant that says so."""
        return False

DIR_BASELINE = RUN_ROOT / "baseline"'''

CACHE_OLD = '''    assert warm_cache_dir.is_dir() and any(warm_cache_dir.iterdir()), \\
        (f"the baseline lane's shader cache is missing or empty at {warm_cache_dir}; the profiled launch must ride a "
         "warmed cache or the trace is a measurement of shader compilation")'''
CACHE_NEW = '''    assert (warm_cache_dir.is_dir() and any(warm_cache_dir.iterdir())) or dry_unmeasurable(
        "the profiled launch rides the baseline lane's warmed shader cache",
        f"the cache at {warm_cache_dir} is filled by the baseline launch itself, outside the run tree, and this "
        "attempt replayed that launch rather than running it"), \\
        (f"the baseline lane's shader cache is missing or empty at {warm_cache_dir}; the profiled launch must ride a "
         "warmed cache or the trace is a measurement of shader compilation")'''


def apply(nbk):
    nbk.sub(HELPER_OLD, HELPER_NEW)
    nbk.sub(REAL_OLD, REAL_NEW)
    nbk.sub(CACHE_OLD, CACHE_NEW)
