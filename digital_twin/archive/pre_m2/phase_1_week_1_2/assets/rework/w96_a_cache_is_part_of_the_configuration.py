"""A shader cache is an input to the picture, so it carries the identity of what it was derived from.

This began as the explanation for a failure it turned out not to explain, and the sequence is worth keeping
because the conclusion rests on it. The deployment-path check failed on agreement: the member-facing command
and this run's own probe rendered the same stage, from the same specification, on the same allocation, through
the same script, and differed by 0.12556 decades of log radiance where two governed launches of that stage
differ by 0.00087. Masked by silhouette the difference is the sunshield membrane and nothing else.

The first six launches all pointed at the cache. Environment leakage was ruled out: unsetting `MPLBACKEND`,
`PYTHONPATH` and `LD_LIBRARY_PATH` reproduced the tool's number to six decimals. Every recorded field matched.
The probe launched against a cache created empty returned a scene-linear mean of 0.9688 where the governed
launches returned 0.9691, and the same probe against the shared per-user root -- whose 560 MB derived-data
store was three days old -- returned 0.7234, three times out of three. Then four sequential launches against
one directory returned 0.7234, 0.7234, 0.9691, 0.7234, the first of them against an empty directory. The cache
predicts nothing. What the run actually has is a renderer that shades the sunshield in one of two discrete
ways, and the correlation was a small sample of a coin.

The keying below is kept because it was right for a reason that does not depend on that diagnosis. Only the
render baseline's `latency_<run>_<stage>` directories are named after the run that fills them. Every other Kit
step reuses a directory named for its purpose alone -- `brdf_calibration`, `radiometric_calibration`,
`capture_lane0`, `sweep_device0`, `physics_smoke`, `lod_pilot`, `asset_validator` -- and those names are stable
across runs, across plan revisions and across changes to the asset. `capture_lane1` in this workstation's cache
root was last written on 1 August. Two of them serve the calibration steps the whole run's radiometry is
expressed in. Reusing conversions derived from inputs a run does not answer to is unsound whether or not it is
what went wrong here, and the failure mode is silent by construction.

So a cache directory carries the identity of everything that can change what is derived into it: the frozen
configuration, the digest of the input manifest, and the container image the deriving happens inside. Same
inputs, same key, warm cache, no cost. Change a knob, an input or the image and the key changes, the old
directory is left to the reclaimer, and the step derives its own. It also made the cache a variable that could
be held fixed and then ruled out, which is how the four-launch sequence above says anything at all.
"""
from __future__ import annotations

from nbedit import Notebook

MANIFEST_CELL = "INPUT_MANIFEST_SHA = sha256_file(MANIFEST_CSV)"
RECLAIM_CELL = "def reclaim_cold_caches():"


def _the_key_names_what_the_derived_data_came_from(nb: Notebook) -> None:
    """Bind the cache key where the run's input identity is already being established."""
    nb.sub(
        "NOTEBOOK_SRC_SHA = sha256_file(P1_ROOT / \"phase1_weeks1_2.ipynb\")\n"
        "INPUT_MANIFEST_SHA = sha256_file(MANIFEST_CSV)\n",
        "NOTEBOOK_SRC_SHA = sha256_file(P1_ROOT / \"phase1_weeks1_2.ipynb\")\n"
        "INPUT_MANIFEST_SHA = sha256_file(MANIFEST_CSV)\n"
        "\n"
        "# A Kit cache holds data derived from the assets, the materials and the renderer, and a step that reads it\n"
        "# reads those derivations rather than making them. That is only sound while the derivations belong to what\n"
        "# is being rendered now, and a directory named for its purpose alone offers no way to tell: `capture_lane1`\n"
        "# in this cache root was last written nine days and two plan revisions before the run that would have read\n"
        "# it. So the name carries the identity of everything that can change what lands inside it. Same inputs, same\n"
        "# key, warm cache; a changed knob, input or image derives into a new directory and leaves the old one to the\n"
        "# reclaimer, which also makes the cache a variable an experiment can hold fixed.\n"
        "_CACHE_IMAGE = Path(CAPTURE_CONTAINER)\n"
        "_CACHE_IMAGE_ID = (f\"{_CACHE_IMAGE}:{_CACHE_IMAGE.stat().st_size}:{int(_CACHE_IMAGE.stat().st_mtime)}\"\n"
        "                   if _CACHE_IMAGE.exists() else str(_CACHE_IMAGE))\n"
        "CACHE_KEY_SOURCES = {\"stable_config_hash\": STABLE_CONFIG_HASH, \"input_manifest_sha\": INPUT_MANIFEST_SHA,\n"
        "                     \"container_image\": _CACHE_IMAGE_ID}\n"
        "CACHE_KEY = hashlib.sha256(\"\\n\".join(f\"{k}={v}\" for k, v in sorted(CACHE_KEY_SOURCES.items())).encode()).hexdigest()[:12]\n"
        "\n"
        "def kit_cache(purpose):\n"
        "    \"\"\"The cache directory a Kit step of this purpose derives into under this run's inputs.\n"
        "\n"
        "    The purpose says which step's compiles and conversions live together; the key says which state of the\n"
        "    world they were derived from. A step never has to decide whether the directory it found is still\n"
        "    about the thing it is rendering, because a directory derived from anything else has another name.\n"
        "    \"\"\"\n"
        "    assert \"/\" not in str(purpose) and str(purpose), f\"a cache purpose is a name, not a path: {purpose!r}\"\n"
        "    return OV_CACHE_ROOT / f\"{purpose}__{CACHE_KEY}\"\n"
        "\n"
        "print(f\"kit cache key {CACHE_KEY}: derived data is reused only across runs that agree on the frozen \"\n"
        "      f\"configuration, the input manifest {INPUT_MANIFEST_SHA[:12]} and the container image \"\n"
        "      f\"{_CACHE_IMAGE.name}; anything else derives its own\")\n",
        cell=MANIFEST_CELL,
    )


def _the_reclaimer_collects_the_keys_no_run_answers_to(nb: Notebook) -> None:
    """Retire keyed directories from superseded inputs, which is the cost of keying them at all."""
    nb.sub(
        '    """Remove the per-run cold shader caches that no run can still be using, and report what came back.\n'
        "\n"
        "    Only the render baseline's own `latency_<run id>_<stage>` directories are candidates, because those are the only\n"
        "    ones named after a single run. This run's are excluded by name and anything younger than the threshold is\n"
        "    excluded by age, which is what leaves a concurrently executing run's cache alone.\n"
        '    """\n'
        "    cutoff = time.time() - OV_CACHE_RETIRE_AFTER_H * 3600.0\n"
        "    reclaimed, freed = [], 0\n"
        '    for path in sorted(Path(OV_CACHE_ROOT).glob("latency_*")):\n'
        "        if not path.is_dir() or RUN_ID in path.name or path.stat().st_mtime > cutoff:\n"
        "            continue\n",
        '    """Remove the cold shader caches that no run can still be using, and report what came back.\n'
        "\n"
        "    Two kinds are candidates. The render baseline's `latency_<run id>_<stage>` directories are named after a\n"
        "    single run, and a keyed directory whose key is not this run's was derived from a configuration, an input\n"
        "    manifest or a container image that nothing here answers to any more. Keying the caches is what makes them\n"
        "    correct and it is also what makes them accumulate, so the same pass that benefits collects the cost.\n"
        "\n"
        "    This run's own are excluded by name and anything younger than the threshold is excluded by age, which is\n"
        "    what leaves a concurrently executing run's cache alone.\n"
        '    """\n'
        "    cutoff = time.time() - OV_CACHE_RETIRE_AFTER_H * 3600.0\n"
        "    reclaimed, freed = [], 0\n"
        '    superseded = [p for p in Path(OV_CACHE_ROOT).glob("*__*") if f"__{CACHE_KEY}" not in p.name]\n'
        '    for path in sorted(list(Path(OV_CACHE_ROOT).glob("latency_*")) + superseded):\n'
        "        if not path.is_dir() or RUN_ID in path.name or path.stat().st_mtime > cutoff:\n"
        "            continue\n",
        cell=RECLAIM_CELL,
    )


def _every_step_derives_into_a_cache_it_can_account_for(nb: Notebook) -> None:
    """Convert the seven purpose-only cache roots to keyed ones."""
    for cell, before, after in (
        ('render_mounts(OV_CACHE_ROOT / "brdf_calibration")',
         'render_mounts(OV_CACHE_ROOT / "brdf_calibration")',
         'render_mounts(kit_cache("brdf_calibration"))'),
        ('render_mounts(OV_CACHE_ROOT / "radiometric_calibration")',
         'render_mounts(OV_CACHE_ROOT / "radiometric_calibration")',
         'render_mounts(kit_cache("radiometric_calibration"))'),
        ('physics_cache = OV_CACHE_ROOT / "physics_smoke"',
         'physics_cache = OV_CACHE_ROOT / "physics_smoke"',
         'physics_cache = kit_cache("physics_smoke")'),
        ("validator_cache = Path(VALIDATOR_KIT_CACHE)",
         "validator_cache = Path(VALIDATOR_KIT_CACHE)",
         "validator_cache = kit_cache(Path(VALIDATOR_KIT_CACHE).name)"),
        ('lane_mounts = render_mounts(OV_CACHE_ROOT / f"capture_lane{lane_idx}")',
         'lane_mounts = render_mounts(OV_CACHE_ROOT / f"capture_lane{lane_idx}")',
         'lane_mounts = render_mounts(kit_cache(f"capture_lane{lane_idx}"))'),
        ('mounts = render_mounts(OV_CACHE_ROOT / f"sweep_device{device_index}")',
         'mounts = render_mounts(OV_CACHE_ROOT / f"sweep_device{device_index}")',
         'mounts = render_mounts(kit_cache(f"sweep_device{device_index}"))'),
        ('_mounts = render_mounts(OV_CACHE_ROOT / "lod_pilot")',
         '_mounts = render_mounts(OV_CACHE_ROOT / "lod_pilot")',
         '_mounts = render_mounts(kit_cache("lod_pilot"))'),
    ):
        nb.sub(before, after, cell=cell)


def _the_validator_knob_names_a_purpose_rather_than_a_directory(nb: Notebook) -> None:
    """The knob's default is a path only because it predates the key; say what is read off it."""
    nb.sub(
        'source_note="per-user shader and extension cache for the validator app, kept warm across runs")',
        'source_note="per-user shader and extension cache for the validator app, kept warm across the runs that '
        "derive the same data into it. Only the final name is read off this value: the directory bound is that name "
        "under this run's cache key, so a cache derived from another configuration, input manifest or container "
        'image is not mistaken for this run\'s")',
        cell='VALIDATOR_KIT_CACHE = knob("VALIDATOR_KIT_CACHE"',
    )


def apply(nb: Notebook) -> None:
    _the_key_names_what_the_derived_data_came_from(nb)
    _the_reclaimer_collects_the_keys_no_run_answers_to(nb)
    _every_step_derives_into_a_cache_it_can_account_for(nb)
    _the_validator_knob_names_a_purpose_rather_than_a_directory(nb)
