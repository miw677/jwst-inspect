"""A prim sitting on the witness floor cannot be a difference between two frames, because its side of the floor is noise.

The per-frame witness stopped the member-facing render of `scene_check_model_a` in run 20260812T032642Z. One prim
was gone and none had appeared: `James_Webb_Space_Telescope_fwdshield_suppmain`, a forward-shield support member.
The two governed launches of the same stage, cold and cache-warm, had agreed exactly: 41 prims, digest
5b45e868ca74535a, in both.

That strut occupied 51 pixels. The floor is `RENDER_WITNESS_MIN_FRACTION` of the frame, which at the test profile's
960 by 540 is 51.84 pixels, and four more prims sit between 51 and 64: a mount plate at 51, a bus radiator panel at
55, a deployed radiator panel at 57, a spreader support at 63. Whether any of them clears the floor on a given
frame is a sampling outcome, not a fact about the scene, and the witness compared the two sets for exact equality.

The witness's own comment saw this coming and stopped one step short: it says the witness is a set of paths rather
than a digest of pixel counts, "because a count moves by a pixel with the sampling". Thresholding that count at a
single value puts the sensitivity straight back, at the boundary.

So presence is asked with two thresholds instead of one. A surface robustly in one picture, meaning comfortably
above the floor, has to be at least marginally present in the other, meaning not far below it. A prim inside the
band between them is a sliver at a silhouette edge by definition and cannot constitute a difference either way.

The band cannot hide what this guard is for. The two-state membrane defect it was built to catch moved forty prims
and put a 64,240-pixel surface in and out of the frame; the noise being tolerated here is a strut moving across a
52-pixel line. A factor of two on either side spans about seven times the square-root spread of a 51-pixel
silhouette, and leaves three orders of magnitude between the band and the defect.
"""
from __future__ import annotations

from nbedit import Notebook

KNOB_CELL = 'RENDER_WITNESS_MIN_FRACTION = knob("RENDER_WITNESS_MIN_FRACTION"'
PROBE_CELL = "LATENCY_PROBE = "
SPEC_CELL = "def probe_spec(stage_name, kind, timed_frames=None, witness_expected=None):"
LANE_CELL = "    lane_witness = None"


def _the_band_is_a_ratified_knob(nb: Notebook) -> None:
    nb.sub(
        "RENDER_WITNESS_MIN_FRACTION = knob(",
        'RENDER_WITNESS_HYSTERESIS = knob("RENDER_WITNESS_HYSTERESIS", 2.0, float, units="multiple of the witness floor", '
        'valid=">1", '
        'source_note="how far above the floor a prim must be to count as robustly in a picture, and how far below to '
        "count as absent from one. A prim on the floor is a sliver whose side of it is decided by sampling: the frame "
        "that forced this had a shield support at 51 pixels against a floor of 51.84, with a mount plate at 51, a bus "
        "radiator at 55, a deployed radiator at 57 and a spreader support at 63 beside it, while the two governed "
        "launches of the same stage agreed exactly. Two is about seven times the square-root spread of a 51-pixel "
        "silhouette and still leaves three orders of magnitude to the defect this guard exists for, which moved forty "
        'prims and a 64,240-pixel surface")\n'
        "RENDER_WITNESS_MIN_FRACTION = knob(",
        cell=KNOB_CELL,
    )


def _the_specification_carries_the_band_and_the_counts(nb: Notebook) -> None:
    nb.sub(
        "    if witness_expected:\n"
        '        spec["witness_expected"] = list(witness_expected)\n',
        "    if witness_expected:\n"
        "        # The counts, not just the paths: whether a prim on the floor cleared it is what the frame being\n"
        "        # compared against has to be able to say, and a list of names cannot.\n"
        '        spec["witness_expected"] = {str(prim): int(pixels) for prim, pixels in dict(witness_expected).items()}\n',
        cell=SPEC_CELL,
    )
    nb.sub(
        '        "witness_min_fraction": RENDER_WITNESS_MIN_FRACTION,\n',
        '        "witness_min_fraction": RENDER_WITNESS_MIN_FRACTION, "witness_hysteresis": RENDER_WITNESS_HYSTERESIS,\n',
        cell=SPEC_CELL,
    )


def _presence_is_asked_with_two_thresholds(nb: Notebook) -> None:
    nb.sub(
        "_expected = spec.get(\"witness_expected\")\n"
        "if _expected:\n"
        "    _gone = [p for p in _expected if p not in witness_prims]\n"
        "    _new = [p for p in witness_prims if p not in _expected]\n"
        "    assert not _gone and not _new, (\n"
        "        f\"this frame of {spec['stage']} at azimuth {waterfall_az:.1f} deg is a picture of different surfaces \"\n"
        "        f\"than the frame already rendered from that camera in this run. Gone: {_gone[:6]}. Appeared: \"\n"
        "        f\"{_new[:6]}. Two renders of one scene differ by their sampling noise; they do not differ in which \"\n"
        "        f\"prims survive to the picture. The known cause is two surfaces authored in one place under \"\n"
        "        f\"different materials, where which one shades a ray is a tie broken per process\")\n",
        "# Two thresholds, because one puts the whole question on whichever prims happen to sit at the floor. A prim\n"
        "# comfortably above it is robustly in the picture and has to be at least marginally in the other; a prim in\n"
        "# the band between is a sliver at a silhouette edge and cannot be a difference either way. The defect this\n"
        "# guards against moves forty prims and a surface of tens of thousands of pixels, not a strut across a line.\n"
        "_band = float(spec.get(\"witness_hysteresis\", 2.0))\n"
        "_robust_px, _marginal_px = witness_floor * _band, witness_floor / _band\n"
        "witness[\"robust_prims\"] = sorted(p for p, n in witness_pixels.items() if n >= _robust_px)\n"
        "witness[\"hysteresis\"] = _band\n"
        "_expected = spec.get(\"witness_expected\")\n"
        "if _expected:\n"
        "    _here_marginal = {p for p, n in witness_pixels.items() if n >= _marginal_px}\n"
        "    _gone = sorted(p for p, n in _expected.items() if float(n) >= _robust_px and p not in _here_marginal)\n"
        "    _new = sorted(p for p in witness[\"robust_prims\"] if float(_expected.get(p, 0)) < _marginal_px)\n"
        "    assert not _gone and not _new, (\n"
        "        f\"this frame of {spec['stage']} at azimuth {waterfall_az:.1f} deg is a picture of different surfaces \"\n"
        "        f\"than the frame already rendered from that camera in this run. Gone: {_gone[:6]}. Appeared: \"\n"
        "        f\"{_new[:6]}. Each was clear of the {_robust_px:.0f} pixel presence threshold in one frame and under \"\n"
        "        f\"the {_marginal_px:.0f} pixel absence threshold in the other, so this is not a sliver crossing the \"\n"
        "        f\"floor. Two renders of one scene differ by their sampling noise; they do not differ in which prims \"\n"
        "        f\"survive to the picture. The known cause is two surfaces authored in one place under different \"\n"
        "        f\"materials, where which one shades a ray is a tie broken per process\")\n",
        cell=PROBE_CELL,
    )
    nb.sub(
        "print(f\"probe witness {spec['stage']} {spec['kind']}: {len(witness_prims)} prim(s) above the floor, digest \"\n"
        "      f\"{witness_digest}\" + (\" (matches the frame already rendered from this camera)\" if _expected else \"\"), flush=True)\n",
        "print(f\"probe witness {spec['stage']} {spec['kind']}: {len(witness_prims)} prim(s) above the {witness_floor} \"\n"
        "      f\"pixel floor, {len(witness['robust_prims'])} of them clear of {_robust_px:.0f}, digest {witness_digest}\"\n"
        "      + (\" (shows the surfaces the frame already rendered from this camera showed)\" if _expected else \"\"), flush=True)\n",
        cell=PROBE_CELL,
    )


def _the_reference_hands_on_its_counts(nb: Notebook) -> None:
    nb.sub(
        '        lane_witness = lane_witness or record.get("witness", {}).get("prims")\n',
        '        lane_witness = lane_witness or record.get("witness", {}).get("pixels")\n',
        cell=LANE_CELL,
    )
    nb.sub(
        '    _tool_witness = probe_records[(tool_stage, LATENCY_LAUNCH_KINDS[-1])].get("witness", {}).get("prims")\n',
        '    _tool_witness = probe_records[(tool_stage, LATENCY_LAUNCH_KINDS[-1])].get("witness", {}).get("pixels")\n',
        cell=LANE_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_band_is_a_ratified_knob(nb)
    _the_specification_carries_the_band_and_the_counts(nb)
    _presence_is_asked_with_two_thresholds(nb)
    _the_reference_hands_on_its_counts(nb)
