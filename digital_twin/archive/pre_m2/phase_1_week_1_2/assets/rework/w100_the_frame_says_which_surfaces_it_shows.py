"""Every governed frame records which prims it actually shows, and a second frame of one scene must show the same ones.

The two-state sunshield was invisible to every gate this run has because none of them asks what the frame is a
picture of. The readiness gate asks whether consecutive frames have stopped changing, and both states are
perfectly stable. The content floors ask whether enough pixels are lit, and both are. The determinism pair asks
whether one launch renders the same frame twice, and each launch is self-consistent. The agreement bar caught
it only because a third launch happened to land in the other state, and only after four hours of rendering.

What distinguishes the states is which of two coincident surfaces the acceleration structure put first, and
that is a fact about the frame that the frame can be asked for directly: the probe already runs an
instance-id segmentation to build the silhouette, so the set of prims that survived to the picture is one
`np.unique` away and costs nothing.

The check is a comparison rather than an allowed list, because there is no prim in this asset that is wrong to
see. The aluminium back of a membrane is a real surface and a camera behind the shield should see it. What is
wrong is for one scene, from one camera, to be a picture of different surfaces on different launches. So a
frame records its witness, and a frame rendered where a witness already exists for that stage and that camera
must match it, naming the prims that came and went if it does not.

`w98` removes the cause by giving the membranes their thickness. This is the guard that reports the cause
returning, in whatever form: a stale sublayer, a re-exported asset, another coincident pair upstream.
"""
from __future__ import annotations

from nbedit import Notebook

PROBE_MARKER = "LATENCY_PROBE = '''"
SPEC_CELL = "def probe_spec(stage_name, kind"
BASELINE_CELL = "def baseline_lane(lane_idx, stage_name):"

OLD_SILHOUETTE = (
    "silhouette = np.isin(sil_ids, geometry_ids)\n"
    'np.save(spec["out_png"] + ".silhouette.npy", silhouette)\n'
)

NEW_SILHOUETTE = (
    "silhouette = np.isin(sil_ids, geometry_ids)\n"
    'np.save(spec["out_png"] + ".silhouette.npy", silhouette)\n'
    "\n"
    "# The witness: which prims this frame is a picture of. The segmentation above already carries it, so this\n"
    "# is a count rather than a second pass. It is a set of paths and not a digest of their pixel counts,\n"
    "# because a count moves by a pixel with the sampling and the question here is which surfaces were shaded,\n"
    "# not how many pixels each one won. Anything under the floor is a sliver at a silhouette edge.\n"
    'witness_floor = max(1, int(sil_ids.size * float(spec.get("witness_min_fraction", 1e-4))))\n'
    "witness_pixels = {}\n"
    "for _ident, _label in sil_labels.items():\n"
    '    if not (str(_ident).isdigit() and str(_label).startswith("/")):\n'
    "        continue\n"
    "    _count = int(np.count_nonzero(sil_ids == int(_ident)))\n"
    "    if _count:\n"
    "        witness_pixels[str(_label)] = _count\n"
    "witness_prims = sorted(p for p, n in witness_pixels.items() if n >= witness_floor)\n"
    'witness_digest = hashlib.sha256("\\\\n".join(witness_prims).encode()).hexdigest()[:16]\n'
    "witness = {\n"
    '    "digest": witness_digest, "prims": witness_prims, "prim_count": len(witness_prims),\n'
    '    "pixels": {p: witness_pixels[p] for p in witness_prims},\n'
    '    "below_floor": sorted(p for p, n in witness_pixels.items() if n < witness_floor),\n'
    '    "floor_px": witness_floor, "az_deg": round(waterfall_az, 3),\n'
    '    "note": ("the prims this frame is a picture of, read from the instance-id pass that builds the "\n'
    '             "silhouette. Two frames of one stage from one camera that disagree here are pictures of "\n'
    '             "different scenes, however alike their pixels are"),\n'
    "}\n"
    '_expected = spec.get("witness_expected")\n'
    "if _expected:\n"
    "    _gone = [p for p in _expected if p not in witness_prims]\n"
    "    _new = [p for p in witness_prims if p not in _expected]\n"
    "    assert not _gone and not _new, (\n"
    '        f"this frame of {spec[\'stage\']} at azimuth {waterfall_az:.1f} deg is a picture of different surfaces "\n'
    '        f"than the frame already rendered from that camera in this run. Gone: {_gone[:6]}. Appeared: "\n'
    '        f"{_new[:6]}. Two renders of one scene differ by their sampling noise; they do not differ in which "\n'
    '        f"prims survive to the picture. The known cause is two surfaces authored in one place under "\n'
    '        f"different materials, where which one shades a ray is a tie broken per process")\n'
    'print(f"probe witness {spec[\'stage\']} {spec[\'kind\']}: {len(witness_prims)} prim(s) above the floor, digest "\n'
    '      f"{witness_digest}" + (" (matches the frame already rendered from this camera)" if _expected else ""), flush=True)\n'
)

OLD_RECORD = (
    '    "material_loading": residency["materials"], "asset_streaming": residency["assets"],\n'
)

NEW_RECORD = (
    '    "material_loading": residency["materials"], "asset_streaming": residency["assets"],\n'
    '    "witness": witness,\n'
)


def _the_frame_counts_the_surfaces_it_shows(nb: Notebook) -> None:
    nb.sub(OLD_SILHOUETTE, NEW_SILHOUETTE, cell=PROBE_MARKER)
    nb.sub(OLD_RECORD, NEW_RECORD, cell=PROBE_MARKER)


def _the_specification_can_carry_the_witness_to_match(nb: Notebook) -> None:
    nb.sub(
        "def probe_spec(stage_name, kind, timed_frames=None):\n",
        "def probe_spec(stage_name, kind, timed_frames=None, witness_expected=None):\n",
        cell=SPEC_CELL,
    )
    nb.sub(
        '        "cache_root": KIT_CACHE_MOUNT,\n'
        "    }\n",
        '        "cache_root": KIT_CACHE_MOUNT,\n'
        '        "witness_min_fraction": RENDER_WITNESS_MIN_FRACTION,\n'
        "    }\n"
        "    # A frame rendered where this run has already rendered that stage from that camera is held to the\n"
        "    # prims the first one showed. The first frame of a stage has nothing to be held to, which is what\n"
        "    # the stage-build coincidence check is for: this catches the cause coming back, that refuses it.\n"
        "    if witness_expected:\n"
        '        spec["witness_expected"] = list(witness_expected)\n',
        cell=SPEC_CELL,
    )
    nb.sub(
        "def run_probe(stage_name, kind, device_index, cache_dir):\n",
        "def run_probe(stage_name, kind, device_index, cache_dir, witness_expected=None):\n",
        cell=SPEC_CELL,
    )
    nb.sub(
        "    spec, spec_path, out_png, repeat_png, record_path = probe_spec(stage_name, kind)\n",
        "    spec, spec_path, out_png, repeat_png, record_path = probe_spec(stage_name, kind, witness_expected=witness_expected)\n",
        cell=SPEC_CELL,
    )


def _the_second_launch_of_a_stage_is_held_to_the_first(nb: Notebook) -> None:
    """Within a lane the launch kinds are already strictly sequential, so the first one's witness is in hand.

    This is the pair that agreed to four decimal places while the tool launch sat 0.126 decades away: had the
    two governed launches landed in different states, this is where it would have been said.
    """
    nb.sub(
        "    for kind in LATENCY_LAUNCH_KINDS:\n"
        "        record = run_probe(stage_name, kind, lane_idx % max(GPU_LANES, 1), cache_dir)\n",
        "    lane_witness = None\n"
        "    for kind in LATENCY_LAUNCH_KINDS:\n"
        "        record = run_probe(stage_name, kind, lane_idx % max(GPU_LANES, 1), cache_dir, witness_expected=lane_witness)\n"
        '        lane_witness = lane_witness or record.get("witness", {}).get("prims")\n',
        cell=BASELINE_CELL,
    )


def _the_deployment_path_is_held_to_the_frame_it_is_compared_against(nb: Notebook) -> None:
    """The tool launch is measured against the governed warm launch, so it is witnessed against the same frame.

    Without this the agreement bar is still the only thing standing between a flipped frame and the record, and
    it reports a number of decades rather than the prim that changed.
    """
    nb.sub(
        '    tool_spec, tool_spec_path, tool_png, tool_repeat_png, _tool_probe_record_path = probe_spec(tool_stage, "tool_launch", timed_frames=RENDER_TOOL_FRAMES)\n',
        '    _tool_witness = probe_records[(tool_stage, LATENCY_LAUNCH_KINDS[-1])].get("witness", {}).get("prims")\n'
        '    tool_spec, tool_spec_path, tool_png, tool_repeat_png, _tool_probe_record_path = probe_spec(\n'
        '        tool_stage, "tool_launch", timed_frames=RENDER_TOOL_FRAMES, witness_expected=_tool_witness)\n',
    )


def _the_floor_is_a_registered_knob(nb: Notebook) -> None:
    nb.sub(
        'RENDER_FRAME_DISTINCT = knob("RENDER_FRAME_DISTINCT"',
        'RENDER_WITNESS_MIN_FRACTION = knob("RENDER_WITNESS_MIN_FRACTION", 1e-4, float, units="fraction of the frame", '
        'source_note="how much of a frame a prim must cover to be one of the surfaces that frame is a picture of. '
        'Below it a prim is a sliver at a silhouette edge, which appears and disappears with the sampling and '
        'would make the witness disagree with itself; at 1920x1080 this is 207 pixels. The two states of the '
        'sunshield differ by 59% of the subject, so the floor has three orders of magnitude of room")\n'
        'RENDER_FRAME_DISTINCT = knob("RENDER_FRAME_DISTINCT"',
    )


def apply(nb: Notebook) -> None:
    _the_floor_is_a_registered_knob(nb)
    _the_frame_counts_the_surfaces_it_shows(nb)
    _the_specification_can_carry_the_witness_to_match(nb)
    _the_second_launch_of_a_stage_is_held_to_the_first(nb)
    _the_deployment_path_is_held_to_the_frame_it_is_compared_against(nb)
