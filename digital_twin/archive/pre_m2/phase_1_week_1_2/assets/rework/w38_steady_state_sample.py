#!/usr/bin/env python3
"""W38: the cold-versus-warm steady-state bar compared a statistic the frame-time distribution does not have.

With the path tracer writing lit frames again, the render baseline reached its first real bar and failed it.
The steady series after the cold launch and after the cache-warm launch of one stage came out 0.110s against
0.165s: 50 percent apart against a 10 percent band. The bar's reasoning is right and does not change here. A
resident renderer does not care which shader cache its process started from, so a real gap between those two
series would mean one of them was still warming and is not a steady-state measurement.

What the bar had wrong is the statistic. Sixty frames of that series, at a resident renderer with an advancing
view (`assets/render_aov_diag.sh` with DIAG_TIMING_FRAMES=60), do not scatter about one value:

    0.104 0.105 0.106 0.106 0.108 ... 0.113 0.114 0.118 0.120 0.123 0.134 | 0.162 0.163 ... 0.174 0.175 0.188 | 0.229 0.232 0.233 0.234
     <-------------------- 30 frames --------------------------------->     <------- 26 frames ------->        <--- 4 frames --->

Those are three rungs at 0.111s, 0.171s and 0.231s: an arithmetic ladder of a 0.060s step, holding to a 5ms
residual, with the rungs aperiodic and empty space between them. Some frames do one extra unit of work and some
do two. This module does not claim to know what that unit is, and finding out is a separate question that the
recorded per-frame series now makes answerable.

The consequence for the bar is exact. The population median of a distribution like this sits in the empty gap
between the first two rungs, where the density is zero, and a sample median therefore lands inside one rung or
the other depending on which way the occupancy fell. It does not converge in any useful sense: resampling the
measured sixty, a median of 64 frames still carries a 15 percent standard error, barely better than a median of
3, and two of them disagree by more than the band 60 percent of the time no matter how many frames are bought.
The bar was not underpowered, it was unestimable, and it would have kept failing at random on a healthy run
while the obvious remedy of a longer series bought nothing.

The floor is the stable statistic, because the bottom rung is the frame that did only the renderer's own work,
and that is the quantity the bar wants to compare. Resampled against the same measurement, the tenth percentile
of 32 frames carries a 1.3 percent standard error, never once failed the 10 percent band against another sample
of the same series in 3000 trials, and caught a 15 percent shift 99.5 percent of the time. So:

  the comparison is between floors, at the tenth percentile, with the 10 percent tolerance left where it is;
  the series is 32 frames in test and 64 in full, against 3 and 12, which is what the floor needs and costs
  about five seconds of rendering per launch;
  the rungs are recorded rather than reduced away, per launch, because a steady-state cost quoted as a bare
  median of this distribution would be a weaker claim than the frames support and a reader cannot recover the
  ladder from a number that has already dropped it.

The median stays in the reported statistics next to the floor and the spread. It is a fair description of what
a frame cost on average during the series, which is a different question from whether two launches reached the
same renderer, and it is only the second question this bar was ever asking.
"""

FRAMES_OLD = '''LATENCY_PERSISTENT_FRAMES = knob("LATENCY_PERSISTENT_FRAMES", moded(12, 3)'''
FRAMES_NEW = '''LATENCY_PERSISTENT_FRAMES = knob("LATENCY_PERSISTENT_FRAMES", moded(64, 32)'''

FLOOR_KNOB_OLD = '''RENDER_COLD_WARM_AGREE_TOL = knob('''
FLOOR_KNOB_NEW = '''RENDER_STEADY_FLOOR_Q = knob("RENDER_STEADY_FLOOR_Q", 0.10, float, units="quantile", source_note="which quantile of a timed series stands for the cost of a frame that did only the renderer's own work. Frame times on this build are not scattered about a centre but sit on a ladder of rungs 0.060s apart (measured over sixty frames by assets/render_aov_diag.sh: 30 frames at 0.111s, 26 at 0.171s, 4 at 0.231s, nothing between), so a median falls in an empty gap and cannot be estimated, while the bottom rung is sharp. The tenth percentile sits inside that rung and keeps a few frames below itself at the sample sizes used here, which is what makes it a quantile rather than the minimum: the minimum of a series is one frame and inherits whatever that frame did")
RENDER_COLD_WARM_AGREE_TOL = knob('''

# The steady rows of the regime table gain the floor and the ladder, so the sidecar carries the shape of the
# distribution rather than a centre it does not have.
REGIME_OLD = '''    steady = [f["frame_s"] for f in record["frames"]]
    _s = cp.asarray(steady)
    regime_rows.append({"stage": stage_name, "regime": f"steady_state_after_{kind}", "device_uuid": device_uuid,
                        "device_name": device_name, "frames": len(steady), "median_s": round(float(cp.median(_s)), 4),
                        "min_s": round(float(_s.min()), 4), "max_s": round(float(_s.max()), 4),
                        "p95_s": round(float(cp.percentile(_s, 95)), 4),
                        "cv": round(float(_s.std() / _s.mean()), 4) if _s.size > 1 else float("nan"),
                        "spp": RENDER_SPP, "what": "resident renderer, freshly created render product, advancing view"})'''

REGIME_NEW = '''    steady = [f["frame_s"] for f in record["frames"]]
    _s = cp.asarray(steady)
    regime_rows.append({"stage": stage_name, "regime": f"steady_state_after_{kind}", "device_uuid": device_uuid,
                        "device_name": device_name, "frames": len(steady),
                        "floor_s": round(float(cp.percentile(_s, RENDER_STEADY_FLOOR_Q * 100)), 4),
                        "median_s": round(float(cp.median(_s)), 4),
                        "min_s": round(float(_s.min()), 4), "max_s": round(float(_s.max()), 4),
                        "p95_s": round(float(cp.percentile(_s, 95)), 4),
                        "cv": round(float(_s.std() / _s.mean()), 4) if _s.size > 1 else float("nan"),
                        "rungs": frame_time_rungs(steady), "spp": RENDER_SPP,
                        "what": "resident renderer, freshly created render product, advancing view; frame times sit on rungs rather than about a centre, so floor_s is the comparable cost and median_s only describes this series"})'''

AGREE_OLD = '''# The shader cache decides what a launch costs, not what a resident renderer costs. If the steady series taken
# after a cold launch and after a warm launch disagree by more than the declared band, one of them was still
# warming and calling it steady state would be wrong.
cold_kind, warm_kind_name = LATENCY_LAUNCH_KINDS[0], LATENCY_LAUNCH_KINDS[-1]
agreement_rows = []
for stage_name in sorted({s for s, _ in probe_records}):
    pair = {k: probe_records.get((stage_name, k)) for k in (cold_kind, warm_kind_name)}
    if not all(pair.values()):
        continue
    med = {k: float(np.median([f["frame_s"] for f in r["frames"]])) for k, r in pair.items()}
    rel = abs(med[cold_kind] - med[warm_kind_name]) / max(min(med.values()), 1e-9)
    agreement_rows.append({"stage": stage_name, f"steady_after_{cold_kind}_s": round(med[cold_kind], 4),
                           f"steady_after_{warm_kind_name}_s": round(med[warm_kind_name], 4),
                           "relative_difference": round(rel, 4), "tolerance": RENDER_COLD_WARM_AGREE_TOL,
                           "agree": bool(rel <= RENDER_COLD_WARM_AGREE_TOL),
                           "cold_device": pair[cold_kind]["device"]["name"], "warm_device": pair[warm_kind_name]["device"]["name"]})'''

AGREE_NEW = '''# The shader cache decides what a launch costs, not what a resident renderer costs. If the steady series taken
# after a cold launch and after a warm launch disagree by more than the declared band, one of them was still
# warming and calling it steady state would be wrong.
#
# Floors are compared and not medians, because the frame times of this renderer do not have a centre to
# compare. They sit on rungs 0.060s apart, and the median of the series lands in the empty space between the
# bottom two, where which rung owns it is decided by how the occupancy happened to fall; resampling the
# measured distribution, a median of 64 frames disagrees with another sample of the same series by more than
# this band three times in five, and buying frames does not help. The bottom rung is the frame that did only
# the renderer's own work, it is sharp, and it is what the two launches must share if they reached the same
# resident renderer. The same resampling puts a 32-frame floor within about 1.3 percent of itself and never
# outside the band, while still catching a 15 percent shift essentially every time.
cold_kind, warm_kind_name = LATENCY_LAUNCH_KINDS[0], LATENCY_LAUNCH_KINDS[-1]
agreement_rows = []
for stage_name in sorted({s for s, _ in probe_records}):
    pair = {k: probe_records.get((stage_name, k)) for k in (cold_kind, warm_kind_name)}
    if not all(pair.values()):
        continue
    series = {k: [f["frame_s"] for f in r["frames"]] for k, r in pair.items()}
    floor = {k: float(np.percentile(v, RENDER_STEADY_FLOOR_Q * 100)) for k, v in series.items()}
    rel = abs(floor[cold_kind] - floor[warm_kind_name]) / max(min(floor.values()), 1e-9)
    below = min(int(np.sum(np.asarray(v) <= floor[k])) for k, v in series.items())
    agreement_rows.append({"stage": stage_name, "statistic": f"p{RENDER_STEADY_FLOOR_Q * 100:.0f} frame time",
                           f"floor_after_{cold_kind}_s": round(floor[cold_kind], 4),
                           f"floor_after_{warm_kind_name}_s": round(floor[warm_kind_name], 4),
                           f"median_after_{cold_kind}_s": round(float(np.median(series[cold_kind])), 4),
                           f"median_after_{warm_kind_name}_s": round(float(np.median(series[warm_kind_name])), 4),
                           "frames": min(len(v) for v in series.values()), "frames_at_or_below_floor": below,
                           "relative_difference": round(rel, 4), "tolerance": RENDER_COLD_WARM_AGREE_TOL,
                           "agree": bool(rel <= RENDER_COLD_WARM_AGREE_TOL),
                           f"rungs_after_{cold_kind}": frame_time_rungs(series[cold_kind]),
                           f"rungs_after_{warm_kind_name}": frame_time_rungs(series[warm_kind_name]),
                           "cold_device": pair[cold_kind]["device"]["name"], "warm_device": pair[warm_kind_name]["device"]["name"]})
_thin = [r for r in agreement_rows if r["frames_at_or_below_floor"] < 2]
assert not _thin, f"the floor quantile p{RENDER_STEADY_FLOOR_Q * 100:.0f} rests on fewer than two frames on {[r['stage'] for r in _thin]}, which makes it the cost of one frame rather than of the bottom rung; raise LATENCY_PERSISTENT_FRAMES or RENDER_STEADY_FLOOR_Q"'''

MESSAGE_OLD = '''assert not _bad, "the steady-state frame time does not agree between the cold-cache and warm-cache launches on " + ", ".join(f"{r['stage']} ({r[f'steady_after_{cold_kind}_s']:.3f}s against {r[f'steady_after_{warm_kind_name}_s']:.3f}s, {r['relative_difference'] * 100:.0f} percent apart against a {RENDER_COLD_WARM_AGREE_TOL * 100:.0f} percent band)" for r in _bad) + "; a resident renderer should not care which shader cache it started from, so at least one of these series was still warming and is not a steady-state measurement"'''

MESSAGE_NEW = '''assert not _bad, "the steady-state frame time does not agree between the cold-cache and warm-cache launches on " + ", ".join(
    f"{r['stage']} (floor {r[f'floor_after_{cold_kind}_s']:.3f}s against {r[f'floor_after_{warm_kind_name}_s']:.3f}s over "
    f"{r['frames']} frame(s) each, {r['relative_difference'] * 100:.0f} percent apart against a "
    f"{RENDER_COLD_WARM_AGREE_TOL * 100:.0f} percent band; rungs {r[f'rungs_after_{cold_kind}']} against "
    f"{r[f'rungs_after_{warm_kind_name}']})" for r in _bad) + "; a resident renderer should not care which shader cache it started from, so at least one of these series was still warming and is not a steady-state measurement. The floor is compared rather than the median because these frame times sit on rungs, and the rung occupancy printed above says whether the two launches differ in what the cheapest frame cost or only in how often a frame did extra work"'''

# The helper lives beside the other frame-time reductions rather than in the probe, because it describes a
# recorded series and the sweep reports the same shape from its own frames.
RUNGS_OLD = '''def image_content_metrics('''
RUNGS_NEW = '''def frame_time_rungs(frame_s, gap=0.15):
    """The distinct costs a timed series settled on, and how many frames landed on each.

    Frame times here are not a scatter about a centre: they sit on a ladder whose step is one unit of extra
    work, so the honest summary of a series is which rungs it used and how often. A new rung starts wherever
    consecutive sorted frames are more than `gap` apart in relative terms, which is what separates rungs 54
    percent apart (measured 0.111s, 0.171s and 0.231s) while holding together the jitter inside one, whose
    widest internal step in that measurement was 9 percent. Splitting on gaps rather than on distance from a
    running anchor matters: a single straggler between two rungs would otherwise drag the boundary with it and
    cut the rung above in half.
    """
    ordered = sorted(float(x) for x in frame_s)
    rungs = [[ordered[0]]] if ordered else []
    for previous, t in zip(ordered, ordered[1:]):
        (rungs.append([t]) if t - previous > gap * previous else rungs[-1].append(t))
    return [{"s": round(float(np.median(g)), 4), "frames": len(g)} for g in rungs]


def image_content_metrics('''

SIDECAR_OLD = '''    "regimes": regime_rows, "cold_warm_steady_agreement": agreement_rows,'''
SIDECAR_NEW = '''    "regimes": regime_rows, "cold_warm_steady_agreement": agreement_rows,
    "frame_time_distribution_note": f"frame times on this build sit on a ladder of rungs about 0.060s apart rather than scattering about a centre, so every timed series reports floor_s (the p{RENDER_STEADY_FLOOR_Q * 100:.0f} cost of a frame that did only the renderer's own work) and its rung occupancy alongside the median. The cold-versus-warm agreement bar compares floors, because a median of this distribution falls in the empty space between the bottom two rungs and cannot be estimated at any sample size. What the extra rungs are doing is not established here; the per-frame series in persistent_frames is the evidence for anyone who takes it up",'''


def apply(nbk):
    nbk.sub(FRAMES_OLD, FRAMES_NEW)
    nbk.sub(FLOOR_KNOB_OLD, FLOOR_KNOB_NEW)
    nbk.sub(RUNGS_OLD, RUNGS_NEW)
    nbk.sub(REGIME_OLD, REGIME_NEW)
    nbk.sub(AGREE_OLD, AGREE_NEW)
    nbk.sub(MESSAGE_OLD, MESSAGE_NEW)
    nbk.sub(SIDECAR_OLD, SIDECAR_NEW)
