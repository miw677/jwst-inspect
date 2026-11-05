"""w50: a frame is judged by whether it holds sunlight, not by its average brightness.

`semantic_view` was rejected three times over with a display mean of 1.54 against a bar of 2.0, while its own
radiometry said 1.7 percent of its pixels carried direct sunlight. Both numbers are correct. Only one of them
is about whether the picture came out.

A frame of a spacecraft in space is mostly empty sky, so its mean is dominated by how much of the frame the
subject happens to occupy. Change the framing margin, the field of view, or the azimuth and the mean moves
without anything about the render changing. That is why six of the eleven capture jobs already carried
`"min_mean": 0.0`: every job the bar inconvenienced was exempted from it, one at a time, until the bar applied
to whichever jobs had not yet failed. A bar with six exemptions is not measuring what it claims to.

The quantity that does answer the question is already computed for every frame. `measure_hdr` reports the
fraction of pixels above `lit_radiance_floor`, a radiance derived from the run's own lighting model, and its
docstring already says it is "the number that says whether a dark frame is a lighting failure or a correct
picture of a body whose far side is in shadow". The frames of this run say the same thing:

    material_plates   0.1082      the reoriented swatches, fully lit
    mdl_pair          0.0562      the four comparison plates
    semantic_view     0.0168      the subject against empty sky, rejected by the mean
    the black frames  0.0000      no pixel anywhere above the floor

Zero against 0.0168 is not a close call, and it is the same zero for every black frame this notebook has
produced: a scene that did not load, a product the path tracer never primed, a swatch turned away from the Sun.
The floor goes at 0.002, an order of magnitude below the dimmest real frame and an order of magnitude above
nothing at all, and it applies to every path-traced job with no exemptions.

The obfuscated `chr(108) + chr(105) + ...` spelling of "lit_fraction" in the warning goes too. It was written
to keep the literal out of a string another edit was matching on, and it has outlived that edit.
"""

# ---------------------------------------------------------------- the bar, and where it came from
KNOB_OLD = '''CAPTURE_MIN_MEAN = knob("CAPTURE_MIN_MEAN", 2.0, float)'''
KNOB_NEW = '''CAPTURE_MIN_LIT_FRACTION = knob("CAPTURE_MIN_LIT_FRACTION", 0.002, float, units="fraction of pixels",
                                source_note="a path-traced frame is accepted when this fraction of it is above the run's own sunlit radiance floor. Measured on this scene set: the reoriented material swatches 0.1082, the MDL comparison plates 0.0562, the semantic view of the subject against empty sky 0.0168, and every black frame this notebook has produced 0.0000, whatever produced it. The floor sits an order of magnitude below the dimmest real frame and separates it from nothing at all by construction. It replaces a mean over the whole frame, which measured how much of the frame the subject filled rather than whether it rendered, and which six of eleven jobs had already been exempted from one at a time")'''

REQUIRED_OLD = '''for required in ("min_mean", "updates_between", '''
REQUIRED_NEW = '''for required in ("min_lit_fraction", "updates_between", '''

CFG_OLD = '''min_mean = float(CFG["min_mean"])'''
CFG_NEW = '''min_lit_fraction = float(CFG["min_lit_fraction"])'''

GATE_OLD = '''                        job_min_mean = float(job.get("min_mean", min_mean))
                        if job["mode"] == "pt" and mean < job_min_mean:
                            frame_ok = False
                            print(f"WARN: capture {name} frame {i} attempt {attempts} came out empty (display mean {mean:.2f}, lit fraction {frame_radiometry.get(chr(108) + chr(105) + chr(116) + chr(95) + chr(102) + chr(114) + chr(97) + chr(99) + chr(116) + chr(105) + chr(111) + chr(110), 0):.4f})", flush=True)
                            break'''
GATE_NEW = '''                        job_min_lit = float(job.get("min_lit_fraction", min_lit_fraction))
                        lit = float(frame_radiometry.get("lit_fraction", 0.0))
                        if job["mode"] == "pt" and lit < job_min_lit:
                            frame_ok = False
                            print(f"WARN: capture {name} frame {i} attempt {attempts} came out empty: {lit:.4%} of its pixels "
                                  f"are above the {frame_radiometry.get('lit_radiance_floor_w_m2_sr', 0.0):.3g} W/m2/sr sunlit floor, "
                                  f"against a bar of {job_min_lit:.4%} (display mean {mean:.2f}, brightest {frame_radiometry.get('linear_max', 0.0):.4g})", flush=True)
                            break'''

FAIL_OLD = '''raise SystemExit(f"ERROR: capture {name} frame {i} still empty after {attempts} attempts; failing loudly instead of accepting partial output")'''
FAIL_NEW = '''raise SystemExit(f"ERROR: capture {name} frame {i} carries no sunlit pixels after {attempts} attempts, so nothing in it is lit by the scene's own Sun; failing loudly instead of accepting partial output")'''

# ---------------------------------------------------------------- and the exemptions go with it
DEFAULTS_OLD = '''"min_mean": CAPTURE_MIN_MEAN, "updates_between": CAPTURE_UPDATES_BETWEEN,'''
DEFAULTS_NEW = '''"min_lit_fraction": CAPTURE_MIN_LIT_FRACTION, "updates_between": CAPTURE_UPDATES_BETWEEN,'''

EXEMPTION_OLD = ''', "min_mean": 0.0'''
EXEMPTION_NEW = ''''''


def apply(nbk):
    nbk.sub(KNOB_OLD, KNOB_NEW)
    nbk.sub(REQUIRED_OLD, REQUIRED_NEW)
    nbk.sub(CFG_OLD, CFG_NEW)
    nbk.sub(GATE_OLD, GATE_NEW)
    nbk.sub(FAIL_OLD, FAIL_NEW)
    nbk.sub(DEFAULTS_OLD, DEFAULTS_NEW)
    jobs = nbk.find("presentation_jobs = [")
    exemptions = nbk.nb.cells[jobs].source.count('"min_mean": 0.0')
    assert exemptions == 6, (
        f"the job list carries {exemptions} display-mean exemptions rather than the 6 this module was written "
        "against; the count is the evidence that the bar was not believed, so it is checked rather than assumed")
    nbk.edit_at(jobs, EXEMPTION_OLD, EXEMPTION_NEW, count=5)
    nbk.edit_at(jobs, '''     "min_mean": 0.0, "target_class"''', '''     "target_class"''')
    # The one exemption that survives, because it is the only one with an argument behind it. The factorial
    # varies the lighting regime across its cells on purpose, so how much of a cell is sunlit is the quantity
    # the experiment is measuring rather than a precondition it has to meet. The others were exemptions from a
    # bar that did not fit the picture; this is a cell whose darkness is the result.
    nbk.sub('''           "phase_angle_deg": VIEW_PHASE_ANGLE_DEG, "min_mean": 0.0}''',
            '''           "phase_angle_deg": VIEW_PHASE_ANGLE_DEG,
           # The factorial's dim lighting regimes are levels of its own design, so the sunlit fraction of a cell
           # is this experiment's measurement rather than a bar it has to clear. Every other job takes the bar.
           "min_lit_fraction": 0.0}''')
