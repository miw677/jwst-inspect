"""w52: an orbit is judged as an orbit, because half of one is meant to be dark.

w50 replaced a frame's average brightness with the fraction of it carrying direct sunlight, which is the right
quantity and was applied at the wrong scale. `turntable_clean` carries the camera through 360 degrees around a
spacecraft while the Sun stays where the ephemeris puts it, so the far side of that orbit looks at the unlit
side of the subject on purpose. Its first frame came back with 0.0369 percent of its pixels sunlit against a
bar of 0.2, and the bar was right about the number and wrong about what it meant: that frame is a correct
picture of a body in shadow, which is the distinction `measure_hdr` was written to make in the first place.

The frames of this run put the two apart:

    hero, same stage, azimuth 35     0.65 percent sunlit
    turntable_clean, frame 0         0.0369 percent sunlit
    every black frame, any cause     0 percent sunlit, exactly

Nothing that failed for a real reason has ever landed between the dark side of an orbit and zero. So the bar
moves to the scale it belongs at. A frame is rejected when nothing in it clears the sunlit floor at all, which
is every black frame this notebook has produced and no frame of a body in shadow, because a body in shadow
still catches earthshine and the star dome. A job is rejected when its brightest frame does not clear the
fraction, which is the statement that a lit scene was lit somewhere in the series. For a one-frame job the two
are the same sentence, so nothing about the jobs already passing changes.

The per-frame retry stays where it was, on the empty frame, because that is the transient it was written for:
a product that has not primed returns zeros and returns pixels on the next attempt. An orbit's dark side does
not improve on a second try and is no longer asked to.
"""

FRAME_GATE_OLD = '''                        job_min_lit = float(job.get("min_lit_fraction", min_lit_fraction))
                        lit = float(frame_radiometry.get("lit_fraction", 0.0))
                        if job["mode"] == "pt" and lit < job_min_lit:
                            frame_ok = False
                            print(f"WARN: capture {name} frame {i} attempt {attempts} came out empty: {lit:.4%} of its pixels "
                                  f"are above the {frame_radiometry.get('lit_radiance_floor_w_m2_sr', 0.0):.3g} W/m2/sr sunlit floor, "
                                  f"against a bar of {job_min_lit:.4%} (display mean {mean:.2f}, brightest {frame_radiometry.get('linear_max', 0.0):.4g})", flush=True)
                            break'''
FRAME_GATE_NEW = '''                        job_min_lit = float(job.get("min_lit_fraction", min_lit_fraction))
                        lit = float(frame_radiometry.get("lit_fraction", 0.0))
                        # Nothing at all, rather than not enough. The far side of a turntable's orbit is the
                        # unlit side of the subject and is meant to be dark; it still carries earthshine and the
                        # star dome, so it is never exactly nothing. A frame that is exactly nothing is a frame
                        # that did not render: an unprimed product, a scene that did not load, a swatch turned
                        # away from the Sun. Whether the series as a whole carries light is asked once, below,
                        # of the whole series.
                        if job["mode"] == "pt" and job_min_lit > 0 and lit <= 0.0:
                            frame_ok = False
                            print(f"WARN: capture {name} frame {i} attempt {attempts} came out empty: not one pixel is above "
                                  f"the {frame_radiometry.get('lit_radiance_floor_w_m2_sr', 0.0):.3g} W/m2/sr sunlit floor "
                                  f"(display mean {mean:.2f}, brightest {frame_radiometry.get('linear_max', 0.0):.4g})", flush=True)
                            break'''

SERIES_GATE_OLD = '''    written_digests = [r["frame_digest"] for r in frame_records if r.get("frame_digest", "").startswith(tuple("0123456789abcdef"))]'''
SERIES_GATE_NEW = '''    # The bar on the series: somewhere in it, the scene was lit. A single frame answers this on its own, and a
    # 360 degree orbit answers it with whichever frame faces the Sun, which is the only frame of an orbit that
    # can. Reported with the azimuth it happened at, because that is what a reader checks it against.
    job_min_lit = float(job.get("min_lit_fraction", min_lit_fraction))
    if job["mode"] == "pt" and job_min_lit > 0 and frame_records:
        lit_by_frame = [(float(r["radiometry"].get("lit_fraction", 0.0)), r["az_deg"]) for r in frame_records if r.get("radiometry")]
        brightest_lit, brightest_az = max(lit_by_frame) if lit_by_frame else (0.0, None)
        assert brightest_lit >= job_min_lit, (
            f"job {name} rendered {len(frame_records)} frame(s) and the most sunlit of them, at azimuth {brightest_az}, "
            f"has {brightest_lit:.4%} of its pixels above the sunlit floor against a bar of {job_min_lit:.4%}. An orbit is "
            f"allowed a dark side, but not a dark side all the way round: nowhere in this series is the scene lit")
    written_digests = [r["frame_digest"] for r in frame_records if r.get("frame_digest", "").startswith(tuple("0123456789abcdef"))]'''

SIDECAR_OLD = '''                   "frames": frame_records}, f, indent=2)'''
SIDECAR_NEW = '''                   "illumination": {"min_lit_fraction_bar": float(job.get("min_lit_fraction", min_lit_fraction)),
                                    "lit_fraction_by_azimuth": [[r["az_deg"], r["radiometry"].get("lit_fraction", 0.0)] for r in frame_records if r.get("radiometry")],
                                    "note": "the bar is on the brightest frame of the series, not on each frame: an orbit at a fixed Sun looks at the unlit side of the subject for part of its turn, and that frame is a correct picture rather than a failed one"},
                   "frames": frame_records}, f, indent=2)'''

FAIL_OLD = '''raise SystemExit(f"ERROR: capture {name} frame {i} carries no sunlit pixels after {attempts} attempts, so nothing in it is lit by the scene's own Sun; failing loudly instead of accepting partial output")'''
FAIL_NEW = '''raise SystemExit(f"ERROR: capture {name} frame {i} is empty after {attempts} attempts: not one of its pixels is above the sunlit floor, which is what an unrendered frame looks like rather than what a shadowed one does; failing loudly instead of accepting partial output")'''


def apply(nbk):
    nbk.sub(FRAME_GATE_OLD, FRAME_GATE_NEW)
    nbk.sub(SERIES_GATE_OLD, SERIES_GATE_NEW)
    nbk.sub(SIDECAR_OLD, SIDECAR_NEW)
    nbk.sub(FAIL_OLD, FAIL_NEW)
