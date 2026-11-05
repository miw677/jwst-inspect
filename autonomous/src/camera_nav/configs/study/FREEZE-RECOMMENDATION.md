# Freeze recommendation, Option A study

31 Oct 2026 · Claude, for Christian · **Adopted 31 Oct as written, except that the PT-trained mission arm is declared at the freeze (see `PREREGISTRATION.md`).** Design: plan Revision 2 (31 Oct). Evidence: the development log of 29–31 Oct (kept outside the repo).

## Summary

| # | Decision | Recommendation | Confidence |
|---|---|---|---|
| 1 | Detector for the flown stack | **detector-dr-v2** | High |
| 2 | Optional fail-soft rules | **On**: `--hold-aim center` + `--skip-view-after-backoff` (with the 31 Oct RETURN fix), always together | Medium-high |
| 3 | Faster uncertainty growth while blind | **No change**; report as the main caveat | Medium |
| 4 | Safety definition | **2.0 m bounding sphere** (flight rule) primary; real-mesh clearance and the team's 5 m proposal reported | High |
| 5 | Starts | **final001–009 + extension final010–019** (19 unexposed) headline; final000 reported as exposed | Medium-high |
| 6 | Noise floor | PT repeats on 2 starts and FAST repeats on 2, drawn by a seed recorded at the freeze | High |
| 7 | Reproduction tolerance | FAST: identical outcome on the same GPU model and driver. PT: same outcome class, captures within the PT-repeat spread (or ±10%) | Medium-high |
| 8 | PT condition (renderer check L0) | PT128 + OptiX denoiser (see the L0 result below; the fallback was decided on 31 Oct) | — |
| 9 | Matched detectors for the L1 2×2 | New matched FAST- and PT-trained pairs, 2 seeds each, same 12,000 poses, same budget and recipe | High |
| 10 | Freeze smoke test | All 12 FAST DEV starts with the tagged code before any FINAL flight | High |

## Evidence

**1. Detector: detector-dr-v2.**

- **PT DEV flights with v2:**

  | Date | Settings | HOME |
  |---|---|---|
  | 29 Oct | No guard | 3/5 |
  | 30 Oct | Guard | 5/5 |
  | 30 Oct | Guard + optional rules, 7 new starts | 7/7 |

  With the guard, 12/12 returned HOME.
- **v1 on PT:** dev000 NAV_ABORT at 1,453 s with 7 captures (its only PT flight).
- **At the poses where v1 lost the vehicle:** correct detections 1–2 for v1, 5–7 for v2.
- **FAST:** v2 is as good as v1.
- **Caveat (disclosed):** v2's randomization was designed after looking at a PT DEV flight. So PT DEV flights are validation for v2, not a test. FINAL starts are unseen, and v2 never trained on PT pixels.
- **R2P comparability:** the L1 2×2 uses a separate matched pair (item 9), not v2.

**2. Optional rules: on, both together, with the RETURN fix.**

- **FAST, guard alone:** 10/12 HOME. Both failures (dev001, dev008) are the same blind transit at view 52.
- **FAST, guard + both rules:** both HOME, 59 captures, normal clearance (2.56 / 2.54 m), 0 dangerous frames. No regression on the other ten: all 12 FAST repeats HOME, 55–60 captures, 0 dangerous frames, minimum logged clearance 2.44–2.58 m.
- **PT, 7 new starts:** 7/7 HOME. The rules fired on 3 flights, including dev010 at view 52 in PT.
- **Hold-aim alone is harmful:** 27 blind approach cycles, clearance down to 2.11 m. So the two rules go together.
- **Flaw found and fixed:** on dev009 the skip override chose RETURN (46 captures, early HOME). Fixed and unit-tested, but not yet flown. Item 10 covers this.
- **Risk:** the rules change behaviour only after a guard back-off, which happened on 3 of 7 PT flights and 2 of 12 FAST flights.

**3. Uncertainty growth while blind: no change.**

- **Filter calibration** (179k samples, 30 DEV flights):
  - While tracking: median error/σ 0.72 (honest 0.89); 3% of samples beyond 2σ (honest 0.7%).
  - After 50–70 s blind: median 1.0; 6–7% beyond 2σ. PT 17–25% at 40–60 s, a small sample.
  - Worst case on 30 Oct: PT dev006 at 0.41 m error with σ 0.12 m.
- **Why not change it now:**
  - Every guarded flight stayed safe: logged clearance ≥ 2.25 m, real clearance ≥ 3.4 m on all 30 archived flights.
  - A filter change needs a new validation round (about 1 day) and would likely cut captures, because σ would hit the 0.25 m validity limit sooner.
- **If you prefer to fix it:** test inflation factors on DEV replay and FAST DEV flights in parallel with L0/L1. This moves the freeze by about 1 day.

**4. Safety definition.**

- **Primary: the 2.0 m bounding-sphere rule the PPO's views were built for.** No truth-monitor stop in any guarded flight.
- **Real shape-to-mesh distance:** 3.41–5.53 m on the 30 archived flights, and 4.06–5.51 m on the 19 candidate-settings flights of 30 Oct. That is 1.4–3.3 m more than the bounding-sphere clearance.
- **The team's proposed 5 m shape-to-shape minimum** (`/data/shared/docs/project_alignment.md`) would be missed by most missions (about 4.1 m at the sunshield edge). We report it rather than adopt it, because adopting it would mean re-planning the views. **Worth raising with the team.**

**5. Starts.**

- Registered starts are within 0.2 m and 0.5° of HOME. Missions differ by noise stream and the PPO decisions that follow.
- With 10 pairs, an exact McNemar test can only detect large success gaps. PT DEV success is already high (12/12 with the guard), so the mission comparison will rest mostly on continuous outcomes: captures, targets, clearance, navigation error, fail-soft time. 19 pairs give tighter bootstrap intervals.
- The extension uses the registered formula (family `final-mission-010…019`, same version and root). It is declared at the freeze, before any rendering.
- Cost: about 4–5 GPU-hours per start for the PT arm.

**6. Noise floor.**

- FAST is bit-identical on the same hardware (dev001-cf = dev001-hs, dev008-cf = dev008-hs).
- PT is not: GPU arithmetic differences change PPO decisions.
- A PT repeat on 2 starts measures the PT spread. FAST repeats on 2 starts confirm determinism. Truth is the state-only null control: no renderer in its loop.

**7. Reproduction tolerance.**

- Based on item 6.
- Truth and FAST must match exactly on the same GPU model and driver. Across hardware: same outcome class, captures ±2.
- PT: same outcome class, captures within the PT-repeat spread (or ±10% if that is smaller).

**8. PT condition: PT128 + OptiX denoiser, as the original iteration-2 PT arm.**

L0 check, 30 Oct (8 fixed DEV poses from PT dev009: 4 with ≥ 20 landmarks, 4 hard ones with 6–7; `tools/qualify_pt.py`, results in `r2p/l0/qualify.json`):

- **Option B image criteria vs PT2048: pass on 3/8 poses.** Body RGB MAE 1.1–3.1 counts (limit 2), P99 8–41 (limit 20), body HDR 0.1–6.0% (limit 5%). This is the same kind of failure Option B had at 256 → 512 spp.
- **Detector outputs (the gate for this study): stable.**
  - The set of correct landmarks overlaps PT2048 at a median Jaccard of 0.97 (0.77–1.0).
  - Median pixel shift of shared landmarks is 0.06–0.36 px.
  - "Enough landmarks for a consensus fix" agrees on 8/8 poses.
- **On hard frames, PT2048 finds 1–3 more correct landmarks** (13 vs 10, 7 vs 6, 30 vs 27; one pose 33 vs 35). So part of a measured FAST–PT gap on dark frames may be sample noise rather than the renderer.
- **PT128 independent reset repeat: bit-identical** (Jaccard 1.0, RGB MAE 0.0). PT rendering is deterministic on the same hardware, so mission-to-mission PT variation comes from elsewhere.

Decision already taken (31 Oct fallback): PT128 stays the declared condition, and the image-criteria failure is reported. **Proposed addition (about 2 GPU-hours):** in L1, render 200 FINAL frames (100 hard, 100 easy) at PT2048 as well. That measures how much of the perception gap is sample budget, the same question the workstation's fidelity-gap notebook asked.

**9. Matched detectors (L1).**

- **Data:** 12,000 random poses (seeds 21, 22; 11–25 m; never study routes). Each pose is rendered in FAST and PT with the same floodlight gain, the same geometric labels and the same 5% DEV split.
- **Training:** both detectors start from the original flown detector (sha e404630e…, the start of detector-fl-v1).
  - Exactly 25,000 updates each, the same as fl-v1's 90 minutes, budgeted by step count so machine load cannot unbalance them.
  - lr 1e-3, batch 8, photometric augmentation only (no FAST-specific randomization).
  - 2 training seeds per domain. Frames are sorted, so a seed gives the same frame order in both domains.
  - Selection on own-domain DEV (the same 400 DEV poses).
- This is Option B's design: training domain × evaluation domain, paired seeds, matched budget, own-domain selection.
- **One asymmetry, disclosed:** the start checkpoint was trained on FAST images (iteration 2). Option B used random initialisation, but this detector's architecture has no surviving source, so training from scratch is not practical.
- **Done 30 Oct.** Four detectors, 110–116 min each, selected at epochs 16–18 of 18. DEV check on 611 random DEV poses (not FINAL), share of frames with ≥ 6 correct landmarks:

  | Detector | FAST images | PT images |
  |---|---:|---:|
  | FAST-trained, seed 1 / 2 | 84.3 / 84.1% | 49.6 / 53.5% |
  | PT-trained, seed 1 / 2 | 47.3 / 44.4% | 83.3 / 82.8% |
  | detector-dr-v2 (flown) | 84.1% | 73.5% |

  The pair behaves as a matched pair should: each is about equally good on its own renderer and loses about half its correct landmarks on the other. The FINAL 2×2 is the pre-registered measurement; this is a check that the detectors are usable.

**10. Freeze smoke test.**

- Tag the code, then fly all 12 FAST DEV starts (about 1.5 h).
- Expect HOME on all, and identical results where the fix does not apply.
- This also flight-tests the RETURN fix wherever an override happens.

## Team context worth knowing (from the workstation)

- **Team schedule:** locked evaluation 16–27 Nov, results frozen 30 Nov, final delivery 10 Dec. Our plan finishes around 9–11 Nov.
- **Team R2P rules:** pairing, noise floor, null control, bootstrap ≥ 1,000 resamples, ≥ 100 episodes per condition. We meet all but the 100 episodes. 100 PT missions would need about 430 GPU-hours, and the shortfall is disclosed.
- **Option A's status in the team log:** a Codex shutdown log of 28 Oct records Option A as cancelled and archived. The team decision log (last entry 27 Oct) does not record either the pause or this restart. You may want to log the restart with the team.
- **Policy-level metrics:** the team's (coverage, standoff error, safety violations, abort rate, relative velocity) are added to the mission metrics so our numbers line up with Team 3's runner.
