# Damage revisit: pre-registration v1 (decoy draws, delta-v cap, FINAL registry)

Written 1 Nov 2026, before any run described here. Frozen by the git tag `dmg-prereg-v1` on branch
`ccoffrant/damage-revisit-final`. The FINAL registry files (section 5) are generated from this text by
deterministic tools and frozen by a second tag, `dmg-final-v1`, before the first FINAL mission flies.
Any change after a tag is a new version with its own tag and a dated note in section 6.

Plan bars this serves (`/data/shared/docs/project_alignment.md`): learned benefit l.1908 (>= 10 % more confirmed
actionable anomaly events than the matched scripted policy, paired 95 % CI above 0); sample size l.1966 (100 distinct
episodes per policy and condition, 20 per seed x 5 seeds, >= 1,000 bootstrap resamples).

## 1. Why

On 31 Oct the truth-arm Stage 3 flights gave PPO +15.3 % over nearest-first (S1) with the first decoy order and
+2.1 % with the workstation's decoy order. The two orders hold the same 60 healthy decoys; the train/test split is by
index, so the flown missions carried different test decoys. In the truth arm the coverage mission ends in one of two
places, so the 13 flown starts are really two start positions. Nearest-first ignores cues, so its score is set by how
many decoys lie on its path from those two points. The gain over S1 therefore depends on the decoy draw, and 13
missions from one draw cannot say how much.

## 2. Decoy draws (K = 5)

- **Draw k = 1..5.** 18 fresh healthy decoys (9 on mirror segments, 9 on sunshield layers 1-2), from
  `tools/candidates.py decoys` with `n = 18` and `seed = 700 + k`, the same rules as the Stage 1 decoys (area-weighted,
  >= 1 m from every damage site, revisit pose by the target rules, ranges drawn from the targets' ranges). Keys are
  `K<k>-D<nn>`. Every decoy in a draw is a test decoy: no draw is used for training, tuning or threshold choice.
- **Reference draws.** `W`: the test split of the workstation `stage1/decoys.json` (D042-D059, the decoys of the
  workstation Stage 3 flights). `R`: the test split of the 31 Oct first-flight decoy order (same 60 points, earlier
  decoy-step version). They are reported as references, not as part of the K = 5.
- Per draw, coverage looks per decoy (`tools/looks.py` rule) over the 13 workstation truth Stage 1 missions
  (`missions/t1-*`), as the trained policies' cue pool was built. Shell-route legs from every flown revisit start.
- Tool: `tools/decoy_draws.py` (draws, looks, legs); job `dmg.sh draws`.

## 3. Environment evaluation across draws (`tools/env_draws.py`, job `dmg.sh env-draws`)

- **Policies.** S1 nearest-first; S2 nearest-first with cue >= 0.2 (tau frozen from `policies/eval.json`); S3 cue
  per metre; PPO seeds 50-54 (`policies/policy-seed5{0..4}.pt`, sha256 in section 5). No retraining.
- **Start sets.** `truth`: the two truth-arm revisit start positions (from `missions/t1-*`); `camera`: the four
  test starts of `stage1/starts.json` (indices 6-9).
- **Windows.** T = 1800 s (primary, the 30-min revisit window); T ~ U(1200, 2400) s (secondary).
- **Cues.** Stage 2 detector draws (`tools/train_revisit.py detector_pool`, cue table v1).
- **Episodes.** 4,000 per draw x start set x window, common random numbers across policies (same starts, decoys and
  cues for every policy). Paired bootstrap over episodes, 2,000 resamples, percentile 95 % CI. Gain = mean(PPO, the
  5-seed average) / mean(baseline) - 1.
- **Replay check.** Every flown Stage 3 mission with a revisit phase (workstation `t3-*`, `s3-*`; first flights
  `e3-*`, `d3-*`) is replayed in the environment with its own start position, its 30 candidates, its flown cues and
  its window, with the in-flight feasibility rule of each chooser. Report predicted vs flown attempts and confirmed
  targets per chooser, and the predicted gain on each flown set.
- **Reading rule (fixed now).** The +15.3 % / +2.1 % gap is *explained by the decoy draw* if (a) the replay's
  predicted truth-arm gain vs S1 lies inside the flown 95 % CI for both the W and the R flights, and (b) the
  replay's per-mission confirmed counts match the flown ones with mean absolute error <= 1 site. Otherwise the gap
  is reported as not explained, with what the replay shows. The K = 5 draws then give the expected gain and its
  spread for each start set; the across-draw minimum is reported next to the mean.

## 4. Delta-v-capped evaluation (plan l.1908 envelope)

- **Budget.** Revisit-phase delta-v 1.0 m/s with a 20 % reserve: a candidate is allowed only if
  dv_go + 1.2 x dv_home <= dv_left, in addition to the time rule. The coverage phase (about 13.5 m/s, about 55 min)
  is outside the envelope and is a declared deviation (separate note).
- **Delta-v model.** Per leg dv = c0 + c1 x L (shell-route path, m) + c2 x leg time, least squares on the per-leg
  revisit delta-v of the flown workstation missions (`dv_revisit` at each capture, logged from this version on;
  for already-flown missions, per-mission totals). Model and residuals reported.
- **Environment.** Same draws, policies, start sets and episodes as section 3, T = 1800 s, the Δv mask added. The
  frozen PPO seeds were trained without a Δv budget and see delta-v used = 0 as trained; they are evaluated as they
  are. Scripted choosers apply the same Δv rule.
- **Flown proxy.** Every FINAL mission logs cumulative revisit delta-v at each capture, so the confirmed count within
  the budget (captures while dv_used + 1.2 x dv_home <= 1.0 m/s) is computed for every FINAL mission. This is a
  truncation of choices made without the budget, reported as secondary.

## 5. FINAL registry

- **Starts.** 100 starts `dfin000`-`dfin099`, family `dmg-final-mission-NNN`, from `tools/final_starts.py`: the
  option-a scenario stream functions (`evaluation.scenarios.vector`, offset bound 0.2 m, attitude bound
  0.00872664626 rad, `physical_reset` math as `camera_nav/tools/make_start.py`) under their own family names. None of
  them has been flown or looked at.
- **Cells per arm (truth, camera).** S1 `nearest` on all 100 starts; S2 `threshold:0.2` on all 100; PPO seed 50+j on
  starts 20j .. 20j+19 (j = 0..4). 300 missions per arm, 600 in all.
- **Per start i.** Decoy draw k = 1 + (i mod 5). Candidate file: the 15 targets plus 15 of draw k's 18 decoys,
  chosen with `numpy.random.default_rng(10000 + i)`. Cues at RETURN from the Stage 2 detector (cue table v1), cue
  seed 0 (`detect.seed_for(start, 0)`). Revisit window 1800 s. Camera arm: FAST raster, floods 3e6, nav detector
  dr-v2, as `configs/queue-stage3.txt`.
- **Primary metric.** Damage targets confirmed by revisit per mission (`confirmed` in `tools/pairs.py`), scored
  truth-side by the Stage 1 rule. Pairs: (PPO, S1) and (PPO, S2) on the same start. A pair counts only if both
  missions reached the revisit phase; excluded pairs are counted and reported.
- **Effect and CI.** Gain = sum(PPO) / sum(comparator) - 1 over used pairs; paired bootstrap over starts, 10,000
  resamples, percentile 95 % CI. Also per seed and per decoy draw.
- **Decision rule.** If PPO vs the matched scripted policy is >= +10 % with the CI lower bound > 0, it is the G3-19
  learned-benefit result. Both S1 and S2 are matched scripted policies (same candidates, cues, window and
  feasibility rule); the result names each comparator that passes, and the headline is the weaker of the two. If
  neither passes, it is reported as a negative finding with a diagnosis (plan l.2271).
- **Arms.** The truth arm is an oracle-state result and is labelled so; it is not the sensor-driven result
  (plan l.2050). The camera arm is the sensor-driven result; it flies at scale only on hardware Arthur approves.
- **Secondary.** Confirmed including incidental resolutions; decoys visited per mission and per revisit-hour
  (false-alert revisits); revisit delta-v; the in-budget count of section 4; keep-out entries; minimum clearance;
  home error; coverage outcome (stop reason).
- **Frozen inputs (sha256).**

  | Input | sha256 |
  |---|---|
  | `policies/policy-seed50.pt` | 2ed2305661089e0e7ecd1b2eb9375b64d5646c5df7c23d855f2c2fed336f88b0 |
  | `policies/policy-seed51.pt` | 1899a30d7353e842ac74cfaaad3fe74011f7ae7a65c76108a59b9931ed393a48 |
  | `policies/policy-seed52.pt` | 5de75032da153af2de4818e405d583e32a1318e5c7a49152a4a01bc318750239 |
  | `policies/policy-seed53.pt` | 5ffc65681e1e177710d394df91bac0d43443a3e64b13b3011d5263da8d182443 |
  | `policies/policy-seed54.pt` | 7ce1e4ae351fa36fb7f24075b16203e56dc3bfe0baaa962da7fbd519913c2ccc |
  | `detector/v1/cue_table.json` | f1b803916324c055ec88e18fcfff96e82207dec364e50b67b5d18b068dfb07d5 |
  | `detector/looks.json` | 03b043f51a3e4c40928c2708e5906c8134b88a06dac2a4ae5cbbbeef1a524790 |
  | `stage1/targets.json` | 0b8685b359da4ca5219991e317aaaecb5b21d8ea4ab30b34cc1f039e97ece7c3 |
  | `stage1/decoys.json` | 485c51afc0d1e693b230f1bc7baa3793dbb714533cd93545ed0042722f25bf13 |
  | `stage1/travel.json` | 2dd2ad8c800329b5edbc8ec134176568489f52b1299372144a852e2da5bf2ede |

  The draw files, start configs, candidate files and queue lines get their hashes in `final/registry.json`
  (tag `dmg-final-v1`).

## 6. Changes after tagging

Recorded before the FINAL tag `dmg-final-v1`; none changes an analysis or a decision rule.

- 1 Nov. **Candidate rows carry the decoy's host region.** The candidate files of the earlier Stage 3 flights
  (`tools/cues.py`) had no `region`, so `dmg/detect.py` drew every decoy's cue from the sunshield healthy pool,
  mirror decoys included, while the environment (`train_revisit.detector_pool`) used each decoy's own region. FINAL
  candidate files (`tools/final_registry.py`) include `region`, so flight and environment draw from the same pool.
  The replay of section 3 uses the cues as flown, so it is unaffected.
- 1 Nov. **Delta-v model.** The environment's leg time is linear in L (t = a + b L), so the c2 x leg-time term of
  section 4 cannot be separated from c1 and is dropped: dv = c0 + c1 x L.
- 1 Nov. **Draws run on the CPU lane** (`DMG_DEVICE=cpu` for the occlusion test). Same computation.
- 1 Nov. **Retreat path.** `RevisitPhase.abort` and `dmg.mission --inject-abort-s` were added for the injected-trigger
  test. No FINAL mission sets the flag; nominal flights are unchanged (`tests/test_abort.py`, `tests/test_firewall.py`).
