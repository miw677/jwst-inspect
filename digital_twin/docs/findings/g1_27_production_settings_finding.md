# G1-27 Production Settings Finding

- **For:** Justin Wei, reviewer of G1-27 and the recipient of its October 23 handoff; Arthur Perotti (`apmc5`), delivery owner.
- **From:** our team (Digital Twin), task card [G1-27](http://jwst-ws:3970/gittemu/task/G1-27), owner Sarthak Baral.
- **Settings:** `config/render/production_settings_v1.yaml`, status candidate for October 23.

The production settings candidate left two decisions to G1-27: the firefly filter and denoiser, and the sample count. We measured both under each target's flight-reachable evaluation preset, found and fixed a capture defect on the way, and read every frame again with a committed audit before settling them. Exposure stays open.

## Contents

- [1. Answer](#1-answer)
- [2. What Was Run](#2-what-was-run)
- [3. A Capture Defect And Its Fix](#3-a-capture-defect-and-its-fix)
- [4. Firefly Filter And Denoiser](#4-firefly-filter-and-denoiser)
- [5. Sample Count](#5-sample-count)
- [6. What The Delivered Frames Show](#6-what-the-delivered-frames-show)
- [7. Cost Envelope](#7-cost-envelope)
- [8. Limits](#8-limits)
- [9. Evidence](#9-evidence)

## 1. Answer

- **Firefly filter: off.** Under JWST's `sunshield_backlit` the default filter discards a median 57 percent of the spacecraft's light at matched samples, real light that 512 samples confirm, and turning it off costs nothing per frame. Under Roman's `grazing_relief` it discards about 4 percent.
- **Denoiser: on.** Turning it off adds a few percent of light and leaves the delivered frames noisier.
- **Samples: 128.** 512 samples move the median by a few percent at eight times the render time; per view the change is larger only on near-black views, where two runs at 128 already disagree.
- **Exposure: open.** At the calibrated exposure, at least three quarters of the spacecraft is pure black in 8 of JWST's and 7 of Roman's 12 shipped validation renders under these presets, and in 6 and 5 of our mission-scene frames; turning the firefly filter off brings ours to 3 and 4, which does not fix it.
- **Capture defect, fixed:** capturing `HdrColor` beside rgb turned the delivered rgb linear without any setting saying so; `capture_suite` now renders `HdrColor` on its own render product and records the encoding of every frame that carries both, judged over lit pixels so near-black frames are decided too. The defect reached 96 sealed attempts and 2 sealed defect folders, 32,892 frames, not the four first listed; of the 8,440 frames whose record kept `HdrColor`, 7,548 are linear (section 3).

## 2. What Was Run

- **Instrument:** `floodlight_attribution_v1` (protocol `research/studies/render_fidelity_regression/protocols/floodlight_attribution_v1.md`, revisions of October 20 and 21) through the mission scene v3, healthy, with the inspector's lights on and off, at each release's 12 declared views and calibrated exposure: JWST v2 under `sunshield_backlit` (0.000977 s) and Roman v4 under `grazing_relief` (0.000488 s).
- **First runs, five arms:** reference, firefly filter off, firefly filter and denoiser off, 512 samples, and firefly filter off at 512 samples. JWST job 24685 (attempt `b34a0c`), green 4 of 4; Roman job 24686 (attempt `538589`), every capture complete, FA-03 failed on an all-zero eight-bit `mirror_closeup` that section 3 explains.
- **Reruns under the fix, three arms at 128 samples:** JWST job 24986 (attempt `d069b0`) and Roman job 24987 (attempt `b44053`) at commit `f3b5f984`, both green 4 of 4. They deliver correctly encoded eight-bit frames; the 512-sample evidence stays with the first runs, read on `HdrColor`, which the defect did not touch.
- **Reruns on the merged head, under the lit-pixel encoding check:** JWST interactive job 25941 (attempt `6f3fb6`) and Roman job 25942 (attempt `7f4e8f`) at commit `965b40ed`, the same three arms, settings and exposure, both green 4 of 4 in 26 minutes; they reproduce the first reruns' frames (the audit's spacecraft means and mostly-black counts agree view for view).
- **Audit:** `tools/frame_audit.py` reads the runs' raw buffers on the device: the spacecraft (labelled, finite-depth pixels) in each delivered and unclipped frame, every arm pair at matched settings, each frame's recorded encoding and the lit-pixel encoding of its stored buffers, the mostly-black share, and the reference frames against the golden sets. Job 24997 read the first four runs; job 26011 reads all six from their sealed records. An independent re-reading with another library agrees with it to 0.0000 of 255 on delivered means and reproduces the notebook's own readings within 1.1e-04 relative.

## 3. A Capture Defect And Its Fix

- **Symptom:** the first runs' eight-bit frames read about twice as dark as the published validation renders of the same views and exposure. The Kit contract, tone mapping, lights and materials were identical, and the release root rendered with the run's own contract read the same as the mission scene (job 24976), so the scene was not the cause.
- **Cause:** with `HdrColor` attached to the rgb render product, rgb is the clipped linear colour (mean difference 0.0003 from clip(HdrColor)) while `/rtx/post/tonemap/enableSrgbToGamma` reads back true. The attach order does not matter; rgb alone is gamma-encoded and matches the golden frame within 0.0008 (job 24982).
- **Fix:** `HdrColor` renders on its own render product, created with `force_new`, because Replicator 1.13.36 otherwise returns the existing product for the same camera and resolution (job 24983 showed the reuse). With it, rgb matches the golden frame within 0.0006 and srgb(clip(HdrColor)) within 0.0003, and `HdrColor` itself agrees with the shared-product capture within 6.3e-05 (job 24985).
- **Check:** every frame carrying both buffers records `rgb_encoding`, and a linear rgb under declared gamma fails the frame; the old layout, forced with `DT_CAPTURE_HDR_SEPARATE_PRODUCT=0`, is refused (job 24984). The first version of the check averaged over the whole frame, background included, so the reruns recorded 74 frames srgb and 94 undetermined: the near-black views the exposure item is about passed unjudged.
- **The check now judges lit pixels:** both distances run over pixels whose clipped linear colour exceeds `DT_CAPTURE_RGB_ENCODING_LIT_FLOOR` (0.004 of full scale), a frame with fewer than `DT_CAPTURE_RGB_ENCODING_MIN_LIT_PX` (64) lit pixels stays undetermined, and only a tone mapper in `DT_CAPTURE_RGB_ENCODING_LINEAR_OPS` (`Linear (Off)`) is judged, since under any other operator rgb is not the encoded `HdrColor`; the record carries the lit share and the reason. On the same stored buffers it decides 161 of the reruns' 168 frames (all 84 JWST frames sRGB; 77 Roman frames sRGB and 7 undetermined with 0 or 1 lit pixels), and it judges the first runs' shared-product frames linear, 132 of 132 JWST and 121 of 132 Roman. The head reruns record the same split in their sidecars.
- **Every sealed capture the defect reached:** `tools/hdr_shared_product_census.py` reads all 70,562 sealed sidecars and keeps those with both rgb and `HdrColor`, sRGB declared and no recorded encoding: 96 attempts in 18 experiments plus this request's 2 sealed defect folders, 32,892 frames. Where the record kept `HdrColor` (8,440 frames) the lit-pixel check judges 7,548 linear, 105 sRGB and 787 undetermined; the other 24,452 frames, 22,324 of them `anomaly_scene_combined_v1`, kept rgb only and cannot be judged from the record. The largest confirmed groups are `raster_tradeoff_v1` (2,251 linear of 2,489), `damage_detection_v1` (1,414 of 1,466), `anomaly_scene_perforation_v2` (1,082) and `anomaly_scene_tear_v1` (900); `lane_fixtures_v1`, `lane_explainer_v1`, `flight_epoch_replay`, `shadow_proof_v1`, `paired_replay_v1` and the inspector builds are in the list too.
- **What the published releases carry from them:** 19 affected attempts are cited by the `jwst_anomaly_scenes` v2 and v3 release specs and 16 by v1. Those releases ship damage masks (1,452 arrays in v3), which the encoding does not touch, but their 12 preview figures and 30 atlas images are drawn from these captures, and the G1-12S visibility verdicts measured eight-bit contrast on their rgb. Whether any visibility label changes when contrast is read on gamma-encoded frames is open for the anomaly-scene owner; `fault_pack` v3 and the anomaly scenes are not re-run here.

## 4. Firefly Filter And Denoiser

Spacecraft light on the unclipped colour, lights off, each arm against another, per view (`pairs.csv` of job 24997):

- **Filter off against on at 512 samples:** JWST median +134 percent (+35 to +815), all 12 views above +10 percent; Roman median +4.1 percent (-3.2 to +681), 4 views above +10 percent.
- **Filter off against on at 128 samples:** JWST median +171 percent (+46 to +1,028); Roman +6.4 percent (+0.6 to +750). That the effect holds at four times the samples shows it is light the filter removes, not sampling noise.
- **Denoiser off against on, filter off:** JWST median +4.8 percent (+1.6 to +15); Roman +1.9 percent, above +10 percent only on `mirror_closeup`, whose spacecraft is black in every arm.
- **Delivered frames (reruns), default against filter off, spacecraft mean of 255:** JWST `bus_detail` 87.6 to 104.3, `three_quarter_lower` 73.3 to 95.2, `array_antenna_side` 36.0 to 46.1, `sunshield_backlit` 37.0 to 43.6; Roman `three_quarter_lower` 6.7 to 10.2, `sunshield_backlit` 2.4 to 3.6, `bus_detail` 80.3 to 85.4, the other lit views within 2 percent.
- **Why JWST more than Roman, not measured here:** under its flight-reachable preset JWST's Sun is behind the sunshield, so much of what the camera sees is lit by light reflected off other surfaces, the paths a firefly clamp acts on; Roman's preset puts its Sun 9.41 degrees from the sunward axis. No run here separates direct from reflected light.

## 5. Sample Count

- **512 against 128, defaults:** JWST median +6.4 percent, per view -23 to +30 with 5 of 12 views beyond 10 percent; Roman median -0.4 percent, -20 to +0.6.
- **Filter off:** 512 against 128 gives JWST -1.9 percent median (to -38) and Roman -0.8 percent (to -49), the 128-sample frames overshooting on dark views.
- **Run to run at 128:** the reruns' `HdrColor` agrees with the first runs' within 1.1e-03 relative on every view whose spacecraft is brighter than about 5e-03, and differs by up to +11 percent (reference) and +36 percent (filter off) on near-black views (JWST `sunshield_top`). The in-run repeat replays the same random sequence and reads 0, so it shows determinism, not this noise.
- **Reading:** the per-view swings at 512 sit on the views where 128 samples are already noisy from run to run; the median moves a few percent for eight times the render time. A claim across sample counts carries that term.

## 6. What The Delivered Frames Show

- **At the calibrated exposure, defaults:** at least 75 percent of the spacecraft pixels are exactly zero in 8 of 12 JWST views and 7 of 12 Roman views of the shipped validation renders, 7 and 7 of the golden sets, and 6 and 5 of the reruns through the mission scene. The reruns reproduce the golden frames' mean brightness within a median 0.07 (JWST) and 0.26 (Roman) of 255, but four views sit near the threshold and land on different sides of it (Roman `three_quarter_lower` 0.64 against 0.82 zero share); why the mission scene leaves fewer pixels at exactly zero there is not established.
- **With the firefly filter off (reruns):** 3 of 12 JWST views and 4 of 12 Roman views, against 6 and 5 with the default. The audit's `mostly_black` column (`DT_AUDIT_BLACK_SHARE` 0.75) now carries these counts, and the head reruns give the same 6, 5, 3 and 4, with 7 and 7 in the golden sets.
- **Roman's `mirror_closeup`:** its spacecraft is black in every arm, in the published frames and in the golden set; its undenoised unclipped mean is 8.95e-05, so no setting here lights it.
- **Open:** exposure is calibrated once per preset on one view and the flight-reachable presets light the craft mostly from behind, so an evaluation split rendered this way carries many near-black views. Whether to calibrate per view, lengthen the exposure for the evaluation preset or deliver `HdrColor` beside rgb is left to G1-27 with G1-04 and the delivery owner.

## 7. Cost Envelope

- **Per frame for booking:** the G1-27 render cost report's figures stand under these settings (`docs/reports/g1_27_render_cost.md`): 6.538 s and 550.6 frames per GPU-hour at the validation frame, 14.12 s and 255.0 at the inspector sensor frame (job 13043).
- **Firefly filter off:** no measurable cost; per view at 128 samples 14.0 to 17.3 s with defaults and 14.6 to 16.5 s with the filter off on two workers (jobs 24685, 24686), 11.0 to 13.4 s and 11.0 to 11.4 s on one worker with `HdrColor` on its own product (jobs 24986, 24987).
- **Optional `HdrColor`:** about 45 percent more render time per view (3.61 against 2.49 s) and about 1,000 MiB more per Kit process (8,254 against 7,255 MiB, job 24985); through the mission scene that is about 9,400 MiB per worker. A GPU plan whose per-worker memory was measured before the fix on a notebook that captures `HdrColor` (the anomaly-scene stages, `raster_tradeoff_v1`, which ran three workers, and `lane_fixtures_v1`) undercounts by about that much and needs a new measurement before its next run.
- **512 samples:** 118 to 127 s per view against 14 to 17 s, about eight times.

## 8. Limits

- **Two presets, one scenario:** healthy JWST and Roman under their flight-reachable presets through the mission scene; the other presets stay controlled variations.
- **Medians over 12 views:** the near-black views make per-view ratios noisy; the JWST filter effect exceeds every view's run-to-run difference, Roman's is within it on most views.
- **Not re-run:** the release gate and the golden sets; turning the filter off re-locks the golden sets as new versions, judged first by GATE-10 as an annotated expected change.
- **The encoding check abstains on genuinely black frames:** a frame with fewer lit pixels than the floor is undetermined by design; on the reruns that is 7 Roman frames, `mirror_closeup` among them.
- **Frames the census cannot judge:** 24,452 affected frames kept rgb only; their encoding is inferred from the capture path, not measured.

## 9. Evidence

- **Runs, sealed under `records/runs/render_fidelity_regression/`:** `floodlight_attribution_v1__20261020T183418Z__sbaral__b34a0c` (job 24685), `...__538589` (job 24686), `floodlight_attribution_v1__20261021T141801Z__sbaral__d069b0` (job 24986), `...__b44053` (job 24987), `floodlight_attribution_v1__20261025T081904Z__apmc5__6f3fb6` (job 25941) and `floodlight_attribution_v1__20261025T081907Z__apmc5__7f4e8f` (job 25942): `tables/attribution.csv`, `tables/views.csv`, `tables/launches.csv`, `reports/acceptance.json`, the sidecars' `rgb_encoding`.
- **Proof sets:** `docs/notebooks/floodlight_attribution_v1_full_{b34a0c,538589,d069b0,b44053,6f3fb6,7f4e8f}`.
- **Audit:** job 24997, `records/runs/render_fidelity_regression/snapshots_2026-10-21/g1_27_frame_audit_20261021`; job 26011, `snapshots_2026-10-25/g1_27_frame_audit_20261025` (`frames.csv`, `pairs.csv`, the job script and log).
- **Census:** job 26011, `records/runs/render_fidelity_regression/snapshots_2026-10-25/g1_27_hdr_census_20261025`: `census_summary.json`, `census_attempts.csv` (per attempt: frames, kept `HdrColor`, linear, sRGB, undetermined, release specs citing it) and `census_frames.csv`.
- **Defect and fix:** jobs 24976 (scene bisection), 24982 (attach order), 24983 and 24984 (refusals), 24985 (fix), sealed under `records/runs/render_fidelity_regression/snapshots_2026-10-21/g1_27_{scene_bisect,annotator_order,hdr_product_fix,verify}_20261021`; commits `89cae6eb` and `f3b5f984`; the lit-pixel check in `050f43c6`, its unit tests in `tests/test_rgb_encoding.py`.
- **Golden sets:** `records/runs/render_fidelity_regression/golden_set_design__20261019T183649Z__apmc5__145c68` and `golden_set_design__20261020T065721Z__apmc5__676f21`.
- **Decisions:** D-sbaral-043 (unmonitored window on job 24686), D-sbaral-044 and D-sbaral-045, D-apmc5-669 (the administrator's review under delegation) and D-apmc5-677 (the unmonitored window of jobs 25908 and 25909, whose attempts were retired and rerun as 25941 and 25942).
