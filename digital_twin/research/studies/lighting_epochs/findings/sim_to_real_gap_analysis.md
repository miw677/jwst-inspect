# Sim To Real Gap Analysis Finding

We measured how far a path-traced render of the current JWST scene sits from a real clean-room photograph of the telescope, in the pooled final-layer embedding of an ImageNet ResNet-50. We fixed the camera to the photograph first, then searched clean-room lighting, then tuned the gold coating under that lighting. Every number is read from the sealed run named beside it under `records/runs/lighting_epochs/`.

## Contents

- [1. Answer](#1-answer)
- [2. What Was Run](#2-what-was-run)
- [3. Acceptance](#3-acceptance)
- [4. What The Numbers Mean](#4-what-the-numbers-mean)
- [5. Held-Out Photographs](#5-held-out-photographs)
- [6. Disposition](#6-disposition)
- [7. Status](#7-status)
- [8. Evidence](#8-evidence)

## 1. Answer

- **Lighting closes about a quarter of the distance.** Cosine distance to the photograph falls from 0.21957 under the release `mirror_specular` preset to 0.16315 under the best clean-room rig (`g11_c07`), a gain of 0.05642 or 25.7 percent of the release distance, against a repeat-render floor of 1.3e-05 (run 0cdf07, `reports/run_summary.json`). The search set its best in its last generation (0.16315 against 0.16469 before it), so it had not converged.
- **The gold coating closes a further 3.6 percent.** Under that lighting the measured gold scores 0.16316 and the best tuned gold (`m10_c03`) 0.15526, a gain of 0.00790 (run 47c108). The tuned colour is (0.976, 0.554, 0.082) against the measured (1.000, 0.656, 0.222); roughness 0.075 against 0.080 and metallic 0.99 against 1.00 barely move (`tables/material_measured_vs_tuned.csv`). The gold search had flattened: its best moved by 5.2e-04 over the last six generations.
- **The lighting was held exactly.** The measured gold under the reused lighting reproduces the lighting run's best within 9.3e-06 (`lighting_reproduction_delta`), rendered in another job.
- **0.155 remains, 70.7 percent of the release distance, and neither search explains it within its ranges.** The candidates are geometry and room content, not measured separately here: the photographed secondary mirror tower is folded while the scene's is deployed and the photograph's left wing is narrower than the model's outline (D-mmaciejewski-007); and the photograph's mirror mask covers 23.3 percent of the frame (`figures/photo_mirror_mask.png.sidecar.json`), so about three quarters of what the pooled embedding sees is clean-room floor, fixtures and support equipment the scene does not model.
- **On two held-out NASA photographs, lighting closes about 31 percent.** With the embedding restricted to the mirror and a uniform dome matched to each photograph's mirror brightness, cosine distance falls from 0.18961 to 0.13108 on the Goddard 2016 photograph (30.9 percent) and from 0.16150 to 0.11073 on the Chamber A 2017 photograph (31.4 percent), against floors of 2.3e-05 and 4.8e-06 (runs f20b23 and ddc8d5, section 5).
- **Photographed colour closes most of the gold gap, and it carries over.** The gold tuned on Goddard, given unchanged to Chamber A, recovers 89.0 percent of the gain Chamber A's own tuning finds, and 89.5 percent in a repeat launch of the same code; the result depends on filling struts, blankets and reflections out of the gold embedding, and roughness does not carry over.

## 2. What Was Run

- **Protocol:** `research/studies/lighting_epochs/protocols/sim_to_real_gap_analysis_v1.md`; experiment `research/studies/lighting_epochs/experiments/sim_to_real_gap_analysis.yaml`; knobs `config/experiments/sim_to_real_gap_analysis.yaml`; notebook `notebooks/experiments/lighting_epochs/sim-to-real-gap-analysis.py`; entry `sbatch/run_sim_to_real_gap.sbatch`.
- **Lighting run:** attempt `sim_to_real_gap_analysis__20261019T205834Z__mmaciejewski__0cdf07`, run `20261019T205909Z_sim_to_real_gap_analysis_full`, Slurm job 23155, commit 486e9b1b, clean; 12 generations of 16 candidates at 128 spp; proof set `docs/notebooks/sim_to_real_gap_analysis_full_0cdf07`.
- **Gold run:** attempt `sim_to_real_gap_analysis__20261019T213718Z__mmaciejewski__47c108`, run `20261019T214226Z_sim_to_real_gap_analysis_full`, Slurm job 23168, commit 5751a032, clean; lighting reused from the lighting run through `S2R_LIGHTING_SOURCE_RUN` (D-mmaciejewski-009); 12 generations of 16 gold candidates; proof set `docs/notebooks/sim_to_real_gap_analysis_full_47c108`.
- **Why the lighting result stands under later code:** the notebook changed between the two runs, and the gold run re-rendered the lighting run's best under its own commit and in its own job to within 9.3e-06, below the lighting phase's repeat floor.
- **Inputs:** photograph `JWST_Full_Mirror.jpg` (NASA via Wikimedia Commons, public domain, sha256 `6e9fc8f5`), now ingested at `/data/shared/raw/telescope_photos/jwst_clean_room/` with its download URL; scene `jwst_inspect_scene` v2, manifest sha256 `9724a2b0`; weights `resnet50_imagenet1k_weights` v2, sha256 `0676ba61`.
- **Camera:** intrinsics and exposure from the photograph's EXIF (50 mm, 13.55 mm crop width, 1/125 s, f/5.6, ISO 1600); pose fitted on the mirror outline alone, projected IoU 0.9595 and rendered IoU 0.9590.
- **Workers:** one render worker, from the one- and two-worker ladder (job 23154, attempts 3364db and ae2e28); two were slower.

## 3. Acceptance

6 of 6 criteria pass in the gold run (`reports/acceptance.csv`); the lighting run passed its 5 of 5 before S2R-06 existed:

- **S2R-01 inputs:** photograph, scene and weights hashed; weights match the pin. The photograph pin is checked from commit f86cdefd on.
- **S2R-02 fit:** rendered silhouette IoU 0.959 against the 0.90 floor.
- **S2R-03 coverage:** 384 of 384 lighting and gold candidates rendered and embedded.
- **S2R-04 lighting:** release minus best 0.05642 against a 1.3e-05 floor.
- **S2R-05 figures:** both convergence and both best-match figures carry sidecars.
- **S2R-06 gold:** measured minus tuned 0.00790. The run judged it against the gold phase's repeat inside one launch, 1.3e-08, under which any difference passes. Against the largest spread the run measured, the lighting phase's repeat floor of 1.3e-05 (the cross-launch reproduction was 9.3e-06), the gain is 607 times the floor; S2R-06 uses that larger floor from commit f86cdefd on (D-apmc5-641).

## 4. What The Numbers Mean

- **A relative score, not a realism measure.** The distance compares renders of one scene against one photograph; ImageNet features were not trained on spacecraft, pooling discards layout, and the whole frame is embedded, three quarters of it room.
- **The tuned gold fits the photograph's rendering, not the coating.** The gain is almost all colour (blue over red 0.222 to 0.084, green over red 0.656 to 0.568), consistent with camera white balance and grading (the EXIF names Photoshop). It is no evidence against the measured Au_Johnson colour (D-mmaciejewski-008).
- **The rig is diagnostic.** The clean-room dome and key light are never a mission lighting case under G1-04.
- **Bounded searches.** The lighting search was still improving and the gold search had flattened; a longer lighting search could lower the first figure, and neither search varies geometry or the room.

## 5. Held-Out Photographs

- **Question:** request 242 asks whether a gold tuned on one photograph explains a second the tuning has never seen, comparing coating with coating: the embedding is the mirror region only, a uniform dome is matched to each photograph's median mirror luma (S2R-07), the gold's colour is first matched to the photograph's gold pixels (S2R-08), and struts, blankets and reflections are filled out of both images before the gold embedding.
- **Runs:** both on the final head 535b4eed with the profiles `config/experiments/sim_to_real_gap_analysis_profiles/goddard_2016.env` and `chamber_a_2017.env`, one render worker from the bounded ladder (jobs 26021, 26024 and 26042: 185, 139 and 155 views per hour for one, two and three workers, the card saturated), on the administrator's card; Goddard job 26366, attempt f20b23, 8 of 8; Chamber A job 26367, attempt ddc8d5, given the Goddard run's tuned gold as `S2R_GOLD_REFERENCE_RUN`, 8 of 8.
- **Fit:** rendered silhouette IoU 0.949 on Goddard and 0.939 on Chamber A against the 0.90 floor; the dome renders the mirror within 0.53 and 0.56 percent of each photograph's median luma, and the matched gold its mean G/R, B/R and luma within 0.34 and 0.53 percent.
- **Lighting:** release 0.18961 to best 0.13108 on Goddard and 0.16150 to 0.11073 on Chamber A, 30.9 and 31.4 percent of the release distance.
- **Gold:** filled distance on Goddard falls from 0.05748 for the measured gold to 0.02320 colour-matched and 0.01755 searched; on Chamber A from 0.05313 to 0.02671 and 0.02365, the search's gain over the colour match standing 250 and 28 times above the largest measured floor.
- **Transfer:** the Goddard gold scores 0.02690 on Chamber A, recovering (0.05313 - 0.02690) / (0.05313 - 0.02365) = 89.0 percent of the gain Chamber A's own tuning finds, at a colour distance of 2.99 against 0.19 for Chamber A's own gold.
- **What carries over and what does not:** both photographs ask for a greener, less blue gold than the measured material (green over red 0.783 and 0.740, blue over red 0.101 and 0.111, against 0.656 and 0.222); roughness does not carry over (0.261 on Goddard, 0.127 on Chamber A) and metallic barely moves (0.909 and 0.939), so roughness is not a coating property in these comparisons.
- **Dependence on the fill:** without the fill the measured gold still scores best on Chamber A (0.1108 against 0.1237 for the Goddard gold), so the transfer is a statement about the mirror's gold pixels, not the whole mirror region.
- **Repeat launch:** one commit earlier, the same code without that commit's progress bar had already run both photographs (jobs 26059 and 26060, attempts ecae8a and 0321c3, commit fc43eb48). Every lighting distance and both measured-gold distances agree within 8.2e-06, the colour-matched and searched golds within 2.6e-05, and the transfer moves from 89.5 to 89.0 percent: the gold search ranks candidates whose distances differ by render noise, so Goddard's tuned roughness moved from 0.2616 to 0.2612 and its gold scores 0.02676 or 0.02690 on Chamber A. The transfer is stable to about half a point.
- **Agreement with the member's runs:** Michal Maciejewski's runs a399cd (job 25582) and 97a6ec (job 25585) at commit 70858554, before the merge of main, report the same 30.9 and 31.4 percent and an 89 percent transfer; they are sealed without their renders as the record the head runs supersede.

## 6. Disposition

- **Material library:** unchanged; the measured gold stays (D-apmc5-642).
- **Clean-room rig:** kept as this experiment's diagnostic rig and not added as a release lighting preset; the evaluation presets of the G1-04 notice and their regimes (D-apmc5-625) are unchanged.
- **What the result supports for G1-04:** under clean-room lighting the release scene's appearance distance to a real photograph is dominated by content the lighting cannot change; the share lighting moves is a quarter of the whole-frame distance.
- **Held-out photographs:** the mirror-only embedding region, the full-resolution photograph and the held-out Chamber A photograph (D-mmaciejewski-010 to 017) are section 5; the material library still stays unchanged, because the transfer is photographed colour, not a spectral measurement.

## 7. Status

- **Sealed:** both runs of record and the ladder are sealed under `records/runs/lighting_epochs/`.
- **Photograph custody:** ingested by the administrator from Wikimedia Commons, byte-identical to the file both runs hashed (D-apmc5-640); the notebook now defaults to it, refuses any other bytes against `S2R_PHOTO_SHA256`, and records its source URL and retrieval time from the raw manifest.
- **Head verified:** at commit f86cdefd a test-mode run on the ingested photograph passes 6 of 6 with S2R-06 judged against its cross-launch floor, and a run given another photograph is refused at the pin before any fit or render (job 25122).
- **Held-out runs:** Goddard f20b23 and Chamber A ddc8d5, and the repeat launch ecae8a and 0321c3, sealed under `records/runs/lighting_epochs/` without their render cache, which the run folders duplicate, and without each run's `embeddings/photo_rgb.npy`, the photograph's raw pixels, in which the seal's scanner reads byte runs as credential tokens; the photographs themselves are under `/data/shared/raw` with their manifest rows and the intake record `telescope_photos_s2r_20261025_record.json` (Goddard CC BY 2.0, Chris Gunn, NASA Goddard; Chamber A public domain, NASA).
- **Preemption and resume:** the repeat launch's Chamber A run was preempted after 3 h 05 min on the team card by member jobs and requeued on the administrator's card (D-apmc5-687); its render cache did not replay the finished generations, because the capture cache key names each run's own output folder, so the run re-rendered them; that defect is open (D-apmc5-701). Its sealed record carries both run folders. The head runs ran on the administrator's card without interruption, Goddard in 1 h 32 min and Chamber A in 1 h 41 min.
- **Renderer fault:** Goddard's generation 412 failed on its first attempt with the renderer's `Out of resource descriptors` fatal after 275 s and rendered on the container's second and last attempt (`logs/capture_g412_w0.log.fatal1`); every one of the 384 candidates rendered, but a run that exhausts the retry budget on that fatal would fail.
- **Device use:** alone on the administrator's card the device was busy in 54 and 44 percent of the run's telemetry samples, mean 43 and 36 percent (`reports/telemetry.csv`, a parquet table despite its name); the repeat launch's median of 100 on the team card counted other tenants. The job is launch-bound, because each generation restarts Kit for about 16 renders of about 1.4 s, so both post-run preflight verdicts were NO_GO; a persistent Kit session is the fix before any larger search.

## 8. Evidence

- **Lighting run:** `records/runs/lighting_epochs/sim_to_real_gap_analysis__20261019T205834Z__mmaciejewski__0cdf07` (manifest `b4f340e6`), run `attempt/outputs/runs/20261019T205909Z_sim_to_real_gap_analysis_full`: `reports/run_summary.json`, `reports/acceptance.csv`, `reports/baseline.json`, `tables/lighting_search.parquet`, `tables/camera_fit.csv`, `figures/photo_mirror_mask.png.sidecar.json`, `figures/embedding_convergence.png`, `figures/best_match.png`, and `attempt/outputs/reports/verdict_23155.txt`.
- **Gold run:** `records/runs/lighting_epochs/sim_to_real_gap_analysis__20261019T213718Z__mmaciejewski__47c108` (manifest `ba87839f`), run `attempt/outputs/runs/20261019T214226Z_sim_to_real_gap_analysis_full`: `reports/run_summary.json`, `reports/acceptance.csv`, `tables/material_search.parquet`, `tables/material_measured_vs_tuned.csv`, `figures/material_convergence.png`, `figures/material_best_match.png`, and `attempt/outputs/reports/verdict_23168.txt`.
- **Ladder:** `records/runs/lighting_epochs/sim_to_real_gap_analysis__20261019T204935Z__mmaciejewski__3364db` and `...__ae2e28`.
- **Head checks:** `records/runs/lighting_epochs/sim_to_real_gap_analysis__20261021T233900Z__apmc5__c99a9a` (test, `reports/acceptance.csv` and `tables/inputs.csv` of its run) and `...__aaf21d` (refusal, `attempt/logs/sim_to_real_gap_analysis_execute_25122.log`).
- **Photograph:** `/data/shared/raw/manifest.csv` row `telescope_photos/jwst_clean_room/JWST_Full_Mirror.jpg` and `/data/shared/raw/provenance/telescope_photos_s2r_20261021_record.json`.
- **Held-out runs:** `records/runs/lighting_epochs/sim_to_real_gap_analysis__20261026T023021Z__apmc5__f20b23` (manifest `9d208a68`), run `20261026T023130Z_sim_to_real_gap_analysis_full`, and `...__ddc8d5` (manifest `8c29a067`), run `20261026T040315Z_sim_to_real_gap_analysis_full`: `reports/run_summary.json`, `reports/acceptance.csv`, `tables/material_measured_vs_tuned.csv`, `tables/gold_colour_match.csv`, `tables/dome_match.csv`, `reports/telemetry.csv`; the repeat launch `...__20261025T160014Z__apmc5__ecae8a` (manifest `b29054d0`) and `...__0321c3` (manifest `84235f83`); ladder `...__93facd`, `...__cb5dc7` and `...__10b3f4`; the member's runs `...__20261023T175800Z__mmaciejewski__a399cd` and `...__20261023T182847Z__mmaciejewski__97a6ec`.
- **Photographs of the held-out pair:** `/data/shared/raw/provenance/telescope_photos_s2r_20261025_record.json`.
- **Proof sets:** `docs/notebooks/sim_to_real_gap_analysis_full_0cdf07`, `docs/notebooks/sim_to_real_gap_analysis_full_47c108`, `docs/notebooks/sim_to_real_goddard_full_f20b23` and `docs/notebooks/sim_to_real_chamber_a_full_ddc8d5`, each with a sha256 manifest naming its job.
