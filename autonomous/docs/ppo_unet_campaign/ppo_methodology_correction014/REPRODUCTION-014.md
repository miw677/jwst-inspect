# Reproduce the controlled study and fixed-trajectory replay

The controlled study's actual normalized inputs (`CANDIDATE-INPUTS.json`, SHA256 `05df6dd45b3fac72aa558c709b7ba08c6800a559b815e661f496ad1c61090b93`) were independently accepted by `ROOT-ACCEPTANCE-014.json` (SHA256 `9a99c4a2cedda2fdc9d87a99887b474e0b5b48ab35cb3b1078cd85aeba5c3ded`). The final source manifest and external Git binding identify exact source, report, acceptance and selected-weight bytes. Publication is established by the external binding's verified commit/ref, rather than by this guide alone.

The final portable delivery is `JWST-matched-study014-r2.zip` (60,984,902 bytes, SHA256 `98668e3c3f4f0e49063921cecc8e91c8347778e36a608cc1b99085c452595719`); open `index.html` and `technical.html` after extraction. Its reviewed four-page `JWST-simulated-inspection-and-recognition.pdf` has SHA256 `d26244bbc3fcd398013c4884b6db11cbe64aacdf0ba03cecede80510cceef5d4`. `FINAL-DELIVERY-PINS-014-r2.json` and `PORTABLE-DELIVERY-CHECK-014-r2.json` bind all actual inputs, all four selected models, 120 payload files and byte-identical fresh extraction. Earlier complete PDF/ZIP versions remain preserved.

The original simulated inspection flight used PPO to choose views and a controller to move the craft. The controlled study compares rasterization and path-traced RGB at the same spacecraft views, with fixed CAD component labels. Rasterization projects scene triangles into the image and shades their visible pixels; path tracing samples light paths. The later frozen-actor replay holds the original trajectory fixed; its alternative proposed actions are never flown. Recognition or replay differences do not establish a new navigation gain.

## Restore the original layout and retained evidence

The published subtree is an exact source snapshot. Restore its contents under `work/ppo-unet-integration-20h/ppo/methodology-correction-001/`; restore Node's separately published perception sources under `work/ppo-unet-integration-20h/perception/methodology-correction-001/`. The two source trees and established original flight/runtime source manifest are complementary. Preserve their original relative imports and layout. The copied publication location is not a standalone runtime, and the snapshot does not refactor the executed science.

Obtain retained evidence through its designated custodian and exact manifest identities: frozen protocol/qualification, complete 85-view TRAIN/DEV data and fixed labels, all attempted training statuses, selected paired model checkpoints and initial/order/config tensors, all-model freeze, FINAL permit, all 20 FINAL views and every selected seed's four prediction cells, complete native63 paired camera/RGB/raw/visual checks including runtime views 10/31/62, original flight trace/actor/runtime capsule, replay inputs/output, normalized report sources and independent Root review. Large data, masks, images, movies, weights and archives remain external. Match actual names/hashes in the final source manifest and external Git binding; this source repository is not evidence custody.

Use Python 3.11+ without `-O`. JSON/schema/source checks use the standard library. Pixel audits use NumPy/Pillow; raster camera checks need USD's `pxr` modules (`usd-core` or the retained runtime). Training-tensor audits and frozen-actor replay also need CPU PyTorch and the exact retained architecture/runtime sources. PDF source needs ReportLab and Matplotlib. `report/publication014/requirements-audit014.txt` lists packages; the final retained environment inventory supplies actual versions. Disable CUDA for CPU reproduction. Arbitrary dependency versions are not claimed to reproduce tensor hashes.

The tested training/portable-inference runtime was Python 3.11.13, PyTorch 2.7.1+cu128, CUDA 12.8, NumPy 2.3.1 and Pillow 12.3.0 on RTX5090 (driver 595.91.07), FP32 with AMP/TF32 off. Other Python versions, including 3.12, were not campaign-tested. Follow Node's corrected `REPRODUCTION-GUIDE-212.md`, included in the delivery as `models/TESTED-RUNTIME.md`; the historical generated README's 3.12 suggestion remains unchanged as evidence.

PDF authoring used the existing Anaconda Python 3.12.3/Matplotlib environment with the existing bundled Python3.12 site appended for ReportLab/pypdf. That report-only runtime is separate from tested inference compatibility. The earlier missing-Matplotlib build failure is preserved; no package installation or repeated operation marker was needed.

All four selected models passed strict loading and 80 own-domain DEV CUDA native-ID parity checks against saved selected-DEV predictions. Root independently checked all four model tensors on CPU without inference. Literal full-1080p synthetic CLI execution on CPU and CUDA was tested for the prospectively fixed seed50-PT model only. This does not qualify every model on both devices or arbitrary CPU-only PyTorch builds. The complete selected seed prefix is 50/51; selected epochs are 50-raster 4, 50-PT 28, 51-raster 10 and 51-PT 30. Every fit considered the full 30-epoch/1,950-update candidate budget; selected weight ages differ. Seed52 was never initialized or started under the clock-only rule.

## Consume real outputs in order

Run from the restored PPO methodology directory. The variables below mean actual Root-supplied paths and exact hashes; they are not example scientific files. Do not rerun an already retained completed stage merely to recreate a command sequence. Node owns rendering, fitting and prediction production.

First verify full85 paired inputs with `audit_pt117_incremental.py` and `audit_pt117_raw.py`; `accept_matched85_data014.py` requires genuine independent semantic review. Native63 checks use `audit_native63_compact014.py`, `audit_native63_raw014.py`, `audit_native63_raster014.py`, `compare_native_runtime014.py` and explicit visual review; `accept_native63_inputs014.py` joins complete actual checks. These acceptance helpers consume retained review receipts; they do not perform or invent human review.

After qualification, complete fixed seed-prefix fits, all-model freeze and the FINAL permit, use the existing CLI help and retained bindings for:

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
python -B audit_training120.py --training-root $TrainingRoot --frozen-protocol $Protocol --protocol-sha256 $ProtocolSHA --data-index $DataIndex --data-sha256 $DataSHA --data-root $DataRoot --output $TrainingAudit
python -B audit_final_captures014.py --help
python -B prepare_final_recount_index014.py --all-freeze $AllFreeze --freeze-sha256 $FreezeSHA --protocol $Protocol --permit $FinalPermit --permit-sha256 $PermitSHA --score-receipt $Scores --final-data $FinalData --portable-index $PortableIndex --path-map $PathMap --output $FinalIndex
python -B audit_final_pixels014.py --index $FinalIndex --index-sha256 $FinalIndexSHA --output $FinalAudit
python -B prepare_fixed_example014.py --help
python -B enrich_replay_contract014.py --source-contract $QualifiedBridge --source-sha256 $BridgeSHA --all-freeze $AllFreeze --all-freeze-sha256 $FreezeSHA --output $ReplayContract
python -B replay_observations.py --contract $ReplayContract --contract-sha256 $ReplayContractSHA --output $ReplayOutput
python -B report/full-study012/normalize014.py --supplement $Supplement --supplement-sha256 $SupplementSHA --output-dir $CandidateDir --validate-only
python -B report/full-study012/normalize014.py --supplement $Supplement --supplement-sha256 $SupplementSHA --output-dir $CandidateDir
```

Root calculates real output hashes at each boundary. Reconcile every planned/started seed-domain attempt with `audit_training_attempts014.py` and the actual retained archive-member index, training audit and run tree. FINAL input-camera/raw auditing is separate from mask recounting. Use complete native63 acceptance and the qualified enriched contract for replay. The source default historical seam check is insufficient for new-model replay.

`report/full-study012/NORMALIZER014.md` specifies the supplement and its nine actual source bindings. Normalization creates CANDIDATE inputs only. Unlogged fit-start, isolated-selection, per-cell scoring and complete qualification wall times remain null with explicit unavailable statuses, scope and source evidence. Partial operation timers do not substitute for an isolated qualification total. Preserve every attempted seed/domain pair, failure and dark view. Selection follows the prospective clock policy and complete prefix of seeds 50/51/52, never the winning outcome; the prescribed full budget is 30 epochs/1,950 updates per fit.

Root independently reviews actual sources and writes a separate acceptance receipt pinned to the exact normalized input bytes. Validate before viewer/PDF export:

```powershell
python -B report/full-study012/build.py --inputs $CandidateInputs --root-acceptance $Acceptance --root-acceptance-sha256 $AcceptanceSHA --validate-only
python -B report/full-study012/build.py --inputs $CandidateInputs --root-acceptance $Acceptance --root-acceptance-sha256 $AcceptanceSHA --output $FreshViewerDir
```

The fresh output must satisfy the existing owned-directory guard. `report/build_briefing.py` forwards accepted inputs to the PDF source; actual export, image review, viewer rehearsal and packaging require their own retained verification. No source-tool check demonstrates those outcomes.

## Freeze and publish source after acceptance

The local `CURATED-SOURCES-014.json` is a scoped source plan; its published final form includes actual source pins. It excludes diagnostic oneoffs, operational/provider wrappers, binaries, generated scientific results, absolute-path supplements, logs, caches and credentials. The builder checks local import closure and preserves exact scientific bytes. Source pins refresh only on actual finalization.

```powershell
python -B report/publication014/build_source_capsule014.py --check-sources
python -B report/publication014/build_source_capsule014.py --finalize --inputs $CandidateInputs --inputs-sha256 $InputSHA --root-acceptance $Acceptance --root-acceptance-sha256 $AcceptanceSHA --contracts-sha256 $ContractsSHA --catalog-sha256 $CatalogSHA --delivery-index $ActualDeliveryIndex --delivery-index-sha256 $DeliveryIndexSHA --output $FreshOwnedCapsule
python -B report/publication014/publish_source014.py --validate-capsule --capsule $FreshOwnedCapsule --publication-inputs-sha256 $PublicationInputsSHA
```

The builder calls the pinned current `contracts.validate`, verifies all direct input/acceptance references and accepted replay implementation identity, and verifies the actual delivery index's PDF/all-page reviews, package/extraction/model-coverage receipt and Node's prior source publication. It then writes a small text-only payload with final source pins, delivery identities, accepted input/acceptance identities and selected-weight hashes. The final actual delivery index identifies the reviewed four-page PDF and verified portable archive by artifact name and SHA256. Scientific evidence remains external. Use a fresh output under `report/publication014/`; refusal creates no final capsule before acceptance and actual delivery gates pass.

Root alone executes the prepared publisher on the existing isolated checkout named `gitlab-source-wrapup-20261018`. Node publishes its perception-only correction first. Root then supplies the newly observed clean parent commit; no historical parent is hardcoded. The branch must be `ccoffrant/ppo-unet-source-wrapup-20261018` and origin must be `git@gitlab.com:nvidia-harvard/jwst_inspect-autonomous.git`.

The publisher requires both destination trees to be new: `autonomous/src/ppo_unet_campaign/ppo/methodology_correction/` and `autonomous/docs/ppo_unet_campaign/ppo_methodology_correction014/`. Each has its own `.gitattributes` containing `* -text`. It verifies clean local and remote parent, exact whitelist, staged modes/blob IDs/bytes and committed blobs, makes one ordinary commit/push using existing credentials, and verifies that same commit at the remote ref. Hooks/signing remain active. Failures preserve the checkout and external receipts; inspect before any recovery. No automatic retry, branch/remote change, force push or PR is performed.

```text
python3 -B publish_source014.py --execute --capsule ACTUAL_CAPSULE --publication-inputs-sha256 ACTUAL_SHA256 --checkout OWNED_ISOLATED_CHECKOUT --expected-parent FRESH_CURRENT_COMMIT --receipt-dir FRESH_EXTERNAL_RECEIPTS --ssh-identity EXISTING_GITLAB_IDENTITY
```

These are explicit Root arguments after normal authorized transfer; this guide contains no upload or credential procedure. The final `GITLAB-BINDING-014.json` remains outside the commit to avoid self-reference. It binds actual commit, source-manifest, input, acceptance and selected-weight hashes.

The sponsor fork is `gitlab.com/nvidia-harvard/jwst_inspect-autonomous`. Group3's repository of record, `gitlab.com/gwen-sarapata/jwst_inspect-autonomous`, remains untouched by this workflow. There is no baseline/main/merge claim.

## Interpret retained results

The primary replay comparison changes raster/PT inputs while holding the same recognition model, actor and recorded physical state fixed. All 127 decisions and 63 original cameras are retained. These action proposals were never flown:

| Seed | Recognition training | Different proposals between raster/PT inputs |
| --- | --- | ---: |
| 50 | raster | 18 / 127 |
| 50 | PT | 27 / 127 |
| 51 | raster | 9 / 127 |
| 51 | PT | 30 / 127 |

The separate versus-recorded comparison changes both model and image history. Fixed seed50-PT on PT changes 105 numeric inputs and 5 unflown proposals; the original historical model's 105-input/0-action negative replay remains distinct. None of these counts establishes better navigation, a fresh-model flight or causal PPO improvement.

Mean core IoU on the 20 PT FINAL views is 16.47% for raster-trained models and 33.19% for PT-trained models: +16.72 percentage points across both paired seeds (per-seed +20.96 and +12.48 points). The raster-trained baseline averages 31.52% on raster targets and 16.47% on PT, a 15.04-point transfer drop. Raster-target results are mixed: PT training improves seed50 but worsens seed51, with a lower two-seed mean (22.90% versus 31.52%). PT/PT bus mean IoU is only 7.10%, antenna and sensor remain zero, and seed51 sunshield regresses on PT targets (43.10% to 32.03%). This is incomplete recognition, despite the positive primary contrast.

IoU is overlap between predicted and labelled component regions. All 20 FINAL views, all four cells and both selected seeds remain; report descriptive mean/range without an IID confidence claim, with absent-class values null. Fixed view85 remains regardless of score. Preserve original failed stability checks, the later amendment and all component HDR diagnostics. RGB/model-input stability does not demonstrate radiance convergence. Both arms share a geometric shift from approximately18.5m TRAIN/DEV component aim to44–60m FINAL geometry-center aim. Fifteen of20 FINAL directions overlap historical axes within5degrees; global unseen-direction independence is not claimed. This is a controlled synthetic scene with shared materials/lighting and no physical-camera validation; sampled inspection targets do not establish full-surface coverage.

Browser interaction and movie playback remain unverified under the existing local-file restriction. The additional49USD correction commitment bound is not settled cost; storage/transfer/billing reconciliation and canonical-custodian deposition remain separate. Owned retained evidence and sponsor-fork source publication do not establish canonical benchmark deposition or completion of the broad PPO objective.
