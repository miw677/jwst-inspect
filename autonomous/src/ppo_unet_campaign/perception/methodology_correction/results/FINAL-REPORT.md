# Controlled raster/path-traced U-net study: actual final results

Prepared 2026-10-19T20:40:06.465852+00:00. The predeclared PT-target contrast is positive in both complete paired seeds: mean core gain **16.715460 IoU points**, range **12.475414 to 20.955505**, population SD **4.240046 points**. These are descriptive statistics across only two paired seeds, not a confidence interval or independent pixel/frame population inference. All20FINAL views, four selected models and eight cells remain included. Models, recipe and seed prefix were not selected from FINAL or native-flight outcomes.

Absolute PT-target core remains0.3253–0.3385 and bus0.0677–0.0744. This is a relative gain for the declared controlled target; it does not establish adequate recognition/readability or universal superiority. On raster targets, seed50 PT training improves core but seed51 PT training loses0.220408core to its raster-trained control. On the PT target, seed51 sunshield IoU decreases0.110708 while mirror/bus/other gains raise the fixed three-class core. Every class and background error is retained; no blanket all-class improvement claim.

## Primary frozen20 matrix

Core is macro IoU over mirror1/sunshield3/bus4. Both input render domains use the same unmodified native PT component-ID reference, ignore255 only. Native images/masks are2464×2056; model input is aspect-preserving1920×1080PILbicubic black letterbox, followed by native-size logit interpolation/argmax.

|Seed|Training RGB|Evaluation RGB|Core IoU|Bus IoU|Background→foreground pixels|
|---|---|---|---:|---:|---:|
|50|raster|raster|0.2286931086|0.0056467504|55,679,177|
|50|raster|PT|0.1157679397|0.0068805128|18,147,806|
|50|PT|raster|0.2767114235|0.0180165553|10,580,537|
|50|PT|PT|0.3253229926|0.0743519998|3,977,016|
|51|raster|raster|0.4016310938|0.0315267516|31,617,244|
|51|raster|PT|0.2136982825|0.0221975766|21,745,216|
|51|PT|raster|0.1812233045|0.0005443117|3,880,904|
|51|PT|PT|0.3384524215|0.0677095109|581,819|

|Paired seed|PT-target core: PT-trained minus raster-trained|PT-target bus difference|
|---|---:|---:|
|50|0.2095550529|0.0674714870|
|51|0.1247541390|0.0455119344|

Common background reference support is81,695,786pixels per cell. The companion `FINAL-CLASS-METRICS-226.csv` contains all80class rows, with integer support/intersection/union/false positives, IoU, precision and recall. Absent unions are null/blank rather than fabricated zero. Full per-frame/pooled integer confusions, all-class summaries and saved masks remain in `matched-FINAL-allcells-predictions171.tar.gz`; actual RESULTS SHA `d1a065dcd52848c171fc95675e493198750d75173dc2806f9d8f5ce1f76051df`. Node public saved-mask recount verified all160frame/8pooled confusions and paired/descriptive numbers exactly. Independent I4 final audit `FINAL20-PIXEL-AUDIT-014.json`, SHA `0e2f353385a05c7a40b81a44f91dfd687e43d462cb65567012897e4b258f5e3e`, separately verified every expected cell, all20 views and identical shared truth supports. It does not itself grant final public-report acceptance.

## Matched training and selection

Exactly65TRAIN/20DEV, fresh random initialization, GN8 U-net32/64/128/256, batch1, weighted cross-entropy/ignore255, shared native-PT TRAIN median-frequency weights clipped0.1–10, AdamWlr0.001/wd0.0001, FP32/AMPoff/TF32matmuloff/TF32cuDNNoff, same seed-specific initial tensors and30view orders across both training arms. Each run completed30epochs/1950updates; all120epoch checkpoints, selected states, initials/resume/optimizer states, metrics/throughput/curves/source are locally and owned-readonly hashverified. Independent I4 training/attempt audits recomputed class weights, paired initialization/orders, every30candidate budget, selection and selected DEV masks. Seeds50/51 are the actual complete prefix;52 was excluded before starting solely by the predeclared clock/throughput rule. No failed/incomplete fit or seed ranking was hidden.

Own-domain DEV ranks core, then bus, then earliest epoch. Equal **full-run and candidate budgets** do not mean equal selected checkpoint ages:

|Seed|Training domain|Selected epoch|Selected weight age in updates|Selected weight SHA256|
|---|---|---:|---:|---|
|50|raster|4|260|8cf7723d18143b41270be662bf7428b7c726a8e8edcf137e7e6132172cda69f8|
|50|PT|28|1820|ae8521e16c6b1003f9817d5f007940a3d82de3b90d8e661480fa325e014456d0|
|51|raster|10|650|9312c06b04ba5ed894d792218f4f1cb5f7a9945cd7f6063fa5fa028996ad1fc6|
|51|PT|30|1950|20afd7b8377598c58ee1695aea39e2126f9e58df40e9e716c11155c8962da1f1|

All selected models froze at or before **2026-10-19T19:51:05.061300+00:00**, before FINAL images/scores. This compares training-domain recipes under the same predeclared own-domain selection rule; it is not a fixed-selected-update-age or isolated radiometric/lighting ablation. Operational defaultseed50PT was fixed prospectively, not chosen as a winning seed from FINAL/native/action outcomes.

Late11–30 own-domain DEV statistics below describe this small controlled dataset, not the historical7038TRAIN/1455VAL normalization benchmark. All30epochs are visible in the retained curves; the complete bus min/range/populationSD/mean and120epoch rows are available in `training-curves193.tar.gz`.

|Seed|Domain|Core minimum|Core range|Core population SD|Core mean|Bus mean|
|---|---|---:|---:|---:|---:|---:|
|50|raster|0.299939|0.077977|0.021022|0.347461|0.009955|
|50|PT|0.361279|0.185142|0.055492|0.469408|0.188104|
|51|raster|0.301941|0.111235|0.024296|0.351203|0.035064|
|51|PT|0.393585|0.144174|0.040300|0.488192|0.238513|

## Actual63-camera descriptive recognition and frozen-actor replay

All63 original historical camera poses were included; TRAIN/DEV numeric indices were never substituted for them. Controlled shared-Preview/source-Sun images differ from original native-flight illumination and are not a new or wholly held-out flight. Every frozen model was inferred once on each stream; no mission metric selected/refit a model.

|Model|Render input|Core IoU|Bus IoU|
|---|---|---:|---:|
|seed50-raster|raster|0.4226454701|0.0531227200|
|seed50-raster|pt|0.0952905822|0.0034511680|
|seed50-PT|raster|0.4313358595|0.1334172671|
|seed50-PT|pt|0.4841732115|0.1495725074|
|seed51-raster|raster|0.4267862220|0.1169889178|
|seed51-raster|pt|0.1394477640|0.0366810951|
|seed51-PT|raster|0.3731350929|0.0348655686|
|seed51-PT|pt|0.4983420226|0.1538076701|

The eight streams contain504real RGB-only predictions. Native GT metrics are separate from the actor contract and are not claimed independently pixel-recounted here. I4 verified the actual camera/source/raw/visual inputs and fixed same-camera runtime portability10/31/62, enriched exact model/camera references, and executed/recounted all8streams×127decisions/63captures with the original actor5ef0bfa8, quality/depth assessments, thresholds and physical trace fixed. No semantic GT or correctness score entered actor features. The full actual replay SHA is `075c40cd1e3a9bf4d0d33e402b1ed00c3b3cde05157f2a58d9687da13222f7d1`; the small independent recount is bound in220/221.

|Seed|Paired contrast|Streams|Changed proposed actions|
|---|---|---|---:|
|50|same_model_two_render_inputs|seed50-raster-raster vs seed50-raster-pt|18/127|
|50|same_model_two_render_inputs|seed50-PT-raster vs seed50-PT-pt|27/127|
|50|same_render_two_models|seed50-raster-raster vs seed50-PT-raster|19/127|
|50|same_render_two_models|seed50-raster-pt vs seed50-PT-pt|14/127|
|51|same_model_two_render_inputs|seed51-raster-raster vs seed51-raster-pt|9/127|
|51|same_model_two_render_inputs|seed51-PT-raster vs seed51-PT-pt|30/127|
|51|same_render_two_models|seed51-raster-raster vs seed51-PT-raster|27/127|
|51|same_render_two_models|seed51-raster-pt vs seed51-PT-pt|2/127|

Per-stream differences from the original recorded actions range5–32/127. All are **unflown proposals**: no new action changed the saved physical trajectory or future images. These results demonstrate a frozen-actor response to changed predicted masks in this replay. They do not measure navigation quality, causal closed-loop degradation/improvement, renderer-dependent RGB/depth quality effects or PPO superiority. The earlier historical zero-action-change replay remains separately preserved.

## Scope, qualification and provenance

The named condition is shared Preview materials/source Sun, literal published nvdiffrast0.4 CUDA rasterization versus PT2048 with OptiX, AOVs and actual post-AA3. The requested AA0/readback3 history is preserved; this is not isolated-denoiser or AA0 evidence. Actual published-raster triangle coverage/depth fixture passed. Original source/units defaults0.01m/Y were corrected in isolated wrappers to1m/Z before accepted production. Original assets/Iteration4/reserved cases were preserved.

Original component-HDR10% failures and rejected blanket15% proposal remain failures. The accepted **prospective-before-fit** engineering contract checks the segmentation RGB input: bodyHDR≤5%, native and exact resized bodyRGBMAE≤2counts/P99≤20 and every visible foreground-family RGBMAE≤3, with classifier/fixture/camera/profile checks and all component-HDR/tiny-support diagnostics retained. The full18actual panel passed before main85data generation. This does not establish raw Monte Carlo/component radiometric convergence, native-MDL equivalence or physical-camera realism.

All85 data were technically and independently visually/semantically accepted before training. All250prospective CAD labels/depths matched; checked additional interior rays were postdiagnostic only. All48,756native R/PT TRAIN/DEV label disagreements and11exactly black raster views remain, without erosion/relabel/exclusion. FINAL retains all26,447native R/PT label disagreements and a predeclared shared PT reference. Native63 has30,221disagreements retained. New-model FINAL20 includes15historically familiar Group2axis directions and a common roughly44–60mcenter-aim range shift versus18.5mTRAIN/DEV. This is one object/scene and limited seed/view coverage, not independent scene/flight/physical generalization.

Tested model runtime: Python **3.11.13**, Torch **2.7.1+cu128**, CUDA **12.8**, NumPy **2.3.1**, Pillow **12.3.0**, RTX5090/driver **595.91.07**, same host/runtime for all matched models. All selected models strict-loaded and passed exact20own-DEV native-ID parity; fixed defaultseed50PT passed literal full1080p synthetic CLI in CPU mode and CUDA. The original tested archive/README/source/manifests/weights are preserved. Generated README's Python3.12 suggestion is corrected by guide212/receipt216; **3.12compatibility was not tested**, and no new environment experiment was run. CPU-mode testing on the recorded CUDA-wheel host is not arbitrary CPU-wheel/OS qualification.

## Artifacts, source and resource closure

All fresh scientific raw/compact data, all120full-run checkpoints, metrics/throughput/curves, selected portable bundles, source/runtime/failure/QA manifests and exact result bindings are retained locally and in owned read-only JWST staging. `ARTIFACT-REFERENCES.json` in the final source capsule indexes verified external archives; all checkpoint bytes remain compressed even where redundant extraction was skipped. Original full model/portable/source archiveSHA622510db… and curveSHA42c3e8f5… remain unchanged. Actual source commit/model/data/report relationships are recorded in external `GITLAB-BINDING.json` after one scoped sponsor-copy publication; it avoids circular commit self-hashing. Team repository-of-record update is separate; no merge/review request.

Only finished current owned56760237,56718928,56774088 compute/storage were released, after full role-specific dual custody, fresh exact identity/terminal job groups/empty GPU and provider stop/stopped/DELETE-success receipts202/218. All older protected five/source56714803/oldR56718925 disks remain untouched/preserved and potentially chargeable; historical old031GN/jobmetadata and original-source full-log gaps stay disclosed. Correction **49USD conservative committed maximum** stays within50correction/150repair/200aggregate ceilings and30protectedreserve; this is not settled billing. Exact settled/poststart-attributed charges remain unknown and final billing receipts are separate.

Canonical benchmark writerACL/custodian deposition, team repository-of-record access and CI/browser limitations are distinct. Owned read-only custody and helper-stamped owned transfer text are **not** canonical deposition. I4/Planning owns integrated report/viewer/public-package acceptance; this Node report supplies actual scientific/source/runtime/resource evidence without claiming that external gate complete.

Historical full-native GN8 stability gains and native-appearance flight adaptation gains remain in earlier report044, with their original data/runtime/one-flight limitations. They are not substitute results for this corrected experiment, and this new matrix cannot directly rank those earlier models on different RGB/GT conditions. No historical test/renders/inference was repeated.
