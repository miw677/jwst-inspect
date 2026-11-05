# Pre-Fix Re-Gate V1

The protocol for open item OI-02 under task cards G1-06 and G1-14: every package the release gate certified before its packaged-root fix, re-examined as shipped, read-only, to record whether the frames it shipped match renders from its own packaged root.

## Contents

- [1. Question](#1-question)
- [2. Why Not Re-Run The Gate](#2-why-not-re-run-the-gate)
- [3. Which Packages](#3-which-packages)
- [4. Measurements](#4-measurements)
- [5. Decision Rules](#5-decision-rules)
- [6. Blindness](#6-blindness)
- [7. Controls](#7-controls)
- [8. Outputs](#8-outputs)
- [9. Limits](#9-limits)

## 1. Question

- **Primary:** do the frames each pre-fix package shipped match renders of the same views from that package's own root?
- **Attribution:** how much of the difference between shipped frames and a fresh render is the composition the frames were rendered from, and how much is the rendering pipeline that rendered them.
- **Impact:** which published artifacts cite the frames of a package that does not match.

## 2. Why Not Re-Run The Gate

- **It builds rather than tests.** `release_gate_v1.py` composes a package from the current published layers and applies the current topology and appearance overlays, so a re-run produces a new package from today's inputs and says nothing about the frames an old package shipped.
- **It publishes.** Its section 8 promotes a green package and moves the stable pointer, which an agent must not do and which would be harmful for a historic package.
- **What it contains is used directly.** The packaged-root render recipe of its section 6.2 (the lighting variant selected on the root, cameras, lens, frame size, sample count and calibrated exposure from the recorded captures) and its fixity check of a certified root against its own manifest are applied here to each package as shipped.

## 3. Which Packages

- **Pre-fix:** certified by gate code that lacks the packaged-root render introduced in commit `68433307`, decided by git ancestry and confirmed by the gate file's content at that commit, never by publication or run time. A published package with no sealed run is pre-fix when it was certified before that commit existed. The fix has a second half, packaged-root self-containment, which shipped in request 76; a certification is post-fix only when both are present.
- **Pre-fix makes a package a candidate, not a verdict.** On September 24 the validation preset stages were also changed to compose the layers they had lacked (D-apmc5-016), independently of the gate, so a package certified by pre-fix gate code can still have shipped frames that describe it. Only the comparison in section 4 decides.
- **In scope:** every package that carries the gate's `acceptance_report.json` and shipped validation frames and was certified by pre-fix gate code, whether published in the shared asset tree or staged for publication under a sealed attempt's `outputs/publish/`. Packages left inside a gate run's own tree were never staged and are outside it.
- **An attempt's commit is where it was allocated, not what it ran.** A sealed attempt records the commit it was allocated at, and gate code can change under it. A sealed candidate is therefore also placed by what its frames were rendered from: when every frame names a packaged root inside the package's own sealed attempt and that root has the package's composition, the packaged-root render ran, whatever the attempt's commit says.
- **Selection is code:** the stage derives the list; no package is named in source.

## 4. Measurements

- **Fixity:** every manifest row of a package hashes to its recorded sha256; a sealed package is checked through its seal, whose record pairs each file's sealed hash with the source hash the package manifest recorded, because sealing rewrote private paths after that manifest was written.
- **Provenance, as a screen:** the rendering stage each shipped sidecar names, classified as the package root or an upstream stage by file name, since a pre-promotion render names the root inside the gate's run tree. A frame that names its root's file is not thereby shown to have rendered from its root's bytes, since the named file often sits where no member can read it; provenance therefore never decides a verdict, and it decides which frames have an upstream stage to render.
- **Composition:** the layer graph of the package root against the graph of the stage that rendered the frames, resolved as it resolved when it rendered, with relocated paths remapped and any unresolved arc refusing the comparison; layers present on one side only, shared layers whose bytes differ, sublayer strength order, and whether any layers in swapped order author the same opinion.
- **Self-containment:** arcs of a package root that resolve nowhere a member can read.
- **Renders:** for each distinct composition that renders completely and each lighting preset it shipped, arms in one allocation at the shipped views, lens, frame size, sample count, exposure and probe view: the package root opened in the preset (section 5.5), repeats of it, the root switched to the preset at render time, and, where the frames name an upstream stage that composes completely, that stage with its relocated layers.
- **Differences:** mean absolute RGB difference per semantic class, on that class's pixels in the package-root render's segmentation, for shipped against root, upstream against root, and shipped against upstream, each beside the root-against-repeat floor on the same pixels.
- **Cross-check:** the frozen G1-18 `regression_check` with the published golden set and its thresholds, on the one preset those thresholds were designed for.

## 5. Decision Rules

- **The verdict is composition only.** Frames describe their package when the stage that rendered them, rendered today, differs from the package root rendered today in no class of at least `REGATE_MIN_CLASS_PIXELS` pixels by more than `REGATE_DETECT_RATIO` times that class's floor. Both sides share one allocation, one pipeline and one exposure contract, so the comparison sees composition and nothing else.
- **Frames rendered from the root itself** describe their package by construction when the package is intact, through its seal where it was sealed, since the stage they rendered from is the root.
- **The floor** of a class is the largest of its differences between the root and `REGATE_REPEATS` independent repeat launches of it. A class whose every repeat is bit-identical to the root has a zero floor; it is reported and never decides.
- **A package whose root a member cannot render** is unrenderable, with the unresolved arcs as its evidence, and is not rendered.
- **Pipeline drift is measured, never a verdict:** the shipped frames against the same composition rendered today, per class as a multiple of the floor.

### 5.1 Deviation From The First Rule

- **The first rule** compared the shipped frames with the root rendered today, at the same detection ratio over the same-day floor.
- **Why it was withdrawn:** the test-mode probe of job 9408, on `mirror_specular` only, showed the rule cannot separate a package whose frames show a different scene from one whose frames were made by an earlier pipeline. Its natural control failed: the sealed v1.2 copies, whose frames name their own root and so differ from it in no layer, sat 4 to 13 times the floor in most classes against today's render of that root. On v1.1 the same comparison was dominated by the same effect: the stage that rendered v1.1's frames, rendered today, sat at 1 to 3 times the floor in every class except `spacecraft_bus`, while the frames it made in September sat 50 to 110 times the floor against it.
- **What was not changed:** the detection ratio, the minimum class size and the question. The revision was decided on a control, before `grazing_relief` and `sunshield_backlit` were rendered for any package and before any full-mode run.

### 5.2 Deviation From The First Floor

- **The first floor** was one repeat launch, with an anchor at four times the samples for classes the repeat left bit-identical.
- **Why one repeat was withdrawn:** two test-mode runs on identical inputs, job 9467 on one worker and job 9475 on two, agreed on the composition difference to about one percent (`spacecraft_bus` 0.014075 against 0.014096 on `mirror_face_on`) but not on the floor, which moved by up to half between them, so classes sitting near three times the floor crossed it. Frame verdicts agreed on two frames in three and the sets of differing classes on none.
- **Why the anchor was withdrawn:** its difference from the root measures a 128-sample frame's error against a converged one, not launch-to-launch repeatability, and is far larger. As a floor it hid every composition difference, the bus at 38 to 158 times the repeat floor included, which fails the detection control in section 7.
- **What replaced them:** the largest of two repeats. Applied to the same two runs it agreed on every frame verdict and every set of differing classes, and held the bus at 38 to 158 times the floor in every v1.1 package. The criterion was test-retest agreement together with detection, neither of which favours either answer to the question in section 1.

### 5.3 Class Claims

- **Why a class rule was added:** three full runs on identical inputs (jobs 9522, 9788 and 9809, two repeats each) gave every package the same verdict, but the set of differing classes in a frame did not repeat. The composition difference itself repeated to a median 1.3 percent between runs; the floor moved by a median 15 percent, so a class sitting near the detection ratio in a frame crossed it from run to run.
- **The rule:** a class is claimed to differ in a package only when it exceeds the detection ratio in every decidable frame it appears in, with at least `REGATE_CLAIM_MIN_FRAMES` such frames. A class that differs in some frames and not others is reported as mixed and is not claimed either way; no class is claimed not to differ.
- **More repeats:** `REGATE_REPEATS` is raised from two to four, so the floor is the largest of four repeat differences. This can only raise a floor, so it cannot create a claim.
- **Prediction, written before the four-repeat run:** applied to each of the three earlier runs, the rule claims `spacecraft_bus`, `propulsion_component` and `solar_array_panel` in all four v1.1 packages in every run, and no other class in all three. The prediction is that the four-repeat run claims exactly these three in every v1.1 package. `unclassified_structure` met the rule in one run of three per package and is expected to be mixed. `star_tracker` appears in one frame and falls under the frame minimum.
- **Not blind:** the rule and the prediction were chosen after those three runs were read. The four-repeat run is the only test of them, and its outcome is reported whichever way it falls.

### 5.4 Additions From The Review Of The Four-Repeat Run

- **Why:** a review of job 9833 found that the six sealed v1.2 candidates had been rendered from their packaged roots though their attempt sits at a pre-fix commit, that a multiple of the floor says little about size because the floor is a small fraction of one 8-bit level, and that nothing tied the shipped pixels to the upstream composition or showed the rule's false-positive rate.
- **Own-root basis by bytes:** a sealed package's frames describe it by bytes when the stage they name, found inside the package's own sealed attempt, has the package's composition identity; otherwise by name only, and the basis says which.
- **Sizes beside ratios:** every class claim carries its difference in 8-bit levels.
- **Knock-in arm:** each upstream stage that lacks layers of its root is rendered a second time with those layers inserted where the root composes them. A knock-in that matches the root shows the missing layers are the whole difference, and is the one rendered comparison that can come out as describing.
- **Nearest render:** each shipped frame is asked whether it sits nearer the upstream stage or the root, both rendered today, wherever the two differ by at least `REGATE_NEAREST_MIN_LEVELS`. That minimum was chosen after the data were read.
- **Null:** each repeat is scored against the root as an upstream arm is, with the other repeats as its floor; whatever it flags is a false positive.
- **Drift-free frozen check:** the frozen G1-18 instrument and thresholds are applied inside the run, the root as reference and a repeat as floor, to a second repeat, the upstream stage and the knock-in copy.
- **Seen before the run of record:** job 10383 rendered every arm and failed in its impact search, and its tables were read. Its single knock-in launch sat within two tenths of an 8-bit level of the root where the upstream stage sat tens of levels away, yet exceeded the detection ratio in some frames; and the frozen check failed one view of a repeat in one composition, where two repeats of that view sat about a tenth of a level from the root and two sat near a hundredth. Two changes followed, neither touching a verdict: the knock-in copy is launched `REGATE_KNOCKIN_LAUNCHES` times, so a residual both launches share can be told from one launch's, and the frozen null is stated as a comparison, a repeat failing fewer views than the upstream stage, rather than as a repeat passing every view.
- **None of these decides a verdict.** They were added after the verdicts were known and are reported whichever way they fall.

### 5.5 Root Arms Open In Their Preset

- **What was found:** in job 11300 the knock-in copy matched the root to within two tenths of an 8-bit level but not within the detection ratio, in the two presets that are not the root's default and in neither launch-to-launch pair. The root and the knock-in copy compose the same prims, order and values. A diagnostic outside the instrument (jobs 11400 and 11413, D-sbaral-028) rendered the root with its preset authored in a wrapper: it sat within launch noise of the knock-in copy and the residual's distance from the root switched at render time, and more settle updates after the switch did not change that.
- **The cause:** the root arms loaded the root in its default preset and switched the lighting variant at render time, as section 6.2 of the release gate does, while the upstream and knock-in stages author their preset and open in it. Switching after load leaves a small lasting difference in the rendered frame.
- **The change:** the root and its repeats render from a wrapper that sublayers the packaged root unchanged and authors the preset. The wrapper must compose the root's layers and nothing else, or the stage stops. The root switched at render time is kept as an arm of its own and scored against the root, so the effect is a measurement of this stage.
- **What it does not touch:** the packaged root's bytes, the views, lens, exposure and samples, the detection ratio, the floor rule, or any verdict rule. The comparison is still the upstream stage against the package's own root.

## 6. Blindness

- **One preset was seen first.** The `mirror_specular` frames of v1.1 were compared against the published golden set in a probe before this protocol was written, so that preset's verdict is confirmatory. Every other preset and package is read here for the first time, under rules fixed above. The decision rule is the regression suite's existing detection ratio, not a value chosen after the probe.

## 7. Controls

- **Provenance:** the post-fix package `roman_inspect_scene` v0_2 must classify as rendered from its own root, or the provenance measurement stops.
- **Layer walk:** the walk of a package root must reproduce USD's own composition of it.
- **Floor:** the repeat arms bound launch-to-launch noise inside the allocation, and the verdicts of two runs on identical inputs must agree; an independent launch of the same pre-fix frames, where one was shipped, bounds the noise on the day the frames were made.
- **Detection:** the upstream arm lacks a layer its root composes, so the composition comparison must find a difference there.
- **Verdict:** every package whose frames were rendered from its own root must be called describing.
- **Null:** a repeat scored like an upstream arm must yield no class claim, and the frozen regression check must pass a repeat on every view.

## 8. Outputs

- **Tables:** the inventory, fixity, provenance, composition, per-class differences, class claims with the prediction outcome, and per-package verdicts as CSV under the run's `reports/`, with the acceptance sheet.
- **Renders:** every arm with its sidecars under the run's `renders/`.
- **Impact:** files under the shared trees and the three group roots that cite the frames of a non-matching package, with the count of files that could not be read.

## 9. Limits

- **Impact is a search.** A citation found is definite; one not found is a search result, not proof that nothing consumed the frames.
- **Private scratch is out of reach.** A package whose root composes another account's private files cannot be rendered here, and a gate run that was never sealed in `records/` cannot be inspected.
