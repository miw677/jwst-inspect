# G1-24 Fault Pack v1

**Retracted October 5, 2026.** The owner retracted fault pack v1 and withdrew its findings because its damage was not physical (D-apmc5-300); its proof sets are no longer published as evidence (D-apmc5-522). Use `jwst_anomaly_scenes` v1 at `/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v1/` and fault pack v2, described in `docs/findings/fault_pack_v2_anomaly_scenes_finding.md`; this page stays as the record of what v1 held.

The G1-24 multimodal anomaly ground truth and fault-injection pack for JWST v2 and Roman v3, with the G1-12S visual variants it carries, for Yaimara Gonzalez Pineiro (Group 2 diagnosis) and Arturo, Chi Chun, Gwen and Jonathan (Groups 2 and 3). It supersedes the unexecuted taxonomy pilot of request 141 and is requested as `digital_twin/fault_pack` version `v1`.

## Contents

- [1. What The Pack Holds](#1-what-the-pack-holds)
- [2. How It Was Built](#2-how-it-was-built)
- [3. What To Rely On](#3-what-to-rely-on)
- [4. Limits](#4-limits)

## 1. What The Pack Holds

- **Visual variants:** for each target and severity band, a USD variant layer over the pinned scene with one isolated selection per family (blanket loss, membrane or panel tear, micrometeoroid crater), one truth record per family and matched healthy and damaged captures for a site-centred close-up, the published reference view, an occlusion control and a below-resolution control, each with its damage mask.
- **Temporal episodes:** for each target, 100 seeded survey starts, each with a healthy control, and every attitude-estimate, thrust and power command at three bands; dynamic faults carry their own step-rate truth tables, attitude-estimate faults reuse the healthy truth and are applied when the channel is sampled.
- **Tables and reports:** event-level truth, a spatial-mask index, channel observability per fault and channel, matched pairs, the plausibility report, the frozen sample budget against what the runs achieved, the reproduction checks and the JWST and Roman benchmark, all indexed by paths relative to the pack folder.
- **Sampling example:** `sampling_example.py` loads one observable visual pair with its mask and one thrust-fault episode pair with its command from the pack alone.
- **Proof media:** `media/` carries per-target close-up severity strips, healthy/damaged flip videos, paired-episode videos of a severe thrust fault and a severe attitude-estimate bias, and the benchmark figure, each with a sidecar.

## 2. How It Was Built

- **Registries:** `config/targets/jwst/fault_registry.yaml` and `config/targets/roman/fault_registry.yaml` (schema `fault_registry_v2`) name every family by a cross-target class, select sites by semantic class and material family and freeze the sample budget (D-apmc5-289, D-apmc5-290).
- **Visual runs:** `g1_12s_anomaly_variants_v2`, one Slurm job per target and band. Craters and tears replace a grown patch of same-material faces with a conforming mesh; a blanket loss removes the whole layer stack behind its site and is kept only when, seen from the reference camera, the peeled stack exposes a different material or open space (D-apmc5-292, amended by D-apmc5-296). Every pair's label is measured from its own capture; below resolution outranks every other state.
- **Episode run:** `g1_24_fault_episodes_v1` replays the retained JWST and Roman survey encounters. With the fault hook inactive the replay reproduces the retained states with zero difference (D-apmc5-291); a fault's signature in a channel is scored against two healthy draws over the same window.
- **Pack run:** `g1_24_fault_pack_v1` validates every input run, measures masks on the GPU, regenerates every command and replays one dynamic fault per target and family to check reproduction, and stages the pack with its manifest and `REPRODUCE.json`.

## 3. What To Rely On

- **Labels:** a visual pair is an observable positive only when its capture measured RGB contrast above the same-prim surround. Resolvable close-ups without contrast are labelled unresolved, never positive.
- **Temporal verdicts:** a channel verdict compares a faulted stream with its matched healthy control; it shows that a fault's signature exceeds the G1-23 noise in that channel, not that a deployed detector without the control would find it.
- **Truth access:** every truth field is `simulator_truth.damage_labels`, supervision and evaluation only.
- **Issues:** report problems as issues against the published version; the values are frozen by Group 1 and no sign-off is needed.

## 4. Limits

- **Assumptions:** severity bands, onsets, durations and the crater, tear and blanket representations are design assumptions where the registries say so.
- **Power faults:** battery housekeeping is not on the G1-23 observable allowlist, so power faults are scored as housekeeping truth; their thermal coupling stays pilot-only until the G1-26 validation of October 16.
- **Thrust faults:** a thrust fault scales one nozzle, so its signature is bounded by how often the guidance fires that nozzle inside the window.
