# G1-24 Fault Pack

Multimodal anomaly ground truth and fault-injection pack for JWST and Roman, built by one code path from each target's fault registry (cards G1-12S and G1-24).

## Contents

- [1. What It Holds](#1-what-it-holds)
- [2. How To Sample](#2-how-to-sample)
- [3. Truth Access](#3-truth-access)
- [4. Provenance](#4-provenance)

## 1. What It Holds

- **Visual variants:** `visual/<target>/<band>/` holds the USD variant layer over the pinned target scene, one truth record per family, matched healthy and damaged captures for a close-up, the published reference view, an occlusion control and a below-resolution control, with damage masks and the Group 2 handoff.
- **Temporal episodes:** `temporal/` holds every command, each healthy control's and each dynamic fault's step-rate truth tables, the episode index, the channel statistics against their null and the detection summary.
- **Tables:** `event_truth.parquet`, `spatial_masks.parquet`, `channel_observability.parquet` and `pairs.parquet` index everything above with paths relative to this folder.
- **Reports:** `plausibility_report.json`, `sample_budget.json`, `reproduction.json`, `benchmark_visual.csv` and `benchmark_temporal.csv`.
- **Registries:** the two fault registries and the shared truth schema this pack was built from.
- **Media:** `media/` holds each target's close-up severity strip, a healthy/damaged flip video of every close-up, a paired-episode video of a severe thrust fault and a severe attitude-estimate bias, the close-up contact sheet and the JWST and Roman benchmark figure, each with a sidecar of the numbers it shows.

## 2. How To Sample

Run `python sampling_example.py <this folder>`. A visual positive is a pair whose `observable_positive` is true; below-resolution and occluded pairs are labelled positives that are never observable positives. A temporal pair joins its healthy control and its faulted episode on one episode id; attitude-estimate faults reuse the healthy truth and are applied when the channel is sampled, exactly as the command describes.

## 3. Truth Access

Every truth field is `simulator_truth.damage_labels`: supervision and evaluation only, never a sensor-conditioned policy input.

## 4. Provenance

`REPRODUCE.json` names the commit, the entry points, the environment, the published inputs and the sealed run records every file came from; `PACK_MANIFEST.csv` carries every file's digest.
