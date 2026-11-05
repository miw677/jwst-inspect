# Solar System Observatory Handoff Record

We keep here the G1-29 handoff record of the Solar System Observatory and VERITAS H inspection mission as it was integrated into the package layout on 2026-09-19. The operator guide is `docs/guides/solar_system_observatory.md`; the requirement record is `research/studies/reuse_reproduction/protocols/native_observatory_v1.md`; the Group 3 contract is `interface/v2/observatory_state_provider_v0.md`.

## Contents

- [1. Files](#1-files)
- [2. Reading Order](#2-reading-order)
- [3. Frozen Legacy Copy](#3-frozen-legacy-copy)
- [4. Open Mission Experiments](#4-open-mission-experiments)

## 1. Files

- **`handoff.md`:** the complete AI and engineering handoff: accepted plans, status vocabulary, locations, native session recovery, controls and tools, architecture, the OBS-00 to OBS-21 requirement ledger with six status axes each, evidence register, remaining mission and visual work, successor sequence, reproduction and publication steps.
- **`north_star.md`:** the original request preserved verbatim with every later clarification and the final closeout steering.
- **`request_history.md`:** the chronological request text and accepted plans extracted from the development conversation, authentication material omitted; its extraction manifest stays in the development attempt's handoff package.
- **`warning_inventory.md`:** every Console warning and error met during development with symptom, evidence, failed approaches, disposition and next step.
- **`study_decisions.md`:** the study-level decision log as it stood at relocation; new scope decisions go to the group `decisions.md`.
- **`retirement_inventory.csv`:** every file of the legacy study classified keep, consolidate or retire, with the reason, the target location and the OBS requirement or test that cited it.
- **`relocation_map.csv`:** legacy path to package path for every file that moved.

## 2. Reading Order

Read `handoff.md` first, then the requirement ledger inside it for the axis-by-axis status, then `warning_inventory.md` before touching the runtime. The receipts every number cites live under the development attempt `/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260918T014101Z__apmc5__c3fe99/attempt`; the verification notebook set under `docs/notebooks/native_observatory_v1_full_<hash>/` re-hashes them.

## 3. Frozen Legacy Copy

`/data/groups/digital_twin/records/runs/reuse_reproduction/snapshots_20260927/observatory_legacy_20260919/directory/` holds the study folder, the Kit extension, the working registry and the desktop entry as they were before relocation, sealed read-only with their paths rewritten to the record (`seal.json` lists the rule; `manifest.csv` keeps every file's digest before and after), with `MANIFEST.sha256` over every file, `COPY_RECORD.json` naming the source paths and base commit, and `inventory_classifier.py`, the script that produced the retirement inventory. Retired files, including the historical `implementation_notes.md`, are read there.

## 4. Open Mission Experiments

Every remaining item of the handoff's successor sequence is declared as an experiment of the reuse and reproduction study under `research/studies/reuse_reproduction/experiments/` and has an attempt allocated in its owner's private scratch, named below by id; another member allocates their own with `tools/allocate_attempt.py` rather than reusing it. Each declaration names the OBS requirements it advances, its successor step, its outputs and knobs, and the evidence bar; every attempt records the publication `PUBLICATION.json` as its input.

- **`observatory_startup_fit_v1`:** `observatory_startup_fit_v1__20260920T000743Z__apmc5__4e5656`
- **`observatory_recorder_lifecycle_v1`:** `observatory_recorder_lifecycle_v1__20260920T000743Z__apmc5__5224aa`
- **`veritas_local_encounter_v1`:** `veritas_local_encounter_v1__20260920T000743Z__apmc5__40a2bd`
- **`roman_stationkeeping_v1`:** `roman_stationkeeping_v1__20260920T000743Z__apmc5__ea38c4`
- **`veritas_connected_mission_v1`:** `veritas_connected_mission_v1__20260920T000743Z__apmc5__d437f1`
- **`observatory_sun_earth_layers_v1`:** `observatory_sun_earth_layers_v1__20260920T000743Z__apmc5__8a9edd`
- **`observatory_acceptance_performance_v1`:** `observatory_acceptance_performance_v1__20260920T000743Z__apmc5__7a0fea`
