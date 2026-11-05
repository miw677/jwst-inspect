# Roman Transfer Configurations Protocol V1

Task card G1-25 asks Group 1 for separate untouched and limited-adaptation Roman evaluation configurations, handed to Group 2 (G2-25) and Group 3 (G3-21), who own the training and test isolation. This protocol produces them from their sources and records what the derivation shows.

## Contents

- [1. Question](#1-question)
- [2. Known Before The Run](#2-known-before-the-run)
- [3. Method](#3-method)
- [4. Acceptance](#4-acceptance)
- [5. Reported, Not Judged](#5-reported-not-judged)

## 1. Question

Can both configurations be derived entirely from the frozen mission contract, the pinned Roman and JWST releases, the target layers and the published label contracts, with one environment shared by both modes, so that a consumer can verify every value against its source?

## 2. Known Before The Run

- **Contract:** mission contract v1.3 is frozen and its `transfer` scenario flies the Roman v4 release with the same inspector and controller as the nominal scenario.
- **Releases:** Roman v4 and JWST v2 are published with green release gates; their zone shells carry an authored envelope ratio and radius.
- **Consumer map:** Group 2's `roman_jwst_common_classes_v1.json` was merged with request 164 as a draft; it is read, never edited.

## 3. Method

- **Generate:** `tools/build_transfer_configs.py` reads `config/targets/roman/transfer_evaluation.yaml`, derives the environment block once and writes both configs into the attempt, with a report of the derived facts and of the consumer map's coverage of the crosswalk.
- **Compare:** the tool compares each generated config with the committed file at the run's commit.
- **Adapter checks:** `programs.target_adapter_check` judges the Roman and JWST target layers against the scene contract each release ships.

## 4. Acceptance

- **TC-01:** both generated configs equal the committed files byte for byte.
- **TC-02:** both configs carry the same environment and the same environment sha256.
- **TC-03:** the Roman and JWST target adapter checks pass.

## 5. Reported, Not Judged

- **Zone heights:** each zone shell's height above the bounding sphere, against the contract's minimum clearance, for both targets.
- **Dynamics:** the encounter parameters that differ between the targets, and the target's point gravity at the survey and minimum-clearance spheres against the controller's position authority at the arrival tolerance.
- **Taxonomy:** shared and one-sided families and class names, and the consumer map's unmapped families, unsupported families, guard gaps and the release its Roman contract cites.
