# Group 1 Handoff Bundle, September 25 Freeze, Revision 7

The Group 1 Digital Twin handoff of September 25 after review 100 on request 81: revision 6 with the G1-05 sampler drawing each parameter from its own stream, the seeded draws and adopted records re-issued by a re-execution of the same attempt, the JWST specification recording the shader soft range it reports against, and the mission contract v1.1 citing the new proof set. Every other file of `group1_handoff_20260925_r6` is carried byte for byte; `provenance.json` names the source, branch, commit, size and sha256 of each file and whether it changed from revision 6.

## Contents

- [1. What Changed From Revision 6](#1-what-changed-from-revision-6)
- [2. Sampler Reproduction Contract](#2-sampler-reproduction-contract)
- [3. What Roman Measured](#3-what-roman-measured)
- [4. Reading The Earlier READMEs](#4-reading-the-earlier-readmes)
- [5. Status](#5-status)

## 1. What Changed From Revision 6

- **Sampler:** `validators/material_ranges.py` draws each parameter from its own stream. In revision 6 one stream served every parameter of the list, so holding one knob fixed moved 9 of the other 10 JWST draws for episode 0, and resolving both targets into one list moved 7 of the 11.
- **Draws and adopted records:** `materials/sample_draws.csv` and `materials/adopted_ranges_<target>.json` come from job 7374, which re-executed the notebook in attempt `material_ranges_v1__20260925T130945Z__apmc5__369f17` from its capture cache. Every measured launch was a cache hit, and the refused Roman solar-cell lower endpoint and its midpoint rung were refused again. The adopted bounds and every verdict are those of revision 6, with the statistics equal to 1.5e-13 stops. The JWST record names the new specification's sha256, and its Kapton normal-strength upper carries the soft-range note.
- **JWST specification:** `materials/jwst/material_ranges_v1.yaml` records the shader soft range (0, 1) of the sunshield normal strength as `soft_range`. A bound beyond it is kept and reported in the resolved parameter's notes, as the specification already said. Its bytes changed, so `python -m dtlib.material_ranges --adopted` refuses the revision 6 JWST record against it; use the specification and record of one revision together.
- **Mission contract v1.1:** `interface_v2/mission_contract_v1_1.yaml` states the per-parameter streams in its roughness row, and both randomized rows cite the proof set `docs/notebooks/material_ranges_v1_full_369f17_r2` of the re-execution, which supersedes `material_ranges_v1_full_369f17`.
- **Verdicts and figure:** `materials/endpoint_verdicts.csv` and the sidecar of `materials/endpoint_effects.png` come from the same run, so the materials folder rests on one run; their values differ from revision 6 by at most 1.5e-13 stops, and the figure's own bytes are unchanged.
- **Unchanged:** every other file of revision 6, including the Roman specification, the frozen files and the change notices.

## 2. Sampler Reproduction Contract

- **Key:** each parameter draws from `numpy.random.default_rng([seed, episode_id, zlib.crc32(key)])`, where `key` is `<target>.<family>.<parameter>` and `seed` is the project seed, 50.
- **Independence:** a draw depends on that key alone. The list's order, the other targets in it and any parameter held fixed change no other draw, so an ablation that fixes one factor leaves every other factor where it was.
- **Distributions:** a roughness or strength range draws log-uniformly between its bounds; a table draws uniformly among its candidates; a parameter whose bounds meet, or whose element has one table, returns that value.
- **Check:** `materials/sample_draws.csv` holds 64 episodes per target from the adopted ranges, for a consumer to compare against its own sampler.

## 3. What Roman Measured

- **Glare:** no Roman glare stratum was measurable. `noise_floor.json` of the run holds no Roman floor, and the silver-over-aluminium repeat measured nothing, so the Roman rows of `materials/endpoint_verdicts.csv` carry class luminance changes only. `README_r5.md` says each endpoint carries its glare change against the repeat floor, and that holds for JWST only.
- **Detected:** the Roman repeat is pixel-identical, with class floors of 1.4e-15 to 2.1e-14 stops and no clip spread, so a Roman class change detected against it means that the class changed at all, not that it changed beyond render noise.
- **Silver mirror:** its roughness effect rests on 2 lit views of the primary mirror class.
- **Solar cells:** the release renders `solar_cell_silicon` at `metallic_constant = 1` (`roman_inspect_scene_v0_2/layers/bus_surface_v1.usda`), so smoother cells mirror black space away from the sun. The refused lower bound is a result of that metallic cell model rather than of real cells, and it is re-measured if the cell model changes.

## 4. Reading The Earlier READMEs

- **`README_r6.md`:** the README of revision 6, for the G1-25 adapter schema and the G1-23 measurement specification.
- **`README_r5.md`:** the README of revision 5, for the material ranges, the change notices, the mission contract v1.1 and their validation. Its sampling bullet and its reading of the Roman verdicts are superseded by sections 2 and 3 here.
- **`README_r4.md`:** the README of revision 4, for the frozen files, the label and zone contract, the fault registry, the Roman release and the regression suite, read with the corrections `README_r6.md` names.

## 5. Status

- **Branches:** the changed files are on `apmc5/g1-05-material-ranges`, request 81, which is stacked on the Group 1 freeze branch of request 76.
- **Immutable:** this directory is a snapshot; revision 6 and the earlier bundles stay published and unaltered.
