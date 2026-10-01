# Group 3 -> Group 2 U2 handoff package (v0.1-provisional)

**Status: PROVISIONAL.** Generated from `88684cb4bd00f8acf2a2040baccd69982a5463a7`
(`main`). This package passes Group 3's own validator only.
Group 2's receiving test and acceptance receipt are separate and have not been issued.

## What is inside

- `contract/u2_fixture_contract.json` - the provisional column, unit, frame and timing definitions.
- `nominal/` - deterministic scripted inspection trajectory (seed 20260904,
  400 steps at dt 0.1 s).
- `fault_observation_dropout/` - the same seed with one temporal fault; see its `fault.json`.
- `tools/u2_handoff.py` - validator and consumer example (standard library only).
- `manifest.json` - revision, hashes, resolved configuration, limitations, destination and acceptance state.

Each fixture has four streams: `truth_state.csv` (**restricted** answer-key state), `observations.csv`
(permitted stream the controller actually consumed, with acquisition and receipt times and validity),
`commands.csv` (commanded vs applied action, the applied interval and the next-state index) and `events.csv`.

## Synthetic, not measured

Rows come from the real task core and scripted controller driven by a stand-in rigid-body integrator.
There is no PhysX, no Isaac scene, no rendered image and no sensor model. Treat it as a schema and timing
fixture, not as flight evidence.

## Validate and consume

```bash
python tools/u2_handoff.py validate .
python tools/u2_handoff.py consume fault_observation_dropout --window 10
```

## Missing upstream contracts

- `group2_schema`: MISSING at source revision (benchmark/interface/synthetic_schema_v0.json is an older rendered-frame description, not the U2 contract)
- `group2_validator`: MISSING at source revision
- `measurement_register.yaml`: MISSING at source revision (G2-16 deliverable)
- `observation_contract.json`: MISSING at source revision (G2-16 deliverable)
- `u1_frozen_contract`: MISSING at source revision (no file under autonomous/interface or jwst_code)
- `c_scripted_gate_evidence`: MISSING at source revision (gate.json lives under an ignored output root)

## Publication destination

TBD: needs Group 3 team approval (candidates: merge request to main under autonomous/interface/, or the shared workstation release path agreed with Group 2)
