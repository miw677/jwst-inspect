# U3 Adapter Contract

The stable boundary between a Group 2 perception prediction and the Group 3 policy, plus the minimal per-episode
report Group 3 returns. Code: [`u3_contract.py`](u3_contract.py). Adapter: [`group2_adapter.py`](group2_adapter.py).

| Item | Version | Where |
|---|---|---|
| Adapter API | `group3-perception-adapter-api-v1` | `ADAPTER_API_VERSION`; pin with hash in [`u3_adapter_api.json`](u3_adapter_api.json) |
| Prediction record (input) | `group2-perception-state-v1` | `PREDICTION_FIELDS` in `u3_contract.py` |
| Policy observation (output) | `jwst-inspection-state-v1`, 18 values | `OBS_*` in `autonomous/environment/definitions.py` |
| Report schema | `group3-inspection-report-v1` | [`u3_report_schema.json`](u3_report_schema.json) |
| Integration receipt | `group3-u3-integration-receipt-v1` | written by the `receipt` command below |

## 1. Pinned API and version policy

The pinned surface is the signatures of the adapter entry points (`PerceptionStateEstimate.from_mapping`,
`.to_policy_observation`, `prediction_to_policy_observation`, `predict_frame_states`, `copy_inspector_state`,
`serialize_inspector_state`, `Group2FrameBundle.model_input`). It also covers the prediction schema version, the
renderer names, the state component layout, the observation version, size and field slices, and the action size.

`tests/interface/group2/test_u3_contract.py::test_adapter_api_matches_pin_for_current_version` fails when any of
these changes while `ADAPTER_API_VERSION` stays the same. To make a breaking change:

1. Bump `ADAPTER_API_VERSION` (`-v2`, ...).
2. Run `python -m interface.group2.u3_contract api` and add its `version`, `sha256` and `surface` as a new entry in
   `u3_adapter_api.json`. Keep the old entries.
3. Say what changed in the merge request, and notify Groups 1 and 2.

Internal edits that leave the surface alone (bodies, comments, private helpers) need no bump.

## 2. Minimal report schema

Every report record has 7 header fields: schema, adapter API version, observation version, episode schema, scene,
policy and render condition. It then has 23 episode fields read by name from `episodes.csv`
(`jwst-episode-metrics-v12`):

- identity, steps and duration
- status and success
- coverage
- range and standoff error
- speed and path length
- translation effort, in N·s, which is an impulse and not propellant mass
- abort outcome
- safety violation counts

Each field carries a type and a unit. A `float|nan` field holds `nan` when the event did not happen, for example
`abort_response_time_s` with no injected abort. `build_report()` builds one record and `validate_report()` checks
it.

## 3. Integration receipt

```bash
# from autonomous/src/jwst_code, any CPU environment with NumPy (no Isaac, no GPU)
python -m interface.group2.u3_contract receipt --episodes-csv <run>/episodes.csv \
    --scene jwst --policy scripted --render-condition none --out <dir>
python -m interface.group2.u3_contract check <dir>/receipt.json     # re-runs it; exit 0 when it still holds
```

The round trip does two things:
- It sends one prediction per renderer (`realtime`, `pathtraced`) through the adapter. It then checks the
  observation shape, that the observation equals the core's own observation for the same state, that frame and
  renderer identity are kept, and that the state round-trips through `serialize_inspector_state`.
- It builds and validates the report for one recorded episode.

`receipt.json` records the input hashes, the API hash, every check and the command that regenerates it.
`report_schema.json` is written next to it. Exit codes: 0 passed, 1 failed.

## 4. Raising adapter defects (Groups 1 and 2)

Open an issue on the Group 3 repository of record, `gitlab.com/gwen-sarapata/jwst_inspect-autonomous`, with the
label `adapter-defect`. Include:

- the failing input record
- the adapter's error output
- the `ADAPTER_API_VERSION` you used

If you can't reach GitLab, raise it at the Saturday all-hands.

Group 3 answers with a fix published under a new version, per section 1. The proposed response time is
2 working days to acknowledge and 5 to publish a fix. It takes effect once it is recorded in
`/data/groups/autonomous/decisions.md`.
