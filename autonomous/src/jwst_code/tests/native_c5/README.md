# Native C.5 safety cases

This test lets normal Scripted flight run first, then injects one inward velocity change.
There are four cases: Approach / Inspection, each with a boundary breach and a near-miss.
The two cases in each pair use the same normal-flight prefix and the same injection position.
Only the inward speed differs. The injection does not move the spacecraft to a new position.

`run_c5_case.py` is a test-only runner around the ordinary Isaac entrypoint. It keeps the controller,
scene, force limits, phase rules and safety thresholds unchanged. It records both the test setup and
the real per-step telemetry. `--reference` checks the paired injection point; `--evaluate-only`
checks an existing CSV without starting Isaac or requesting a GPU.

## Saved native evidence

All four cases passed on 2026-10-01 in Slurm job 9333, using GitLab main `0b4135a` plus this test runner.
The shared team result is:

```text
/data/groups/autonomous/runs/c5_safety_20261001_1955_hzhang_0655
```

Start with `README.md`, `safety_comparison.png` and `summary.json` in that directory.
Each case also has `protocol.json`, `injection.json`, `test_result.json`, and the normal
`metrics/telemetry.csv`, `episodes.csv` and `manifest.json`. The small `evidence.tar.gz` bundle
and `SHA256SUMS.json` preserve the records needed to check the findings.

| Case | Normal flight first | Total steps | Closest distance outside keep-out | Expected result |
|---|---:|---:|---:|---|
| Approach breach | 33.5 s | 449 | -0.0391 m | Safety termination |
| Approach near-miss | 33.5 s | 1,600 | +1.1724 m | Brake and resume Inspection, zero violations |
| Inspection breach | 50.5 s | 606 | -0.0371 m | Safety termination |
| Inspection near-miss | 50.5 s | 1,600 | +0.1781 m | Brake and resume Inspection, zero violations |

The actual scene keep-out radius is 19.690357 m. The near-miss band was declared as 0–2 m
outside that boundary before running. Both near-miss flights finish their planned 160-second budget.
Their `timeout` end reason means that budget ended, not that the simulator stalled.

The breach cases deliberately inject speeds above the normal 0.8 m/s cap, and retain those
speed violations. They are passing safety tests, not safe or successful inspection flights.
They stop at the first recorded keep-out violation; this is not a JWST mesh-contact test.
Inspection means the phase at injection: the normal recovery logic can then switch to Approach.
Four fixed cases do not establish reliability for all seeds or all possible faults.

## Repeating or checking a case

Use a personal checkout and a new output directory. Native runs need the workstation Isaac
environment and a Slurm GPU allocation. The saved `submission.json` and `run_suite_corrected.sh`
show the exact resource request and four-case sequence. Do not rerun into the evidence directory.

An existing record can be checked using CPU-only Python:

```bash
python tests/native_c5/run_c5_case.py --phase inspection --outcome near_miss \
  --output /data/groups/autonomous/runs/c5_safety_20261001_1955_hzhang_0655/inspection_near_miss \
  --evaluate-only
```

The first report parser expected numeric CSV booleans. It was fixed to accept `True` / `False`,
then checked the original unchanged telemetry. The original runner and logs remain in the shared
result alongside corrected copies. A Slurm exit code alone is never the test verdict.
