# Interactive Simulation Performance: Root Causes and Fixes

## Contents

- [Purpose](#purpose)
- [How It Was Measured](#how-it-was-measured)
- [Root Causes Found and Fixed](#root-causes-found-and-fixed)
- [Old Against Optimized](#old-against-optimized)
- [Ruled Out](#ruled-out)
- [Removed](#removed)
- [Open Items](#open-items)
- [Reproduction](#reproduction)
- [Evidence](#evidence)

## Purpose

The owner reported that objects jump and the scene is slow in the Solar System Observatory, while the GPU shows little memory or compute use. We traced the causes on the VERITAS H inspections of JWST and Roman, the recorded survey and the Director's existing camera transitions. The work was done on branch `apmc5/observatory-motion-optimized` from c6744bf, behind the "Solar System Observatory Optimized" launcher, and compared against the old launcher's version (61ebd05). Every state the viewport draws is a state the orbital solver, the proximity solver or the recorded archive computed; nothing is interpolated or animated.

## How It Was Measured

`tools/observatory/motion_benchmark.py` drives a live session through the same actions as the Director and samples every rendered frame with `src/observatory/native/native_frame_probe.py`. It records the accepted physical epoch, whether a new solver state landed, loop time, the observatory's phase times, garbage-collector pauses, projected screen positions, GPU samples and per-thread CPU. `src/observatory/motion_metrics.py` scores them. The scenarios are in `config/observatory/simulation_benchmark_v1.json`:

- The live JWST and Roman encounters at a requested 60 simulated seconds per wall second, seen from the telescope-anchored overview and the VERITAS H mounted sensor.
- The recorded survey at 150x from the existing telescope presets.
- Five existing focus transitions, paused, so their frame cost is measured apart from physics.

The chase preset and scripted camera motion are not used. Each change was A/B tested by alternating settings in one session, or in fresh sessions when first-visit loading mattered, on the Max-Q card (display `:0`).

## Root Causes Found and Fixed

| Cause | Evidence | Fix | Result |
|---|---|---|---|
| The transport advanced one frame's wall time per physical request and dropped every frame spent waiting on the solver | Live encounter 12-17 s/s at a requested 60; 0.2 s cycles of about three frames, 3.9 s per interval | Waited wall time carried into the next request (`OBS_TRANSPORT_CARRY_S` 0.5 s; captures and recordings keep one frame per step); a step past the 5 s solver interval is flown as a chain of up to two intervals (`OBS_ENCOUNTER_CHAIN_MAX`) | 32-36 s/s |
| Interval receipts were serialized on the solver's critical path with the standard library's pure-Python JSON encoder (indent disables the C encoder) | 40-50 ms of a 92 ms child interval for a 2.5 MB receipt | A writer process writes each receipt with the same `persist_interval` call one interval behind its answer (`OBS_ENCOUNTER_RECEIPT_LAG` 1 in the interactive runtime; 0 for `EncounterService` used directly); a handoff flushes first and closing drains | 44-50 s/s; receipts identical except `created_utc`, checkpoint cores byte-identical |
| The proximity kernel's numba cache was written beside each session's fresh source copy and never found again | 6.9-8.0 s from Play to the first solver state on every session | The launcher copies the compilations of an unchanged `encounter_kernel.py` from the previous snapshot (numba's own stamp check applies) | 0.035 s |
| Kit ran about 270 threads, a spinning TBB pool among them, in a 12-CPU allocation | 78 ms main-thread stalls in every transition, with or without the observatory's own update subscribed; 45 percent system time | `OBS_LAUNCH_CPUS` 32 (films already used 32) | Transitions from 13-28 to 0-4 frames over 50 ms in fresh sessions |
| Kit stepped PhysX over 1636 kinematic colliders that never touch; the solvers own every transform | 150x playback: 55-113 frames over 50 ms stepping, 17-63 without | `OBS_PLAY_SIMULATIONS` 0 by default, as films already did | Medians 2-5 ms lower |
| Stop Encounter refused while the last state was in flight | Seven console errors when Stop followed Pause | Stop holds the transport, lets the state land and commit, then stops | No errors |
| The overlay's trail check halted the runtime when an encounter was initialized again at the same epoch from another state | Two halts: after the recorded mission ran, and on handover from it | The trail remembers which initialization wrote each branch and starts afresh for a new one | No halts |
| Evicting the whole hidden-tile backlog in one update | One 112 ms frame near Earth | At most eight tiles per update (`OBS_TERRAIN_EVICT_PER_UPDATE`), only in an update with terrain commit budget left (`OBS_TERRAIN_COMMIT_BUDGET_S`) | Backlog clears over a few frames |

## Old Against Optimized

Both versions ran as shipped, in fresh sessions, on the same attempt (c3fe99), the same card and the same benchmark. The only differences were the code and the launcher defaults.

| Scenario | Old 61ebd05 | Optimized |
|---|---|---|
| JWST live, overview: simulated s/s at 60 requested | 15.7 | 49.0 |
| JWST live, mounted camera | 13.7 | 43.5 |
| Roman live, overview | 15.6 | 50.2 |
| Roman live, mounted camera | 16.9 | 48.1 |
| Solver states reaching the screen per second (live) | 7.6-9.6 | 4.4-5.1 |
| Frames over 50 ms in the live windows | 18-49 | 5-29 |
| Four transitions after the first: frames over 50 ms, total | 22 | 2 |
| The same four: worst p99 frame | 78 ms | 37 ms |
| Earth to JWST (first visit, terrain authoring) | 8 over 50 ms, p99 91 ms | 10 over 50 ms, p99 127 ms |
| Recorded survey at 150x | archive names unsupported | 150 s/s, median frame 22-25 ms, 8 frames over 50 ms |
| Console errors over the run | 3 | 0 |

Fewer solver states per second is the price of larger solver steps. Each drawn state is still a complete solver state, and the physical rate is three times higher.

## Ruled Out

Each of these was A/B tested and did not explain the stalls:

- Garbage-collector pauses: none over 20 ms.
- The runtime's 10 Hz refresh: about 2 ms in total.
- Label relayout: no measurable cost.
- The console's info echo.
- The antialiasing mode: DLSS and TAA gave the same results.
- The RTX geometry streamer: first-visit stalls of 0.8 to 2.4 s appeared once with it on and never in fresh sessions either way.
- The orbit-path overlay.
- The benchmark's own GPU sampler.

Apparent-size hiding of sub-pixel spacecraft stays; without it the median frame rose from 16 to 35-47 ms.

Asynchronous rendering was not adopted: it cannot collect the synchronized scientific frames the mounted cameras record.

## Removed

A display clock that drew curve-fitted states between solver states, and extra chase-camera attitude modes, were built and then removed at the owner's direction. They showed positions the physics never computed. The viewport draws only accepted states.

## Open Items

- **Terrain tile authoring:** 22 ms per tile on the main thread, about 8 ms building the tile in a staging stage and the rest copying it into the live stage. This dominates the first Earth-to-JWST transition. Authoring directly into the live layer at the Sdf level inside one change block would remove the copy; the content must be proven identical.
- **150x recorded playback:** median frames are 22-25 ms against about 9.5 ms of observatory Python per frame. The remainder is render-side work for a scene that changes every frame, and needs Kit's own frame trace, captured from launch.
- **Live solver ceiling:** throughput is about 50 of the requested 60 s/s, now bounded by the proximity kernel's own integration, about 50 ms per 5 s interval.
- **Depth readback:** the overlay reads back the viewport depth at 20 Hz while the view changes. Detaching it removed about a third of the remaining long frames in transitions.

## Reproduction

```bash
python tools/observatory/motion_benchmark.py \
  --config config/observatory/simulation_benchmark_v1.json \
  --connection "$OBS_ATTEMPT/connection.json" --attempt "$OBS_ATTEMPT" \
  --label <label> --gpu <card UUID> \
  --scenario inspect-jwst-live --scenario inspect-roman-live --scenario survey-playback --scenario transitions \
  [--apply '{"environ": {"OBS_ENCOUNTER_RECEIPT_LAG": 0}}']
```

Results land in `<attempt>/outputs/validation/motion_benchmark/<session>/<stamp>_<label>/`, with `summary.json` holding the headline and each window's `frames.json` and `metrics.json`.

## Evidence

Sealed copies live under `/data/groups/digital_twin/records/runs/reuse_reproduction/`: `$O` = `native_observatory_v1__20260925T230719Z__apmc5__705060/attempt`, the motion benchmarks and suite receipt of that attempt, and `$R` = `snapshots_20260927/c3fe99_motion_benchmark/directory`, the motion benchmarks of attempt `native_observatory_v1__20260918T014101Z__apmc5__c3fe99`.

- **Old against Optimized, full:** `$R/f70e4ddbf7b74abba103b53c05617e4e/20260926T030651Z_old-61ebd05` and `…/206b92f999544969beb06c459a232331/20260926T031139Z_optimized`.
- **Old against Optimized, transitions first:** `…/554f62620bb74140aa491d6a9c4cebb8/20260926T031841Z_tr-old-61ebd05` and `…/5288db8d31a04ae7b96dad05bc6679c2/20260926T032055Z_tr-optimized`.
- **CPU allocation, fresh sessions:** `$O/outputs/validation/motion_benchmark/102d1f452ad4468bafbcbc612b525dcf/*_fresh-12cpu-b` and `ef6063d5a4974013aaab6e4d013d7b07/*_fresh-stream` at 12 CPUs; `da2990f6e9fb48a0850eb62233daaf22/*_fresh-32cpu` and `185ea3dedea948158bbf76cfc04517b8/*_fresh-32cpu-b` at 32.
- **Receipt writer:** `24a0b31058c34e71837bb7b5fd9818dd/*_lag1-*` and `*_lag0-*`. The equality proof is component suite `$O/outputs/validation/component_suite/20260926T024506Z_container_f96a5e` (282 tests, including `test_receipts_written_after_the_answer_equal_those_written_before_it`).
- **Transport carry and chain length:** `73e1fce736d64461b70b3234fa516585/*_perframe-*` and `*_carry-*`, `7d32bf570d5e498c95e6d069cb096c49/*_c32-*`, `24a0b31058c34e71837bb7b5fd9818dd/*_chain*`.
- **PhysX stepping:** `7d32bf570d5e498c95e6d069cb096c49/*_physx-*`.
