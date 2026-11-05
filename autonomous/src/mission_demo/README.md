# Mission Demo Video

One video of one continuous simulated mission of the JWST inspector: an Option A coverage flight on camera-only
navigation, damage detection with targeted revisits, a two-minute hover at a confirmed damage site, and the return
HOME. The look follows the earlier 63-capture mission video; the additions are a path-traced third-person view, the
navigation camera with its landmarks, telephoto and thermal frames of the damage, the detector's scores, hover plots
and a phase timeline.

The current cut: `/data/groups/autonomous/runs/mission-demo-ccoffrant/out/demo-a0507/jwst_mission_demo_1080p.mp4`
(and `_720p.mp4`). Numbers, hashes and the shot list are in `RESULTS.md` next to this file.

## What Is Shown, Exactly

| On screen | Where it comes from |
|---|---|
| Flight path, capture dots, damage markers, clock, position error, clearance | The mission's own logs (`trajectory`, `events`, `captures`, `score.json`) |
| Actual RGB input, Flown prediction | The science frames and the frozen U-Net's output during the flight, written out read-only by `demo/fly.py` |
| Navigation camera, green and amber landmarks | The flown navigation frames (fast raster) and the flight detector's detections on them |
| Third-person view | Path traced after the flight at the logged true poses (`camera_nav/tools/render_video_frames.py`); for the viewer only |
| Telephoto frame, site crop, healthy inset | Path traced after the flight at the logged true pose in Group 1's damage stage (`tools/site_frames.py`), damaged and healthy scene |
| Detector p | The Stage 2 CNN run after the flight on those frames (`tools/score_frames.py`), using the leave-sites-out fold that never saw that site |
| Thermal zoom frame, tear contrast | Group 1's LWIR scene at the logged true pose (`tools/lwir_frames.py`), with their thermal record and rule of record |
| Hover plots | Distance of the true position from the hold point, and speed, from the mission's 1 Hz log |

Scope, stated plainly:

- **One selected flight, not a statistic.** The start (`dfin070`, PPO seed 53) was chosen from the study's FINAL camera
  flights because it flew all three damage families and met all four coverage targets. Up to the hover its trajectory
  equals the study's flight `fc-ppo53-dfin070` at every logged second. Study results stay in the damage-revisit package.
- **The hover site was chosen by looking at the frames.** A first flight (`missions/demo-dfin070`) hovered at the first
  confirmed crater, A0503, and a strut hides that site from many of the poses around it. The flown cut hovers at A0507,
  the next target, which sits in the open on a mirror segment.
- **The frame detector does not drive the flight.** In flight, as in the study, the Stage 2 cue is drawn from the
  detector's out-of-fold score table for each candidate's closest coverage look (`dmg/detect.py`), and a target counts as
  confirmed by Group 1's observability rule at the true pose (`dmg/observe.py`). The frame scores on screen are a
  separate, after-the-flight run on real rendered frames.
- **Damage is not scaled up, and lighting is not tuned for detection** (D-apmc5-502). Telephoto frames use the fault
  pack's lighting preset for the site's family, as Group 1's renders do, not the mission's Sun. Crater and perforation
  sites are about 3 to 4 pixels across, so the crops are small on purpose.
- **Navigation is camera, IMU and declared star tracker.** The plant and the scoring use true state, as in every study
  mission; the controller and the choosers do not.
- **Actuators are ideal** (8 N), as in the study. Delta-v is reported as flown and is well above the 1 m/s plan budget.
- The Milky Way behind the schematic is illustrative (ESO/S. Brunier, CC BY 4.0; `assets/SOURCE-backdrop.txt` in the run folder).

## Layout

- `demo/fly.py`: wrapper that runs the unchanged `dmg.mission` loop with the hover phase, and writes out frames the
  flight already computes. Nothing it writes feeds back into the flight.
- `demo/hover.py`: `HoverRevisitPhase`, the study's `RevisitPhase` plus a hold at the first confirmed target of a chosen
  family. The revisit budget grows by the hover time, so the chooser sees the same time left.
- `tools/detector_folds.py`: the Stage 2 fold models, same data, folds and seeds as `damage_revisit/tools/detector.py`.
- `tools/site_frames.py`: shot list from the mission log, telephoto renders at the flown poses, and `check`, which
  re-renders one of Group 1's poses and compares.
- `tools/score_frames.py`: detector on those frames: score at the site's pixel, same pixel in the healthy render, and a
  score map over the whole frame.
- `tools/lwir_frames.py`: thermal zoom frames of the tears at the flown poses (Group 1's `jwst-dt` environment).
- `tools/schematic_geometry.py`: telescope triangles for the schematic.
- `tools/compose.py`: the compositor, CPU only. Draws every frame and encodes 1080p and 720p.
- `../../sbatch/mission_demo/`: `demo.sh` (one entry point), `env.sh`, and the job scripts under `jobs/`.

The study code is not edited: `dmg/`, `oa/` and the FINAL registry stay as tagged (`dmg-final-v1`).

## Verification

Workstation Slurm jobs of this package, 4 Nov 2026 (logs in `<run folder>/logs`):

| Check | Job | Outcome |
|---|---|---|
| Flight wrapper and hover, `demo.sh smoke` | 38173 | Ran on 7 slices in 23 min: revisits from 200 s, 30 s hover at the first confirmed crater, stop at 900 s (`missions/smoke-1793808588`) |
| Detector folds, `demo.sh folds` | 38243 | Platt fit and held-out AUC (0.985) equal the study's recorded `detector/v1/metrics.json` |
| Telephoto pipeline, `demo.sh check` | 38244 | Re-rendered Group 1's A0507 site pose: median ratio to their frame 1.0006, mean absolute difference 4.1e-5 in HdrColor (`verification/`) |
| Third-person frames, `demo.sh chase` | 38245 | Four frames rendered |
| Thermal frames, `demo.sh lwir` | 38192, 38268 | All three tears measured in Group 1's environment |
| Detector scores of this cut, `demo.sh score` | 38295 | `site/demo-a0507/scores.json` |
| Video encode, `demo.sh video` | 38311 | `out/demo-a0507/`, full decode clean |

The flight is deterministic. Up to the hover the demo mission matches the study's flight `fc-ppo53-dfin070`, which was flown
on the workstation's admin card, to about 2e-15 m at every logged sample (`RESULTS.md`).

Not done: a full-length re-flight of this exact mission, hover included, on the shared card. The smoke flight covers the
hover code on the shared card, and the flight above covers the coverage leg; the full `demo.sh fly` step needs a fresh
measured plan.

## Rebuild

Needs the camera-navigation runtime once per member (`autonomous/sbatch/camera_nav/cnav.sh setup`). From this worktree:

```bash
DEMO=autonomous/sbatch/mission_demo/demo.sh
$DEMO setup                                 # inputs -> MD_WORK; put the credited photo in MD_WORK/assets
$DEMO fly demo-a0507 dfin070 53 --hover-key A0507   # the mission, about 25 min on a quiet card, up to about 4 h when shared
$DEMO folds                                 # detector fold models
$DEMO shots demo-a0507
$DEMO site demo-a0507                     # telephoto frames (6 slices)
$DEMO score demo-a0507
$DEMO lwir demo-a0507                     # thermal frames (2 slices)
$DEMO chase-all demo-a0507                # third-person frames, three spans; resumable
$DEMO video demo-a0507 --preview 3000,5900,6400
$DEMO video demo-a0507                    # encode
```

Each step is one Slurm job; wait for one to finish before the next, or chain with `MD_SBATCH_OPTS=--dependency=afterok:<id>`.
`fly` runs on the batch partition with the measured plan `../damage_revisit/plans/fly-camera.json`: the scheduler refuses a
plan older than 12 h, so measure a mission and rewrite it first (`../damage_revisit/README.md`, `DMG_PLAN` overrides the
path). `demo.sh smoke` checks the flight wrapper in about half an hour: revisits from 200 s, a 30 s hover, stop at 900 s.

The replay speeds are options of `compose.py` (`--speed-coverage`, `--speed-revisit`, `--speed-capture`, `--speed-hover`,
`--speed-home`). The clock never jumps; only the speed changes, and it is always on screen.
