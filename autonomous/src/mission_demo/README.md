# Mission Demo Video

One video of one continuous simulated mission of the JWST inspector: an Option A coverage flight on camera-only
navigation, damage detection with targeted revisits, a two-minute hover at a confirmed damage site, and the return
HOME. The look follows the earlier 63-capture mission video; the additions are a path-traced third-person view, the
navigation camera with its landmarks, telephoto and thermal frames of the damage, the detector's scores, hover plots
and a phase timeline.

## Start Here

- **Watch it:** `/data/groups/autonomous/runs/mission-demo-ccoffrant/out/demo-a0507/jwst_mission_demo_1080p.mp4` (3:15, no
  audio; `_720p.mp4` is next to it). Everyone in the workstation's `jwst` group can read that run folder, and its
  `README.md` lists the data behind the video.
- **Check a number:** `RESULTS.md` next to this file, generated from the run data by `tools/results.py`, with file hashes.
- **Read the code:** `demo/fly.py` and `demo/hover.py` run during the mission. Everything in `tools/` runs outside it.
- **Rebuild it:** "How The Steps Fit" says what each step reads and writes, and "Rebuild" gives the commands.
- **What it needs:** `autonomous/src/damage_revisit` (mission loop, revisit phase, detector data) and
  `autonomous/src/camera_nav` (navigation runtime). Until `damage_revisit` reaches `main`, work from the branch below.

## Where The Code Lives

- **Git Temu:** branch `ccoffrant/mission-demo` on the fork `ccoffrant/jwst_inspect`.
- **Group 3 GitLab:** branch `ccoffrant/mission-demo` on `gwen-sarapata/jwst_inspect-autonomous`. The two repositories have
  separate histories, so the commit hashes differ. This package and `damage_revisit` are the same files on both.
- **Run folder:** `code/` holds a copy of this package and its launcher.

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
- **The frame detector finds the craters, not the perforations.** It scores all five crater sites above its 0.5 alert
  threshold and none of the three perforations, although the flight rule confirms those three. In the A0514 frame its
  highest score is 457 px from the site. Tears do not show in RGB and are judged in the thermal frame. Both results are
  on screen and in `RESULTS.md`.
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

## How The Steps Fit

Paths in the Writes column are under `MD_WORK`, which defaults to `/data/groups/autonomous/runs/mission-demo-$USER`.

| `demo.sh` step | Code | Reads | Writes | Job |
|---|---|---|---|---|
| `setup` | `demo.sh`, `tools/schematic_geometry.py` | `MD_INPUTS` (stage 1 tables, PPO policies, detector data), the camera-navigation kit | `stage1/`, `policies/`, `detector/`, `assets/` | Runs in your shell |
| `fly` | `demo/fly.py`, `demo/hover.py`, `dmg.mission` | Start, candidates, targets, cue table and policy of the chosen start | `missions/<name>/`, `frames/<name>/` | Batch partition, 7 slices, measured plan |
| `smoke` | Same as `fly`, shortened | Same as `fly` | `missions/smoke-<time>/`, `frames/smoke-<time>/` | Interactive, 7 slices |
| `folds` | `tools/detector_folds.py` | `detector/patches.npz` | `detector/folds/` | 3 slices |
| `shots` | `tools/site_frames.py shots` | `missions/<name>/` | `site/<name>/shots.json` | 1 slice |
| `check` | `tools/site_frames.py check` | One of Group 1's poses and its frame | `site-check/` | 6 slices |
| `site` | `tools/site_frames.py render` | `shots.json`, Group 1's stage | `site/<name>/` (HdrColor, damaged and healthy) | 6 slices |
| `score` | `tools/score_frames.py` | `site/<name>/`, `detector/folds/` | `site/<name>/scores.json`, score maps | 3 slices |
| `lwir` | `tools/lwir_frames.py` | `missions/<name>/`, Group 1's LWIR scene | `lwir/<name>/` | 2 slices, Group 1's `jwst-dt` environment |
| `chase`, `chase-all` | `camera_nav/tools/render_video_frames.py` | `missions/<name>/` | `chase/<name>/` | 6 slices |
| `video` | `tools/compose.py` | All of the above, `assets/` | `out/<name>/` (1080p, 720p, `edit.json`) | CPU partition |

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
$DEMO setup                                 # inputs -> MD_WORK; copy eso0932a-milky-way.jpg from the run folder's assets/ to MD_WORK/assets
$DEMO fly demo-a0507 dfin070 53 --hover-key A0507   # the mission, about 25 min on a quiet card, up to about 4 h when shared
$DEMO folds                                 # detector fold models
$DEMO shots demo-a0507
$DEMO site demo-a0507                     # telephoto frames (6 slices)
$DEMO score demo-a0507
$DEMO lwir demo-a0507                     # thermal frames (2 slices)
$DEMO chase-all demo-a0507                # third-person frames, three spans; resumable
$DEMO video demo-a0507 --preview 3000,5900,6400
$DEMO video demo-a0507                    # encode
python3 autonomous/src/mission_demo/tools/results.py "$MD_WORK" demo-a0507 \
  --reference /data/groups/autonomous/runs/damage-revisit-ccoffrant/missions/fc-ppo53-dfin070 > autonomous/src/mission_demo/RESULTS.md
```

A full cut takes about 2.6 GB in `MD_WORK`, most of it telephoto frames. Set `MD_WORK` in your shell for the `results.py`
line. `HdrColor` carries the camera exposure, so `site_frames.py` sets Group 1's (0.001953125 s, responsivity 1); without it
the frames come out about 11 times brighter than theirs.

Each step is one Slurm job; wait for one to finish before the next, or chain with `MD_SBATCH_OPTS=--dependency=afterok:<id>`.
`fly` runs on the batch partition with the measured plan `../damage_revisit/plans/fly-camera.json`: the scheduler refuses a
plan older than 12 h, so measure a mission and rewrite it first (`../damage_revisit/README.md`, `DMG_PLAN` overrides the
path). `demo.sh smoke` checks the flight wrapper in about half an hour: revisits from 200 s, a 30 s hover, stop at 900 s.

The replay speeds are options of `compose.py` (`--speed-coverage`, `--speed-revisit`, `--speed-capture`, `--speed-hover`,
`--speed-home`). The clock never jumps; only the speed changes, and it is always on screen.
