# PPO inspection and R2P study — first-iteration handoff

The first iteration combines a completed simulated JWST inspection mission with
a controlled test of how rendering affects component recognition.

- [Read the final four-page report](first-iteration/JWST-inspection-and-image-guided-flight.pdf).
- [Watch the recorded simulated mission](first-iteration/JWST-inspection-63-captures.mp4).
- [Rebuild the report or verify the delivery](first-iteration/README.md).

The report is the final editorial revision requested on 20 October 2026.
Earlier PDFs and experiment descriptions are historical. The numerical results,
source images and recorded mission have not changed during presentation cleanup.

## Results at a glance

The PPO mission collected 63 images at 63 capture positions, travelled 548.5 m,
and returned within 0.09 m of its start with zero recorded contacts. PPO chose
inspection views and capture/return actions; a separate motion controller
executed the movement.

The recognition study used two matched training runs per rendering domain,
equal training budgets, and 20 held-out views per domain:

| Training images | Test on rasterization | Test on path tracing |
|---|---:|---:|
| Rasterization | 31.52% | 16.47% |
| Path tracing | 22.90% | 33.19% |

Scores are mean core IoU: overlap for the mirror, sunshield and spacecraft bus,
averaged across two runs. Path-tracing training improved the mean path-traced
test score by 16.72 percentage points. Bus and small-component recognition remain
weak, and results vary by component and run. This is a controlled synthetic
comparison with shared material/lighting approximations.

## Pipeline and source map

| Stage | What it does | Code and instructions |
|---|---|---|
| PPO training | Collects decisions and performs policy updates using the retained task and image-feedback inputs | [Training source](../../src/ppo_unet_campaign/ppo/training), [PPO guide](../../src/ppo_unet_campaign/ppo/README.md) |
| Simulated flight | Runs the frozen policy, physical motion controller and capture interface | [Native runtime capsule](../../src/ppo_unet_campaign/ppo/native/capsule) |
| Paired rendering | Produces rasterized and path-traced images at matching camera views | [Corrected perception source](../../src/ppo_unet_campaign/perception/methodology_correction), [runtime and data guide](methodology_correction.md) |
| U-Net training and scoring | Trains matched models, selects on development views, scores all held-out views | [Frozen protocols and implementations](../../src/ppo_unet_campaign/perception/methodology_correction) |
| Independent checks | Checks camera/geometry/semantic alignment, training records and saved prediction counts | [Audit sources](../../src/ppo_unet_campaign/ppo/methodology_correction), [reproduction guide](ppo_methodology_correction014/REPRODUCTION-014.md) |
| Decision replay | Feeds paired recognition histories into the same actor at recorded physical states | [Replay and enrichment sources](../../src/ppo_unet_campaign/ppo/methodology_correction) |
| Presentation | Builds the briefing and movie from retained outputs | [Presentation tools](../../src/ppo_unet_campaign/ppo/presentation) |

The four corrected recognition models were evaluated on paired captures from the
recorded route. With the model and physical states fixed, changing raster/PT input
changed 18, 27, 9 and 30 of 127 proposed actions for seed 50 raster/PT and seed 51
raster/PT respectively. These are replay proposals, not newly flown trajectories.
The original flight's earlier 0/127 action-change comparison is a separate test.

## Where to start as a developer

1. Run the CPU source checks in the [package README](../../src/ppo_unet_campaign/README.md).
2. Rebuild the report using the bundled inputs. This needs no model or simulator.
3. For inference, obtain the frozen model supplement and follow the tested
   Python 3.11 / PyTorch runtime in the [corrected-study guide](methodology_correction.md).
4. For a new experiment, use the archived configuration as a specification,
   with fresh outputs and a new evaluation protocol. Historical cloud launchers
   contain expired leases and must not be restarted unchanged.

Training inputs, full checkpoints and raw experiment outputs are external
research artifacts. [Artifact locations and identities](first-iteration/ARTIFACTS.json)
distinguish these from the small public delivery committed through Git LFS.
The full retained evidence also includes failed attempts and negative results.

## Next iteration

The proposed priority is image-controlled flight, following Option A in the
Group 2/3 comparison: image-derived pose or keypoints, state estimation, PPO
decisions and physical motion control in a closed loop. U-Net continues to
identify components. Matched flights should measure pose error, route length,
coverage, safety and return success across raster/PT camera inputs.

## Publication scope

This branch is in the sponsor-side `nvidia-harvard/jwst_inspect-autonomous` project.
It has not been merged into `main` or the Group 3 repository of record.
The source is organized as a research package; it does not change the shared
dashboard/runtime or its qualification baseline. See [publication notes](publication.md).

## Historical experiment storage

The local working project has been reduced by archiving historical bulk data. See the [storage and recovery guide](storage/README.md) for retained working files, archive locations and the exact recovery catalog. The scientific results and published report/video are unchanged.
