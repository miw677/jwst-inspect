# Publication and retained evidence

The completed PPO/U-Net source and corrected R2P study are consolidated on:

- Project: `gitlab.com/nvidia-harvard/jwst_inspect-autonomous`
- Branch: `ccoffrant/ppo-unet-source-wrapup-20261018`
- Earlier combined scientific source: `7f3a2efe43fc408c7e437b9342466ed418a5617f`
- Current entry point: [first-iteration handoff](README.md)

The 20 October wrap-up adds the final report, recorded mission video, portable
report inputs and a CPU report builder. Small presentation binaries use the
repository's existing Git LFS rules. Scientific source files retain their
original bytes and identities; documentation distinguishes the corrected
raster/PT result from the earlier comparison between two path tracers.

All project changes are under `autonomous/`. No default-branch push, force push,
main merge, shared runtime change or baseline change is included.

The root agent guide identifies `gitlab.com/gwen-sarapata/jwst_inspect-autonomous`
as Group 3's repository of record. This publication continues the already-used
sponsor-side branch. It does not claim an update or merge in the team repository.

## What is stored where

| Material | Location |
|---|---|
| PPO/native-controller source, U-Net/rendering/training source, independent audits and report tools | This Git branch |
| Final report, recorded mission video and presentation inputs | `first-iteration/`, binary assets in Git LFS |
| Selected models, all training checkpoints, raw renders and complete audit evidence | Retained external packages identified in `first-iteration/ARTIFACTS.json` and the scientific source manifests |
| Local duplicate cleanup plan, deletion receipts and recovery map | Planning's `final-wrapup-20261020/` workspace folder |

Source publication is not a backup of all raw experiment data. Local cleanup
removes only verified duplicate or archive-backed intermediates, and retains
recovery records. Unique scientific evidence, canonical archives and trained
models remain protected.

Verification covers source identities, focused CPU checks, documentation links,
portable report reproduction and media identities. It does not repeat training
or the simulator qualification campaign. The proposed image-controlled flight
is future work.
