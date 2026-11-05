# Factory Raster Triplet Draft

The opt-in Factory boundary supports one held native capture state: RT, PT and Raster finish before the owner verifies the freeze and advances the scene. Raster uses Group 1's published nvdiffrast arm and isolated preview-material preparation. Ordinary captures remain unchanged while Raster is disabled.

## Capture Lifecycle

`renderer.raster.enabled` defaults to false. When enabled, `capture_mode` defaults to `held`; `packet_root` is an absolute persistent run directory. `ReplicatorManager.begin_frozen_raster` must run after camera synchronization, with physics paused and guides hidden. The caller owns that native freeze.

1. Begin the packet using the actual camera, USD time, run/episode/seed/step identity and native owner state. The packet saves the composed native scene, bakes time samples for the Raster extractor and prepares an isolated `materialModel=preview` snapshot with normal connections retained. It preserves camera roll, optics, clipping, units and resolution. The camera's vertical aperture must equal its horizontal aperture times height over width, within `FACTORY_RASTER_ASPECT_TOLERANCE_PX` rows (default 0.5): the published arm takes its vertical focal length from the vertical aperture, so any other value scales the Raster frame vertically against RT/PT, and the packet is refused.
2. Capture RT and PT through the same native sensor product.
3. Call `packet.request_held_render` with the retained RT/PT files. A scheduled worker calls `render_packet(..., in_freeze=True)` on that candidate. The native owner waits without advancing simulation, camera or body state. The worker result is provisional, not a passed freeze.
4. After Raster finishes, call `packet.finish` while the same freeze remains held. It checks native owner state and the authored USD state. Held mode refuses to finish without its bound Raster result.
5. After the native guard passes, `packet.seal` binds all image hashes and emits `triplet_complete.json`. The marker verifies that Raster completed before the final owner-state check. A missing marker is an incomplete held triplet.

The comparison excludes five explicit RenderProduct controls that implement the RT/PT switch. It normalizes signed zero in numeric transform vectors; it does not ignore a changed translation, rotation, camera, material or light. Full native snapshots are retained separately. Do not rebind the sensor viewport while waiting for Raster: renderer bookkeeping can change independently of physical state.

`capture_mode=deferred` explicitly permits the earlier snapshot workflow: finish/seal the RT/PT capture and render the saved snapshot later. That workflow does not demonstrate three renderer completions within one held freeze.

## Lighting and measured cost

Raster is a different lighting model, not a darker exposure of the RTX model. The published arm supports distant lights and omits dome/fill lighting used by RTX. A gain adjustment cannot restore missing illumination or make per-class brightness equivalent. Consumers must choose and record their RGB/display transform and accept these omissions before model use. Appearance remains non-gating.

In the 50-view test, receipt measurements reported a median 32.6 seconds per native triplet, Raster worker intervals of about 4–6 seconds, and held windows of about 19–33 seconds. These are observed timings for this allocation, scene and resolution, not an operational throughput qualification.

The backend already includes its exact label-to-ID table in `raster/capture.json` under `scene.classes`. The Factory result now also copies it into `semantic_classes`. IDs depend on scene traversal; background is 0. They are not Group 3 family IDs. Existing raw reports already retain the table and are unchanged.

## Worker

Run within a scheduled GPU allocation using the pinned published Raster environment:

```bash
PYTHONPATH=benchmark/src/generation python -m factory.frozen_raster --packet "$PACKET" --arm "$RASTER_ARM_VERSION" --python "$RASTER_PYTHON" --in-freeze
```

The worker checks publication/program pins, request/input/RTX hashes, identities, resolution and all five required buffers. It preserves raw linear HDR, depth, normals, instance IDs and backend-local semantic IDs. Required buffer failures and state/camera mismatches remain functional errors.

Raster appearance is non-gating. Declared lighting and shading approximations remain warnings. CLI-selected authored lighting is retained; unsupported backend controls are identified rather than silently represented as supported. Raster display PNGs are viewing aids, not calibrated model inputs. No brightness, visual-similarity or image-quality acceptance threshold is applied.

## Native Test

`benchmark/tests/launch_factory_triplets.py --held --raster-python "$RASTER_PYTHON"` accepts `--host-python` (default: the launcher’s own interpreter, requiring dtlib, USD, NumPy and Pillow) and requires an absolute executable path to the consumer’s Raster Python environment and runs one persistent native Factory viewport owner and a scheduled host Raster worker. The owner waits for Raster before finishing each capture state. `run_factory_triplets.py` records native RT/PT completion times and actual rendered camera matrices. `inspect_factory_triplets.py` validates image/buffer files, the timing order and the final held marker. `check_triplet_alignment.py --packets <packets> --rtx <rtx> --out <json>` checks pair matching inside a GPU allocation: the share of lit RT and PT pixels that fall on Raster geometry, beside the same share for the Raster geometry shifted sideways and stretched vertically, controls the check must score lower.

All 50 held-freeze triplets passed structural, camera, hash and timing validation at 2464x2056 with PT 128 spp. The three-view pilot completed in Slurm job 23555; the remaining 47 completed in job 23562. This is the same selected 50-view inventory, not a new trajectory. Earlier deferred-snapshot jobs do not count as held-freeze proof. Pair matching was checked on the three representative views of the review bundle (review job 24992): 98.9 to 99.6 percent of lit RT and PT pixels fall on Raster geometry within two pixels, against 95.1 to 98.5 percent with the geometry shifted 25 pixels and 82.7 to 98.0 percent with it stretched vertically; every control scores below its aligned frame. The other 47 views were not checked, because their raw Raster buffers remain in the working run.

Team-readable working review bundle: `/data/groups/benchmark/runs/factory-held-triplets-50-review-mu9cg5ez/`. Open `previews/triplets.png` for three selected views or `frames.csv` for all 50 image triplets. The bundle includes all 150 image PNGs, native receipts, final owner markers, validation, logs, source manifest and three complete representative raw packets. Other full raw arrays remain in the original working run. `PROVENANCE_MAPPING.json` maps preserved historical identifiers to byte-identical shared copies. Effective `jwst` read/traverse ACLs were verified across the bundle; it is working review evidence, not a sealed delivery record.

## Integration Scope

This is a native authored-state capture test. It does not establish active PhysX/Fabric export correctness, GT correspondence, calibrated perception preprocessing or operational throughput. Those qualifications remain explicit false flags in the packet contract. Appearance differences do not block the functional test.

Group 3 uses a reviewed, hash-pinned runtime copy. Consumer adoption requires the native freeze hooks, scheduled worker lifecycle, runtime-loader/module hashes, storage retention and failure propagation. Canonical Factory changes do not silently update that copy. All three renderer completions must precede release of the consumer's native freeze; do not substitute the deferred test for that requirement.

## Review status

Request 226 was reviewed by the administrator. Review added the camera aspect guard and the pair-matching check; the CPU contract tests in `benchmark/tests/test_frozen_raster.py` cover the guard (19 tests, run with the host USD environment using `python -m pytest benchmark/tests/test_frozen_raster.py`). Historical draft decisions describe the initial development stage.
