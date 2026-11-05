# G2-24 Raster Visual Review

Open the [executed notebook](notebooks/g2_24_raster_review/g2_24_raster_review.ipynb), [HTML gallery](notebooks/g2_24_raster_review/g2_24_raster_review.html), or [printable gallery](notebooks/g2_24_raster_review/g2_24_raster_review.pdf). The embedded figures open without archive extraction or a live kernel. HTML and PDF hide code for review; the executed notebook retains all source cells and outputs.

The gallery selects camera-diverse corresponding frames by seeded farthest-point selection over unit viewing direction plus min-max camera range. It is a deliberately varied development sample, not a random quality survey or an evaluation split. Preserve the original train/validation/test partitions and do not tune a model on these examples without accounting for their split membership.

Each figure shows gain-one clipped sRGB Raster, a shared logarithmic HDR preview, and the unchanged RealTimePathTracing and PathTracing PNGs. The logarithmic display is `sRGB(clamp(log1p(rgb) / log1p(white), 0, 1))`, where one common white point is the maximum per-view foreground percentile over the selected sample. It reveals HDR detail without per-image normalization; it does not establish photometric equivalence or approved inference preprocessing. Raw buffers remain unchanged. The JSON display contract and figure sidecars retain the settings, hashes and clipping fractions.

The nvdiffrast lane uses PreviewSurface direct lighting and shadow maps, without bounce light or scene reflections. Its published lane identifier remains `nvdiffrast_preview_normals`; this does not mean its HdrColor buffer is a normal visualization. The source renderer and the existing RT/PT display pipeline differ. Missing secondary illumination and brightness/material differences require downstream interpretation rather than automatic rejection of this partial generation handoff.

## Reproduce

Author changes in the [percent-format source](../notebooks/g2_24_raster_review.py), then run `jwst-nb check` and `jwst-nb build`. The [runner](../notebooks/run_g2_24_raster_review.py) executes the built notebook, refuses overwrite of the executed notebook, checks embedded figure count, exports HTML and standard nbconvert WebPDF, and hashes the proof set.

The recorded run reuses installed Python environments: `jwst-dt` supplies notebook, plotting and NumPy dependencies, and `R24_TORCH_SITE` points at installed `jwst-rl` site-packages for CUDA PyTorch. Exact library pins are in [requirements](../notebooks/g2_24_raster_review.requirements.txt); install them into a personal environment when recreating the stack, never modify the shared environments. A standalone personal environment containing all pinned libraries can set `R24_TORCH_SITE` to its own site-packages. The project `jwst-nb` and `jwst-gpu-budget` helpers, zstd/tar and the installed Playwright Chromium are also required.

From a personal topic checkout, allocate a fresh shared attempt directory, set the following variables, and execute inside a Slurm interactive shard allocation:

```bash
export R24_ATTEMPT=$(mktemp -d /data/groups/benchmark/runs/raster-visual-review-XXXXXXXX)
chmod g+rwx "$R24_ATTEMPT"
export R24_OUT=$R24_ATTEMPT/gallery
export MPLBACKEND=Agg
export PLAYWRIGHT_BROWSERS_PATH=/data/shared/env/playwright-browsers
jwst-nb check benchmark/notebooks/g2_24_raster_review.py
jwst-nb build benchmark/notebooks/g2_24_raster_review.py
srun -p interactive --gres=shard:1 --cpus-per-task=2 --mem=8G \
  /data/shared/env/miniforge3/envs/jwst-dt/bin/python \
  benchmark/notebooks/run_g2_24_raster_review.py
```

The notebook resolves shared Raster and RTX paths through `R24_DATA` and `R24_RTX`. It verifies the replay-plan hash, every referenced camera-chunk hash, unique frame identities, selected buffer shape/dtype/finiteness, selected camera positions/targets and reference dimensions. It records selected buffer and RTX file hashes. It does not revalidate all five buffers for every frame, independently verify all archive SHA256 values, or certify the complete camera intrinsics/extrinsics contract.

- **Selection:** `RUN_MODE=full` by default, `R24_COUNT=12` (`2` in test mode), `R24_SEED=50`.
- **I/O:** `R24_IO_WORKERS=2` independent archive-member reads; no rendering, inference or training. Archive decompression and PNG decode are host preparation; camera selection and HDR per-pixel transforms use CUDA. No throughput optimization claim is made.
- **Display:** `R24_DISPLAY_PERCENTILE=99.5`, optional `R24_DISPLAY_GAIN` overrides the inverse shared white point, `R24_DPI=110`.
- **Telemetry:** `R24_TELEMETRY_SECONDS=2`; process RAM is separate from host CPU/I/O and allocated GPU activity, which can include co-tenants.
- **Restart:** reuse the source inputs, choose a fresh attempt root, and rerun. Existing candidate files and successful proof snapshots are never overwritten.

## Evidence & Review Boundary

The [proof manifest](notebooks/g2_24_raster_review/delivery_manifest.json) binds the scheduler job, source scripts, executed notebook and exports by SHA256 and byte count. The same manifest bundles the selection rule, source identities, display contract, compute telemetry and a sidecar record for every figure. The recorded scheduler accounting is retained beside the proof set.

This notebook does not close full semantic alignment, dataset quality acceptance, renderer certification, inference preprocessing, model evaluation, flight-based Option B work or G2-24. The reference RT content-floor failures remain as documented in the [original report](g2_24_raster_10k_evidence.md). Review dark views and renderer appearance differences as findings; do not silently discard them or convert this selected gallery into a dataset-wide pass claim.
