# Generated output

This is the default result directory for local Windows runs. Dashboard and CLI on the workstation
share `/data/scratch/<user>/jwst_output/`; workstation results are not downloaded here automatically.
`--output` or `JWST_OUTPUT_ROOT` selects another root. See [How to use](../HOW_TO_USE.md) for commands
and complete output details.

```text
<output-root>/
|-- scripted/
|   |-- {dashboard,cli}/{headless,webrtc}/<flight-id>/metrics/
|   `-- validation/<run-id>/              # independent metric checks and plots
|-- bc/
|   |-- learning/<task-id>/               # optimize, collect, train, optional dagger, validate
|   |-- model/<model-id>/                 # reusable model bundles and validation status
|   `-- flights/{dashboard,cli}/{headless,webrtc}/<flight-id>/metrics/
|-- ppo/
|   |-- training/<run-id>/
|   |-- recovery_tests/<run-id>/
|   `-- flights/{dashboard,cli}/{headless,webrtc}/<flight-id>/metrics/
|-- group2/
|   |-- auto_capture/<scripted-flight-id>/
|   |-- manual_capture/<scripted-flight-id>/
|   `-- u2_handoff/{scripted,bc}/<run-id>/  # delivery records, separate from image retention
|-- gpu/profiles/                        # reusable resource measurements
`-- service/api/                         # API state and logs
```

Use each task's reported `directory` and `metrics/manifest.json` to locate its actual files.
Managed worker logs are at the task root as `worker.log`; preparation records use the task's `gpu/` folder.
Existing result directories, including older `jwst_dashboard/`, `cli/` and capture layouts, remain
readable in place. New runs do not rename or migrate them; failed or stopped runs retain their saved records.

Automatic image retention counts episodes across runs in the selected output root, separately for
each capture cadence. Only the oldest automatic image episodes for that cadence are removed when its
limit is exceeded. Numerical records, manual photos and U2 delivery records are not removed by image rotation.
Current managed image capture is Scripted-only; existing BC image archives remain readable.

Downloaded samples may contain only selected images. Their download manifests and original metadata
describe what was copied and retain workstation paths as provenance. Missing sampled images are not
new capture failures. Generated results are excluded from Git; this README is the tracked exception.
