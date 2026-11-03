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
|-- group2/                             # selected options only; A by default
|   |-- optionA/
|   |   |-- auto_capture/<scripted-flight-id>/
|   |   |-- manual_capture/<scripted-flight-id>/
|   |   `-- u2_handoff/{scripted,bc}/<run-id>/  # when enabled; separate from image retention
|   `-- optionB/
|       |-- auto_capture/<scripted-flight-id>/
|       `-- manual_capture/<scripted-flight-id>/
|-- gpu/profiles/                        # reusable resource measurements
|-- test/<UTC time>_qualify_<head>_<id>/ # qualification sessions: reports/, runs/ (runs/smoke-capture/ for the capture smoke, runs/smoke-perception-gate/ and runs/smoke-perception-gate-ungated/ for the gate smoke and its twin), dataset/ (an export run), logs/, tmp/ (older trees: qualify/<head>_<time>/)
`-- service/api/                         # API state and logs
```

Choose A, B or both before starting through the shared `capture.option=optionA|optionB|both` setting
or CLI `--group2-option A|B|both`. Automatic and manual captures follow the same choice. A saves
`frames.csv` and camera `labels.csv`; B saves `pairs.csv` and same-frame GT for JWST/Solar. With both,
one capture supplies both directories. Enabled U2 requires A or both. Manual photo folders use
`step_<step>_<capture-id>/` and contain RT/PT PNGs plus `metadata.json`; B adds four GT files. Automatic
archives use `episode_<identity>/step_<step>/` and `frame.json`. New option roots do not create the wide
legacy `flight_data.csv`; old date-named manual photos and CSV archives remain readable.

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

Each flight's numerical bundle contains telemetry, episode summaries, a manifest and one three-part gate.
Accepted regional tasks also retain `inspection_tasks.json`. Enabling regional inspection or optional
region history records supported geometry in `surface_samples.json` and `surface_samples.npz`.
The telemetry has eight cumulative component fields and an independent fresh-visit field; disabled
observers leave their fields empty. Pure Total without region history does not load regional geometry.
Optional propulsion and
Solar dynamics ledgers remain separate files. CLI and Dashboard list the actual available downloads.
The qualification tool's optional team publication still uses its explicit shared destination; changing
the personal default root does not migrate older results or publish ordinary flight outputs.
