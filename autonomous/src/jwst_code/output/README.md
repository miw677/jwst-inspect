# Generated output

New runs are grouped by run ID:

```text
<output-root>/<run-id>/
|-- logs/                    # worker logs when supplied by the launcher
|-- metrics/                 # telemetry, summaries, gate, manifest and status
`-- group2_capture/
    `-- episode_<key>/
        |-- episode.json
        |-- flight_data.csv
        `-- step_<number>/
            |-- rgb_rt.png
            |-- rgb_pt.png
            `-- frame.json
```

On a workstation the output root is configured in writable scratch/seat storage;
it need not be this source-tree directory. Image retention keeps its existing
per-cadence/per-member scope. Numeric records are not evicted with images.

Downloaded workstation runs keep this same structure. A sampled download can contain all
numerical records and frame metadata but only selected RT/PT images. Its
`logs/download_manifest.json` identifies the included files, source paths and SHA-256 hashes.
Original metadata retains the workstation paths as provenance; absent sample images are not
new capture failures. Generated results are not committed to Git.
