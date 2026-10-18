# Native63 replay presentation source

This CPU compositor consumes an existing qualified63-capture simulator packet. It does not run a simulator, train or infer a model, score predictions, access a browser, contact the network, or alter source data. Preserve the earlier63/57 deliveries.

The recorded trajectory, timeline, actual camera images, flown model predictions, display metrics and scope labels retain the prior presentation. The background is solid black, optionally with a subdued existing real astronomical photograph behind the left schematic only. No stars are drawn. A photograph is illustrative, not calibrated simulated sky. The supplied ESO/S. Brunier image requires visible credit andCC BY4.0 attribution; this compositor displays both and records its crop/resize/brightness transform.

Small yellow capture dots bind to exact physical craft positions at the63 capture times. `CAPTURE-MARKERS.json` records each exact trace index/time/body position, the equal retained `POSES.body_state`, the unused offset camera optical center, source hashes, projected pixel center and first visible video frame. A marker first appears when video mission time is at or after capture time, then persists. The RGB/mask display still changes only at actual capture times.

## CLI

Supply existing local packet, canonical CAD triangle/metadata files, and base-color texture directory. Pass a fresh explicit output folder anywhere you own; the only supported reuse is this compositor's preview folder before its first encode. Existing movies are preserved.

```text
python compose.py --packet /path/to/qualified-packet --geometry /path/to/geometry.npz --geometry-metadata /path/to/geometry.json --material-assets /path/to/material-assets --output-dir outputs --backdrop /path/to/credited-photo.jpg
```

The default makes one midpoint preview and marker/source receipts. Review it before running the same command with `--encode --ffmpeg /path/to/ffmpeg`. Encoding is fixed at90seconds/24fps with a4second final hold and one continuous recorded timeline. It refuses to overwrite a movie. `--font` and `--bold-font` accept TrueType fonts; defaults preserve the established Arial presentation on Windows.

After encoding, `qa.py` checks full decoding, all2160 timeline/capture/marker entries, exact63 body bindings, marker onset/persistence and unchanged camera preview hashes. It retains explicit browser-playback-pending status.

```text
python qa.py --packet /path/to/qualified-packet --output-dir outputs --ffmpeg /path/to/ffmpeg --previous-edit /path/to/prior-final-movie-edit.json
```

The optional prior edit receipt adds a frame-for-frame comparison of recorded trace index, capture index and simulated timeline. The supplied backdrop option is intended for the specifically credited ESO/S. Brunier panorama; omit it for solid black. The output edit receipt records the exact photograph hash and attribution.

## Source-only publication

Publish only `compose.py`, `qa.py`, `README.md`, `requirements.txt` and `.gitignore` (plus a reviewed source license if the project owner supplies one). Do not publish packet/raw evidence, weights, binary assets, generated movies/previews, local receipts, credentials or account metadata. Input paths are CLI arguments rather than machine-specific repository paths. The source-only tool does not ship the photo, geometry, fonts or FFmpeg. Keep their relevant provenance and licenses with any separately distributed presentation assets.
