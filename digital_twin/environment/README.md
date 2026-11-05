# Environment

Pinned Python and package identities of the `jwst-dt` environment the M2 chain and its replay ran under. Container images are pinned in the project environment file.

- **`observatory-kit-runtime.requirements.lock`:** the packages Kit's CPython 3.12 lacks (rasterio, spiceypy, tqdm and their pure helpers), installed into an attempt's `runtime_deps` by `python -m observatory.data prepare runtime_deps --attempt <root>` as wheels without console scripts; Kit supplies attrs, certifi, click, numpy and pyparsing.
