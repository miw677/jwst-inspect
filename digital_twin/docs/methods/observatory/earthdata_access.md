# Earthdata Access

We use separate inputs for water-leaving colour and wind-driven surface reflection under G1-04 and G1-27. NASA's [MODIS reflectance definition](https://modis.gsfc.nasa.gov/data/dataprod/Rrs.php) explicitly removes sun glint and whitecaps from remote-sensing reflectance. Downloading that product alone does not validate the ocean's specular reflection.

## Contents

- [Account & Authorization](#account--authorization)
- [Products](#products)
- [Workstation Credentials](#workstation-credentials)
- [Verification & Integration](#verification--integration)
- [Source Acquisition](#source-acquisition)
- [Wind Preparation](#wind-preparation)

## Account & Authorization

1. Create or sign in to a personal [NASA Earthdata Login account](https://urs.earthdata.nasa.gov/). Complete the account's email verification.
2. Open each product below and start a download through its official provider. Sign in when redirected to Earthdata Login and authorize the provider application requested by that download.
3. If command-line access reports an authorization failure, use **Applications → Authorized Apps → Approve More Applications** in Earthdata Login. Find the OB.DAAC or GES DISC application identified by the corresponding download page. Follow NASA's [application authorization instructions](https://urs.earthdata.nasa.gov/documentation/for_users/how_to_preauth_app); do not authorize unrelated applications.

The browser login and local command-line credentials are separate. Browser access alone does not configure the workstation downloader.

## Products

- **Ocean colour:** [Aqua MODIS Level-3 Global Mapped Remote-Sensing Reflectance](https://search.earthdata.nasa.gov/search/granules?p=C3380709369-OB_CLOUD), short name `MODISA_L3m_RRS`, version `2022.0`. Select global monthly mapped NetCDF data at native product spacing, retaining the spectral Rrs fields and available quality metadata. Use the published monthly product at `4km` for comparison with our retained OC-CCI reference composite. Browse images, land-surface reflectance and sea-surface temperature are different products. The collection also offers other aggregation intervals and grids; record the selected granule identity explicitly.
- **Surface wind:** [MERRA-2 single-level diagnostics](https://search.earthdata.nasa.gov/search/granules?p=C1276812863-GES_DISC), short name `M2T1NXSLV`, version `5.12.4`. Retain hourly `U10M` and `V10M`, their coordinates, units and time bounds at the original grid spacing. NASA's [MERRA-2 access reference](https://gmao.gsfc.nasa.gov/gmao-products/merra-2/wmo-data-access_merra-2/) identifies these as the eastward and northward wind components at ten metres. This is assimilated reanalysis; converting its wind into a wave-slope distribution and reflection model requires separate implementation and validation.

Select the required observation dates without relabeling a monthly composite as conditions on a particular simulated day. Keep original datasets and manifests in the private attempt; retain reference imagery provenance where measured data is missing. The existing public ESA OC-CCI ocean data remains available and does not require this login.

## Workstation Credentials

Run this locally in a workstation terminal. It creates private files without replacing existing entries. Enter credentials in the editor, never in chat, source control or a shell command containing the password.

```bash
umask 077
touch ~/.netrc ~/.urs_cookies
chmod 600 ~/.netrc ~/.urs_cookies
nano ~/.netrc
```

Add the following entry, replacing the placeholders inside the local editor. If the same machine entry already exists, update it rather than adding another. Preserve entries for other services.

```text
machine urs.earthdata.nasa.gov
  login YOUR_EARTHDATA_USERNAME
  password YOUR_EARTHDATA_PASSWORD
```

Save with **Ctrl+O**, **Enter**, then exit with **Ctrl+X**. NASA documents special handling for spaces, backslashes and certain leading password characters in its [cURL and Wget guide](https://urs.earthdata.nasa.gov/documentation/for_users/data_access/curl_and_wget). Follow that guidance if applicable; do not change or disclose a password to diagnose parsing.

## Verification & Integration

After local setup, report only that Earthdata is configured. We can test a provider-selected granule without printing credentials. An authenticated response must be verified as the expected NetCDF data, not an HTML login page. A successful browser download does not prove automated access to both providers.

`tools/verify_earthdata.py --attempt <absolute-attempt> <retained-cmr-granules.json>...` tests password-based and bearer-token access separately against the first unique NetCDF URL in each retained metadata response. The password comes from the private home `.netrc`; the token comes from `.config/earthdata/bearer_token` in that same private home. Both files must be owned by the invoking account and inaccessible to other accounts. No credential belongs in the repository, a shared directory or command-line arguments.

The verifier follows HTTPS redirects explicitly, sends the password only to Earthdata Login, and sends the token only to the original NASA data host or Earthdata Login. Redirected object-storage URLs receive no authorization header. Evidence contains only the original public data URL, metadata hash, status codes, redirect hostnames and the NetCDF/HDF signature result. Temporary signed URLs, cookies and response bodies are excluded. A successful prefix probe establishes access; it does not establish complete acquisition or scientific validity.

GES DISC may return `EULA Acceptance Failure` even when the same credentials already work for ocean data. Open the provider's official resolution link and review the agreement. Accepting that agreement is a separate account action from storing credentials.

Authenticated acquisition must preserve the selected collection and granule metadata, source URL, retrieval time, original bytes, checksum, coverage and quality flags. Do not save signed temporary URLs, cookies, credentials or authorization headers in shared manifests or logs. The wind-dependent reflection implementation and native radiometric validation remain outstanding; account setup does not make that model complete.

## Source Acquisition

`tools/fetch_nasa_ocean.py --attempt <absolute-attempt> <retained-cmr-granules.json>...` downloads every unique NetCDF URL in the supplied CMR responses. It preserves duplicate catalog identifiers as aliases to the same source URL and rejects conflicting collection or temporal identities. Complete files retain hashes and metadata; interrupted files resume only when the server honors the saved ETag and byte range. Run this CPU and I/O phase in the CPU partition with one task. No Isaac process or GPU allocation is required.

The source audit decodes packed values explicitly, distinguishes fill values from out-of-range retrievals, retains negative retrievals, and records all numeric variables without overwriting the original files. Latitude, longitude and decoded time coordinates remain attached to the provider's units. `OBS_NASA_AUDIT_BLOCK_ROWS` bounds temporary memory while preserving every sample. No missing measurement is filled or fabricated.

`tools/validate_nasa_ocean.py --attempt <absolute-attempt> <selection-manifest.json>` independently compares those explicit packed-value calculations with the NetCDF library's decoding, verifies all file and audit hashes, checks coordinate regularity, and rejects gaps or duplicate wind timestamps. `config/observatory/nasa_ocean_sources.json` records the verified provider contracts. `OBS_NASA_COORDINATE_ERROR_ULPS`, `OBS_NASA_DECODE_ABS_TOL`, `OBS_NASA_DECODE_REL_TOL` and `OBS_NASA_WIND_CADENCE_S` expose numerical checks without editing code. The pinned `netCDF4` reader and its dependencies are recorded in the validation environment files.

For reproducible shell execution, supply `--ntasks=1` explicitly to `srun` as well as the configured CPUs and memory. Distinguish a complete reference month's hourly reanalysis from a wave forecast or observations at the current simulation date. A monthly ocean filename does not replace the exact observation interval in the file attributes. The wind-dependent ocean material still needs physical model selection and native radiometric validation before these sources can change the rendered scene.

`tools/validate_earthdata_resume.py --attempt <absolute-attempt> <retained-source.json>` checks actual provider byte-range recovery against a previously verified complete source, followed by unchanged cache reuse. It retains a real source prefix in its own validation directory; `OBS_EARTHDATA_RESUME_TEST_BYTES` controls that prefix. It does not interrupt or modify the original source.

## Wind Preparation

Run `tools/prepare_ocean_wind.py --attempt <absolute-attempt> --validation <passed-nasa-source-result.json>` in one CPU task. The input must be an unchanged successful source-validation result. Checkpoints retain every original float32 component at every grid cell and hourly time center, including unavailable values. Source hashes, units, observation times and grid conventions travel with the prepared blocks.

NASA's integer time coordinates carry generic floating-point range attributes that exceed their storage type. The coordinate reader checks those bounds in double precision, explicitly rejects missing or invalid coordinates, and then applies the recorded scale and offset. This avoids overflowing a range attribute during automatic integer masking; it does not change the source or ignore its validity bounds.

`observatory.ocean_wind.OceanWind` loads a bounded cache of prepared blocks. Its `sample(utc, longitude_deg, latitude_deg)` method accepts an explicit UTC epoch and coordinates, returning wind components, speed, validity and provenance. Spatial interpolation rotates the source tangent-plane vectors into Earth-fixed coordinates before interpolation and projects into the destination tangent plane. Time interpolation uses the adjacent hourly centers. Unsupported dates fail clearly; the service does not cycle a reference month into another year. Wind is not a wave spectrum, and no rendering roughness is inferred by this service.

Run `tools/validate_ocean_wind.py --attempt <absolute-attempt>` to compare prepared values with all original source values, check coordinate and time interpolation against an independent regular-grid implementation, and inspect the retained summary plot. The plot includes land and is explicitly labeled as an all-grid-cell wind diagnostic, not an ocean-only climatology. Original resolution remains in the prepared blocks; plot display dimensions do not alter scientific inputs.

The tuning knobs are `OBS_OCEAN_WIND_CACHE_FILES`, `OBS_OCEAN_WIND_GRID_TOL_DEG`, `OBS_OCEAN_WIND_TEST_POINTS`, `OBS_OCEAN_WIND_TEST_ABS_TOL`, `OBS_OCEAN_WIND_FIGURE_WIDTH`, `OBS_OCEAN_WIND_FIGURE_HEIGHT` `OBS_OCEAN_WIND_FIGURE_DPI`, `OBS_OCEAN_WIND_FIGURE_MIN_TICKS` and `OBS_OCEAN_WIND_FIGURE_MAX_TICKS`. Their inline defaults are recorded in the implementation. Changing source selection or decoding creates a new preparation identity rather than overwriting earlier evidence.
