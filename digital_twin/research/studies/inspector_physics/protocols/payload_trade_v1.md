# Payload Trade V1

## Contents

- [1. Question](#1-question)
- [2. Inputs](#2-inputs)
- [3. Method](#3-method)
- [4. Selection Rules](#4-selection-rules)
- [5. Acceptance](#5-acceptance)
- [6. Limits](#6-limits)

## 1. Question

Which flight-plausible payload lets the inspector resolve the damage the anomaly scenes author and image shadowed surfaces at an inspection standoff, and what it costs in mass, power, data and heat (inspector v3 plan, Phase 1; task cards G1-23 and G1-27).

## 2. Inputs

- **Datasheets:** the thirteen documents listed in `config/observatory/inspector_refs_v3.csv`, staged with their digests by `tools/observatory/fetch_inspector_refs.py`.
- **Pinned values:** `config/observatory/inspector_payload_candidates_v3.yaml`, one phrase per value that the extracted document must contain, or a plot page and reading.
- **Baseline:** the published v2 inspector package (camera record, dry mass, floodlight power and photometry, sensor housing geometry) and the RTX spot calibration from lamp_photometry_v1.
- **Damage:** the characteristic sizes in the published anomaly scenes release.

## 3. Method

- **Optics:** instantaneous field of view, field of view and diffraction for every camera option; the pixels across every authored anomaly at every standoff, computed on the device.
- **Shadow requirement:** the scene illuminance a Lambert surface needs to reach the declared SNR in one blur-limited exposure at the option's widest aperture, from the sensor's quantum efficiency, read noise and full well.
- **Spot heads:** etendue-limited on-axis intensity of one overdriven emitter at a reflector focus, beam half-angle sized to the telephoto frame, strobe duty from the exposure and frame rate, radiating area against the v2 head.
- **Budgets:** mass with margin, power, data rate and thermal of every selected item.

## 4. Selection Rules

- **Telephoto:** the visible option in the telescope housing that resolves the most authored anomalies at the inspection standoff, ties broken by mass.
- **LWIR:** the longest lens whose diameter fits the multispectral housings.
- **Lidar:** kept only within the declared share of the v2 dry mass.
- **Spots:** kept when they reach the telephoto shadow requirement at the inspection standoff.

## 5. Acceptance

- **TR-01:** every value verified against its staged datasheet, every document matching its manifest.
- **TR-02:** the selected telephoto resolves more authored anomalies than the v2 camera at the inspection standoff.
- **TR-03:** the strobed spots reach the telephoto requirement at the inspection standoff.
- **TR-04:** every selected item carries a mass, power and data entry.

## 6. Limits

- Photopic single-wavelength photon budget; no lens MTF, stray light or sensor non-uniformity.
- Spot head mass is an assumed budget; LWIR video bit depth is not pinned, so its data rate is left out.
- Power closure over time is Phase 3's question, not this trade's.
