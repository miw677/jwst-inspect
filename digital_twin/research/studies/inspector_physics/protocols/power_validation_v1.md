# Power Validation V1

## Contents

- [1. Question](#1-question)
- [2. Inputs](#2-inputs)
- [3. Method](#3-method)
- [4. Acceptance](#4-acceptance)
- [5. Limits](#5-limits)

## 1. Question

Do the v3 loads close against the inspector's arrays and battery over the recorded JWST and Roman survey passes once the target's own shadow on the arrays is counted, and what do the added parts do to the mass and the bus heat (inspector v3 plan, Phase 3; task cards G1-23 and G1-27)?

## 2. Inputs

- **Traces:** per-second power traces of the sealed JWST encounter and the Roman v3 encounter in the release frame (`tools/observatory/encounter_power_trace.py`): body origin and attitude, Sun direction, recorded solar power (celestial shadow only), loads, lamp load, array cosines and battery.
- **Geometry:** the published v2 solar cell meshes and wing mounts; the JWST v2 and Roman v4 release stages as shadow casters.
- **Loads:** the trade's selection budgets; the published floodlight power.
- **Mass:** the v3 build's engineering record.

## 3. Method

- **Shadow:** `src/programs/array_shadow.py` rasterizes an orthographic depth map of the target along each Sun-direction group with nvdiffrast and reads it at every array sample point of every kept step; wing points turn about their mount by the recorded wing angle.
- **Power:** the recorded solar power is split between wings and rear arrays by area times cosine, and each share scales by its lit fraction.
- **Battery:** time-ordered integration clipped to the pack, started from the recorded state; the recorded pass is reconstructed first from its own terms.
- **Scenarios:** v2 as recorded; the published v2 floods on the shadow-inspection schedule with target shadow; v3 continuous payload with strobes in place of floods; v3 with floods and strobes. The schedule is the recorded lamp schedule where the encounter flew lamps, else the cold-side rule.
- **Heat:** the added continuous load against the bus radiator plates' rejection at the declared temperature.

## 4. Acceptance

- **P3-01:** the integrator reproduces each recorded battery within tolerance.
- **P3-02:** the shadow covers every kept step of every pass.
- **P3-03:** with strobes in place of floods, the v3 battery stays above the abort floor on both passes.
- **P3-04:** the v3 dry mass equals the v2 dry mass plus the build's lumps.

## 5. Limits

- Self-shadowing by the inspector's own arms and floodlight heads is not counted; only the target casts.
- The Roman encounter was flown against Roman scene v3; its shadow is cast by v4, which shares the frame origin.
- The wing rotation sense about the mount is the authored rest pose turned by the recorded angle; wing cells sit within 0.2 m of the mount, small against the target's shadow edges.
