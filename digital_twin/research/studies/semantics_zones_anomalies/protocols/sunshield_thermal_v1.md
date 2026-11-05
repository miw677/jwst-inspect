# Sunshield Thermal Protocol

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

With its sourced coatings, the scene's five membranes as built, the spacecraft bus held at its stated temperature and the telescope side within its stated ceiling, a radiative balance of sunlight and infrared traced through the stack reproduces NASA's modelled layer 1 maximum of 383 K and layer 5 maximum and minimum of 221 K and 36 K, inside the spread its sourced input ranges allow.

## 2. Conditions

- **Solver:** Monte Carlo ray tracing with NVIDIA Warp mesh ray queries on the GPU; specular coatings absorb with their absorptance or emittance and reflect the rest; the traced exchange reduced on the device to a sparse matrix and one GMRES solve in sigma T^4 for every patch with the boundaries at fixed temperature, their coupling to each patch taken by reciprocity from the patch's own rays so small patches are as well sampled as large ones; deep space as the sink.
- **Geometry:** the pinned scene's five sunshield membranes as built, their Si-coated sun-side copies left out as the same films; the measured gaps lie inside NASA's spacing statement, and the stack is not restacked because a restack moves films through the fixed bus at the core.
- **Coatings:** Si on the sun side of layers 1 and 2 with TFAWS 2023's emittance and an absorptance bracket from its alpha-to-emittance ratio and its 50 percent solar reflectance; vapour-deposited aluminium (Henninger 1984) on every other face.
- **Sun:** NASA's irradiance at 1 AU scaled to the mean JWST heliocentric distance of the Horizons states, along the stack normal.
- **Bodies:** the bus, propulsion and star tracker as one boundary at TFAWS 2023's 270 and 300 K; the primary mirror, backplane, secondary mirror, ISIM and baffle as a second boundary between the sky and TFAWS 2023's 55 K ceiling; each boundary with emittance between bare VDA and a black body; the solar array, antenna, booms, thermal blankets, deployed tower and secondary support as solar shadows only.

## 3. Metrics

- **Bookkeeping:** solar and infrared ray closure, energy closure and the count of negative solutions.
- **Convergence:** the reciprocity asymmetry and the comparison temperatures over a fourfold ray ladder and a halving patch ladder.
- **Scene:** the layer count against NASA's statement, and the measured gaps at the centre and the edge against NASA's spacing.
- **Comparison:** the layer 1 maximum and the layer 5 maximum and minimum over every combination of absorptance and of both boundaries' temperature and emittance.

## 4. Acceptance

- **Bookkeeping:** ray and energy closure within 1e-9, intercepted sunlight within 5 percent of Menzel 2023's 218,000 W, and no negative solution.
- **Convergence:** the asymmetry falling by at least a factor 0.65 per fourfold ray increase (ray noise gives one half), comparison temperatures within 2 K between the two highest ray counts and within 5 K between the two finest patches.
- **Scene:** five membranes, centre gaps between one and two inches and edge gaps within 20 percent of ten inches.
- **Comparison:** each published value inside the model's bracket, no sun-side patch above Menzel 2023's 400 K, and no shaded patch above the hottest body it can see; nothing is tuned to meet it.

## 5. Evidence

- **Tables:** `outputs/tables/{inputs,scene_gaps,bodies,solar_budget,ray_ladder,patch_ladder,bracket,radial_profiles,gaps,gates}.csv` and `reference_temperatures.parquet`.
- **Figures:** `outputs/figures/{scene_gaps,layer1_sunlight,convergence,layer_maps,radial_profiles,published_comparison,compute_usage}.png` with sidecars.
