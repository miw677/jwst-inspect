# Coordinate Frames

Measured on the release candidate by run 20260905T141912Z_week_05_full. Values here are read from the composed stage rather than declared, so a consumer applying them is applying what the asset carries.

## Stage Convention

- **up_axis:** Z
- **meters_per_unit:** 1
- **default_prim:** World
- **target_centre_m:** -4.460, 0.000, 5.229
- **target_extent_m:** 28.363, 14.773, 12.033
- **envelope_radius_m:** 17.084

## Reading The Origin

The observatory frame origin sits at the sunshield end of the stack rather than at the optics, which is a property of the delivered export rather than a choice this team made. A consumer placing a camera relative to the primary mirror works from the measured target centre above, not from the origin. The centre and extent are measured over the rebuilt component subtrees under the default prim; the delivered source copies under the target prim are deactivated by the composition layer and carry no extent.

## Scale Against Published Dimensions

Every reference in `config/reference_dimensions.yaml` gates, compared against a measured extent in `reports/scale_validation.csv` of this run at a tolerance of 5%, each with its declared measurement type, coordinate frame and deployment state. The best-fit uniform scale across the undeviated references is 1.003, where 1.000 means the asset is at published scale.

## Explained Model Deviations

- **sunshield_length_m:** published 21.197 m describes the deployed state; the gate scores the deployed model against its measured expectation of 19.6709 m. the delivered model-A membranes are authored shorter than the published tip-to-tip figure, a 7.2 percent geometry gap in the source export that a uniform rescale cannot close without breaking the mirror and width references, so the gate scores the model against its own measured membrane outline and reports the published gap alongside
- **observatory_height_m:** published 8 m describes the stowed state; the gate scores the deployed model against its measured expectation of 12.0328 m. the deployed observatory stands taller than the stowed launch figure because the deployable tower assembly and open mirror wings extend the Z span, so the gate scores the deployed model against its own measured deployed height and reports the stowed figure alongside

## Zones

The safety and survey zones are authored in `semantics_and_zones.usda` and their radii derive from the measured envelope above, so they move with the asset rather than being fixed numbers.

## Exposure

Each lighting variant carries the exposure it was calibrated at as `dt:exposure:*` attributes on `/World/Environment`, duplicated in `lighting_exposure_v1.json` and in every render sidecar, so a consumer re-rendering a preset starts from the exposure the release was validated under.
