# Public report, video and portable presentation

- **[Report](JWST-inspection-and-image-guided-flight.pdf):** final four-page briefing,
  with consistent typography, original paired images and the image-controlled
  flight plan.
- **[Video](JWST-inspection-63-captures.mp4):** 90-second presentation of the recorded
  simulated mission; 63 capture markers follow their recorded positions and times.
- **[Input data](briefing-data.json):** all eight held-out result cells, mission
  summary and hashed presentation images.
- **[Delivery manifest](MANIFEST.json):** SHA-256 and byte length of each delivery file.
- **[External research artifacts](ARTIFACTS.json):** retained model and evidence
  package locations, identities and scope.

The PDF, video and PNG files use Git LFS. A clone with LFS downloads disabled
contains pointers until `git lfs pull` retrieves the media.

## Rebuild the report

From the repository root, in an environment containing the packages listed in
`autonomous/src/ppo_unet_campaign/ppo/presentation/requirements-briefing.txt`:

```sh
python autonomous/src/ppo_unet_campaign/ppo/presentation/briefing.py \
  --data autonomous/docs/ppo_unet_campaign/first-iteration/briefing-data.json \
  --output /path/to/new-report-folder
```

The command verifies input image hashes and the eight expected result cells,
then writes a four-page PDF, page previews and extracted text. It runs on CPU
without models, training, rescoring, simulation or cloud access. Use a new
output folder. Matplotlib uses Arial; PDF text uses Helvetica. Font availability
and PDF metadata can affect byte identity across platforms.

The source was checked by rebuilding all four pages locally and comparing
rendered page pixels and text with the delivered report. The final public PDF
remains the exact visually reviewed artifact.

## Images and interpretation

The side-by-side example is test view 86, chosen after the study for visibility.
RGB exposure was not modified. All held-out views, including shadowed views,
remain in the reported scores. The reference image is a palette rendering of
CAD-derived component IDs.

The video uses the recorded simulated trajectory and original onboard images.
The external route view is schematic. Its illustrative sky uses ESO/S. Brunier's
[Milky Way panorama](https://www.eso.org/public/images/eso0932a/), licensed
CC BY 4.0; the background was cropped, resized and dimmed for presentation.
The sky does not alter the camera observations used for evaluation.

Source inspection and full video decode were checked in the campaign.
Interactive browser playback was not independently rehearsed under the local
browser restrictions.
