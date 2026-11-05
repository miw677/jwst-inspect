# V2 preparation: decisions and handoff checklist

We can review the candidate now. A usable v2 perception MVP additionally needs an agreed dataset disposition and split, compatible trained weights, and a tested inference example.

## Group 2 preparation

| Work item | Current state / next deliverable | Responsible role |
| --- | --- | --- |
| Candidate inventory and reading example | Prepared here; report hashes and sample access checks recorded | Packaging lead |
| Quality disposition | Resolve or explicitly disposition the 193 failures; retain original reports and identify implications for full G2-04 acceptance | G2-03 quality owner with generator/scene owners |
| Label qualification | Confirm v2 mirror binding and label contract using the existing cross-version findings | Semantic reviewer and Group 1 scene owner |
| Split proposal | Record intended scope, selection rule, lineage, paired membership, exclusions and hashes; review overlap with previously inspected data | Split/protocol owner and package reviewer |
| V2 baseline | Use the v2-trained candidates in [PR #187](http://jwst-ws:3970/jwst-inspect/jwst_inspect/pulls/187); request the model owner's initial-MVP recommendation, reconcile split membership and bind verified weights/configuration before inference qualification | G2-06 model owner |
| Evidence custody | Obtain retained-record mappings and resolve the receipt requirements for new source work; do not infer completion from PR #162 merging | Evidence producer, packaging lead and maintainer |
| Consumer package | Bind accepted data/model/contract artifacts, then execute a loading and inference walkthrough | Packaging and inference owners |
| Reproduction | Record clean-environment regeneration/inference results at the required task scope | G2-28 audit roles |

Roles follow the project task cards; this checklist does not assign new personal commitments or dates. Confirm owners and dates when the corresponding work is agreed. Existing v1 family/split limitations remain relevant; copying the old frame split does not establish a new untouched final test set.

## Group 3 input request draft

For each use case that the current dataset and component-segmentation output cannot support, provide:

1. The task and consuming function: for example, choosing another inspection view versus estimating pose for navigation.
2. One representative input and the expected output, including units, frame names, time semantics and missing-data behavior.
3. A small independent flight sample with calibration and separate evaluation truth, plus examples of different roll/view directions and camera settings.
4. The minimum success criterion and required date, and whether an existing geometric pose provider already covers it.

For an inspection example, show how a component mask or uncertainty observation should change the next requested view. For a navigation example, show the required position/quaternion convention and how the estimator consumes it. Neither example assumes that Group 2 has agreed to train a pose model.

## Integration and optional feasibility work

PR #143 covers G2-16/18 work; PR #144 covers G2-23 work. Both were unmerged at the inventory timestamp. Refresh their status and inspect their actual deliverables before making package claims. Their existing acceptance criteria remain separate from optional pose development.

If the use-case discussion establishes a pose gap, propose a bounded dataset-reuse pilot: validate representative labels and calibration, compare Factory viewpoints with Group 3 flight observations, and test a single-image baseline only if a learned provider and owner are selected. Decide on additional rendering or temporal modelling from those results. No new GPU work is scheduled by this document.

## Before a shared v2 release

- Record the accepted scope and unresolved limitations without changing historical failures.
- Bind the dataset selection and split; preserve RT/PT membership and check lineage overlap.
- Bind a v2-qualified model, its input/output contract, preprocessing and evaluation evidence.
- Replace working evidence references with verified retained mappings and complete required receipts.
- Run the documented consumer example in the declared environment, including model inference when weights are available.
- Produce the manifest, data/model cards, loading instructions and validation/reproduction records; publish through the established process.

Until then, share this as a candidate review dossier. Dataset review and requirements discussion can proceed while model and integration work continues.

## Initial model handoff request draft

For the v2 MVP, which checkpoint(s) from #187 do you recommend? Please provide the model configuration, preprocessing, dependencies, class mapping, checkpoint hashes, evaluation records and known limitations. Also confirm the actual split membership and treatment of the nominal-failing frames. We can review the dataset now and add the verified model separately; no request to finish all optional experiments is implied.
