# Schema v2 rejecting examples

Validate these against the `SegmentationClasses` definition in `../../synthetic_schema_v2.json`. `segmentation_valid.json` must pass. `segmentation_invalid_id.json` must fail: secondary_mirror has G1 ID 2, not primary_mirror_segment ID 1. These are authored fixtures, not real run outputs.

`tests/test_schema_v2_checkpoint.py` exercises both files and the full dataset validator with a valid fixture followed by an inconsistent frame ID. Future-timestamp and forbidden-field rejection are still A3 gaps, not established by these fixtures.
