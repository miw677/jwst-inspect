# Group 2 QA

`check_layout.py` verifies the retained migration-source hashes and the reviewed canonical destination hashes; intentional adaptations are recorded in `layout_copy_manifest.json`. `test_layout.py` checks self-contained run bundles and `test_lighting_controller.py` checks canonical notebook routing.

Run CPU tests with `python -m unittest discover -s benchmark/tests` and `python -m unittest discover -s benchmark/qa`. The schema validator is `src/validation/validate_schema_v2.py`; see [schema v2](../docs/schema_v2.md).

Generated validation reports belong beside the development run (private scratch or the team run tree `/data/groups/benchmark/runs/`), then in retained team records. They are not written into this tracked QA directory. CPU tests do not establish GPU replay equivalence or appearance acceptance.
