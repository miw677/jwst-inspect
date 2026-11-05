# G2-03 Retained V1 Validation

We execute the fixture and corruption suite and audit both complete retained B1 pilots under the unchanged pre-v6 image criteria. We reject failing V1 captures now and defer inspector-lighting correction to V2. Successful fixture/corruption checks do not accept the rejected dataset.

The executed notebook and HTML are the original proof from job 7818. The PDF is exported directly from the executed notebook's HTML with headless Chrome (AGENTS.md section 43), so the three files carry the same cells and outputs. Full-run accounting, measured preparation concurrency, reports and checks are referenced by `manifest.json`. Brightness and clipping cover the frozen stratified audit, while nominal schema/integrity and nonblack checks cover every frame. No downstream perception-accuracy or calibrated-lighting claim is made.

The proof records are prepared for custodian retention. No sealed destination is claimed until the custodian returns it. Reviewer and receiver confirmation remain open. The current source is `../../../notebooks/g2_03_sensor_validation.py`; image-review examples are in the sibling `image_suitability_agreement_002` snapshot.
