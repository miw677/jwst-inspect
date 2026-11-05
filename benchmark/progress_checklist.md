# Group 2 — Progress Checklist

Our copy of the kickoff plan's Master Checklist (section 11), copied into the team tree
per X-01. Delivery owner (Crystal Huang) walks this at every milestone review — the
summary of record for "are we on track." Trimmed to Group 2's own items (G2-xx) plus
cross-team items (X-xx, DP-x) that name Group 2 people or gate our milestones. G1-xx and
G3-xx items are dropped here for a focused working view; the kickoff plan's own Master
Checklist (section 11) is the full cross-team record if a G1 or G3 dependency needs
checking.

## Implementation Direction (2026-09-01)

Group 2's canonical generation path is shifting from `benchmark/src/generation/legacy/replicator_generate.py`
(the Generator) to Arturo Gamboa's `synthetic_data_factory` (the Factory) as the primary
implementation. The acceptance bars below are unchanged: schema v1 still freezes at DP-1,
the validation suite still blocks releases, dataset v0.1 still needs to publish by September 4.
What changes is the implementation underneath G2-01, G2-02, G2-03, and G2-04: schema v1
gets drafted against what the Factory actually emits (frozen-state RT/PT counterfactual
pairs, native and refined bounding boxes, per-frame depth QA sidecars) instead of what the
Generator emits.

This follows the September 1 status audit's own remediation ordering
(`group_2_status_report.pdf`, Arthur Perotti): the audit's verdict is that the Factory is
legitimate delivery, not drift, once it consumes Group 1's published scene, emits
schema-v1-conformant output under a rejecting validator, runs under the project seed, and
records throughput to MLflow. See `decisions.md` for the logged decision and
`FactoryV2EndtoEnd.html` for the team-owned architecture roadmap this direction follows.

The older Generator is retained under `benchmark/src/generation/legacy/` for historical use.

## M1 Foundations (Due August 7)

- [ ] X-01 Kickoff held; bars ratified; roles confirmed; checklists copied (delivery owners, Jul 25-31)
- [ ] X-02 Every member completed the Know Before You Read access checklist, including the Slurm GPU job and the MLflow run (all 18, Aug 7)
- [x] G2-02 Pipeline v1 micro-batch regenerates byte-identically; throughput measured (Arturo M. Gamboa, due Aug 21, M1 progress check) — closed 2026-09-04 at real 1,000-frame scale, 99.975% tiered byte-identity gate, MLflow logged, see decisions.md
- [ ] All groups: team decision logs created, first entries written (Aug 7)

## M2 First Handoffs (Due September 4)

- [x] G2-01 Schema v1 frozen at DP-1 (Crystal Huang)
- [ ] G2-03 Output validation suite blocking releases (Chi Chun Siu); retained V1 criteria reject failing pilot captures without threshold relaxation. Fixture and corruption checks pass, and complete pilot rejection evidence is recorded. Inspector-lighting correction is deferred to V2. Custodian retention, log receipt and reviewer/handoff confirmation remain pending. See [current evidence and remaining acceptance](docs/g2_03_sensor_validation.md).
- [ ] G2-04 Dataset v0.1 published, regeneration-verified (Arturo M. Gamboa)

## M3 Fidelity Releases (Due October 9)

- [ ] G2-05 Domain randomization fully parameterized plus coverage reports (Arturo M. Gamboa)
- [ ] G2-06 Perception tier 1 at or above floor, error analysis filed (Chloe Seo)
- [ ] DP-2 Mid-tier baseline decision logged (Jonathan Cirone plus David W. Trott)

## M4 Scale Launched (Due October 30)

- [ ] G2-07 Dataset v0.2 on scene v2 published (Arturo M. Gamboa)
- [ ] DP-3 Dataset scale committed from measured throughput (Crystal Huang plus Arturo M. Gamboa)
- [ ] G2-08 Dataset v1.0 generation running checkpointed on long (Arturo M. Gamboa)

## M5 Dataset and Policies (Due November 13)

- [ ] G2-08 Dataset v1.0 complete, QA green, manifest complete (Arturo M. Gamboa)
- [ ] G2-09 Perception tier 2 reported with CIs (Chloe Seo)

## M6 Evaluation Complete (Due December 4)

- [ ] G2-10 Anomaly detection suite reported (Yaimara Gonzalez Pineiro)
- [ ] G2-12 Ablations plus robustness report (Yi-wei Liu)
- [ ] G2-14 Data card plus quality report plus regeneration drill passed (Crystal Huang)
- [ ] DP-5 Final claims selected and logged (David W. Trott plus delivery owners)
- [ ] G2-11S (Stretch) SPEED+ transfer report (Chloe Seo)
- [ ] G2-13S (Stretch) Cosmos augmentation finding (Chi Chun Siu)

## M7 Content Complete and Final Release (December 8 and December 18-19)

- [ ] X-03 Paper content-complete, every number cites a sidecar (David W. Trott)
- [ ] X-04 Research video cut, 60-90 s baseline (Sarthak Baral, Gwen Sarapata, Arturo M. Gamboa)
- [ ] X-05S (Stretch) Mission rehearsal demo runs end to end (Gwen Sarapata plus Jonathan Cirone)
- [ ] X-06 Reproducibility audit: each group reproduces another group's package from docs alone (delivery owners, Dec 14-17)
- [ ] X-07 Final versioned release published; manifests complete; sign-off (delivery owners plus Arthur Perotti, Dec 18-19)

## Cross-Team Task Index

- [ ] X-01 Kickoff, ratification, checklist copies. July 25-31. Delivery owners plus the Program Director.
- [ ] X-02 Onboarding verification. By August 7. Every member works through the Know Before You Read access checklist; Arthur Perotti assists.
- [ ] X-03 Paper. Outline November 2; draft November 16 to December 8. David W. Trott (lead); group writers Seema Kavatkar, Crystal Huang, Yi-wei Liu.
- [ ] X-04 Research video. November 23 to December 16. Sarthak Baral (renders), Gwen Sarapata (rollouts), Arturo M. Gamboa (dataset visuals).
- [ ] X-05S Mission rehearsal demo (Stretch). November 30 to December 16. Gwen Sarapata and Jonathan Cirone; scene support Seema Kavatkar.
- [ ] X-06 Reproducibility audit. December 14-17. Groups swap packages: load the scene, regenerate the fixed-seed sample, run the baselines, reproduce the R2P table, from documentation alone.
- [ ] X-07 Final release. December 18-19. Versioned artifacts, manifests, updated documentation.
