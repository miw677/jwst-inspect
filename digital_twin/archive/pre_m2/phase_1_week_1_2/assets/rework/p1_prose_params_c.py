#!/usr/bin/env python3
"""Section 4 clean-up pass: the last over-long comments, over-long blocks and multi-line docstrings."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prose_edit

EDITS = [
    (18,
     "# Authored component specification (class, minimum instances, name patterns), the single source for both the\n"
     "# contract and the taxonomy. Classes and counts come from the published observatory composition; the patterns\n"
     "# are authored from the measured model A prim vocabulary (hga the high-gain antenna, iec the ISIM electronics\n"
     "# compartment, wing the solar array, midstr and tube the deployable structure) and ordered specific to generic\n"
     "# because claim order is the tie-break. Hit counts are reported as evidence, never assumed.",
     "# Authored component specification (class, minimum instances, name patterns), the single source for both the\n"
     "# contract and the taxonomy. Classes and counts come from the published observatory composition; the patterns\n"
     "# are authored from the measured model A prim vocabulary, ordered specific to generic because claim order is\n"
     "# the tie-break."),
    (20,
     "# Allocation shape. Inside a Slurm allocation every GPU step overlaps the parent's already-held resources, so\n"
     "# a step requesting a generic resource the parent never held cannot be scheduled. Outside an allocation the\n"
     "# notebook requests slices of the shared team card rather than the whole card: this run peaks at 27.1 GiB, so\n"
     "# holding all 95 GiB would idle capacity nobody else could reach.",
     "# Allocation shape. Inside a Slurm allocation every GPU step overlaps the parent's already-held resources, so\n"
     "# a step requesting a resource the parent never held cannot be scheduled. Outside one the notebook requests\n"
     "# slices of the shared card rather than all 95 GiB, since this run peaks at 27.1 GiB."),
    (26,
     "# Vocabulary this notebook has retired, and the words that license discussing one as history. Each entry names machinery that no longer exists: synthetic-defect and negative-control discrimination (replaced by real stages failing real checks in the release pass, plan revision 4), the peak-signal-to-noise convergence floor (replaced by masked log-luminance error with a bootstrap interval), the end-of-run crossover study (replaced by the calibrated dispatcher in section 4.9), the literal pending frame-mapping state (replaced by a rotation measured from the geometry), and the state count that stopped being eleven two revisions ago.",
     "# Vocabulary this notebook has retired, and the words that license discussing one as history. Each entry names\n"
     "# machinery that no longer exists: synthetic-defect and negative-control discrimination, replaced by real\n"
     "# stages failing real checks; the peak-signal-to-noise convergence floor, replaced by masked log-luminance\n"
     "# error; the end-of-run crossover study, replaced by the calibrated dispatcher; and the pending frame-mapping\n"
     "# state, replaced by a rotation measured from the geometry."),
    (26,
     "# The declared observing attitude. It lives here rather than beside the lighting mathematics because section 4\n"
     "# is the whole of the configuration, and a knob registered after the freeze is a parameter two runs could\n"
     "# differ in while claiming one config hash. It sits by the field of regard, the band its pitch must satisfy.",
     "# The declared observing attitude. It lives here rather than beside the lighting mathematics because a knob\n"
     "# registered after the freeze is a parameter two runs could differ in while claiming one config hash. It sits\n"
     "# beside the field of regard, the measured band its declared pitch has to satisfy."),
    (29, "# a column cuDF cannot hold is a host table by evidence", "# a column cuDF cannot hold is host by evidence"),
    (30,
     "# Identity-independent hash: the frozen config minus the run-identity and execution-context knobs, which\n"
     "# legitimately differ between a run and its own resume. Artifact provenance, sidecar currency and step\n"
     "# checkpoints bind to it, so pause-and-resume across Slurm submissions stays valid.\n"
     "# The hashed fields are value, units and valid: what the knob makes the run do. A note is prose about why the\n"
     "# value is what it is and cannot change a measurement, so it stays in CONFIG_HASH, the record a reviewer\n"
     "# reads, and out of this one, the hash a resume answers to.",
     "# Identity-independent hash: the frozen config minus the run-identity and execution-context knobs, which\n"
     "# legitimately differ between a run and its own resume. Provenance, sidecar currency and step checkpoints\n"
     "# bind to it, so pause-and-resume across Slurm submissions stays valid.\n"
     "\n"
     "# The hashed fields are value, units and valid: what the knob makes the run do. A note cannot change a\n"
     "# measurement, so it stays in CONFIG_HASH, the record a reviewer reads, and out of this one."),
    (32,
     "# Run isolation: a new run writes into its own fresh runs/<RUN_ID>/ staging tree, so a file from another run\n"
     "# can never satisfy a deliverable check or enter the manifest. A continuation re-enters the tree whose frozen\n"
     "# configuration is identical to this one and revalidates its checkpoints instead of recomputing them, and\n"
     "# releases/candidate receives a promoted tree only through promote.sh after the gate.",
     "# Run isolation: a new run writes into its own fresh runs/<RUN_ID>/ staging tree, so a file from another run\n"
     "# can never satisfy a deliverable check or enter the manifest. A continuation re-enters the tree whose frozen\n"
     "# configuration is identical to this one and revalidates its checkpoints instead of recomputing them."),
    (32,
     "# Snapshot the recorded review evidence into the run tree: the gate scores exactly the evidence state this run saw, hashed into its manifest.",
     "# Snapshot the recorded review evidence into the run tree, so the gate scores exactly the evidence state this\n"
     "# run saw, hashed into its manifest."),
]

DOCSTRINGS = [
    (32, "dry_reseed", "Copy in every donor artifact this tree is missing, never overwriting, and report how many."),
    (32, "dry_unmeasurable", "True when this bar cannot be evaluated under replay, recording which bar and why."),
    (32, "dry_donor_report", "The donor's copy of a report this run cannot produce, stamped with the run it came from."),
]

if __name__ == "__main__":
    prose_edit.apply(EDITS)
    prose_edit.set_docstrings(DOCSTRINGS)
