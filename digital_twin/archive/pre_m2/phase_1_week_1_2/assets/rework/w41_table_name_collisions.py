#!/usr/bin/env python3
"""W41: three names each meant two different tables, and the zone coverage check read the wrong one.

The run reached section 8.4 and died on `KeyError: 'class'`, evaluating

    rebuild_classes = rebuild_df["class"].to_arrow().to_pylist()

against a table that has no `class` column. It has `current_class` and `proposed_class`, because by then
`rebuild_df` was not the table that line was written for. Two steps build a table and bind it to that one name:

    section 8.1  the rebuild *plan*, one row per component class, with `class`, `required`, `unique_assemblies`
    section 8.2  the rebuild *queue*, one row per prim the Week 3 rebuild must open, with `prim_path`, `repairs_needed`

The queue runs second, so from section 8.2 onward `rebuild_df` is the queue, and the coverage re-check —
whether every class in the rebuild plan exists in the taxonomy draft — was asking the queue for a column only
the plan has. It is a real check on real evidence and it had simply lost its subject. It had never run: no run
had reached section 8.4 before this one.

The collision reached further than the failure. `ckpt_provides.py` derives each step's contract from the names
its cells bind that later cells read, so it saw section 8.4 reading `rebuild_df`, and duly recorded that
`rebuild_queue` provides it. A resumed run would therefore restore the queue table into the name and take the
same wrong turn, with a contract that says it did the right thing.

Neither table is renamed to something arbitrary: each takes the name of the step that builds it, so the name
says which table it is at every use site and neither can be reached by accident.

    rebuild_rows / rebuild_df  ->  rebuild_plan_rows / rebuild_plan_df    (section 8.1, and the reader in 8.4)
    rebuild_rows / rebuild_df  ->  rebuild_queue_rows / rebuild_queue_df  (section 8.2, and its contract entry)

Two more names have the same shape and are corrected before they cost anything, because a name that means two
tables is not less dangerous for having been lucky so far:

    `audit_df` is the texture and material binding audit in section 7, and the sampled-frame audit in section
    12 rebinds it from `audit_sample_rows`; the latter becomes `audit_sample_df`.

    `ndf_match_df` is the authored Blinn-to-GGX conversion match, and the rendered-lobe fit two cells later
    rebinds it to the widths measured from the renders, which is a different measurement of a different thing
    and is now `ndf_render_fit_df`. Nothing outside those cells reads either, which is exactly why the
    overwrite went unnoticed: the second table quietly replaced the first and no one asked for it again.

`tests/test_provenance_and_config.py` now refuses the class outright: a name bound to a `dframe(...)` may be
bound in one cell and no other. That is a stronger rule than this defect needs, and it is the rule worth having
— the failure here was not that a wrong column was read but that two tables could share a name at all, and the
notebook's globals are one namespace from the first cell to the last.
"""

REBUILD_PLAN_MARKER = 'rebuild_md = f"""# Target Hierarchy Rebuild Plan'
REBUILD_QUEUE_MARKER = "%%step_checkpoint rebuild_queue only"
ZONE_MARKER = "# Coverage re-check: every rebuild-plan component class must exist in the taxonomy v1 draft."
CONTRACT_MARKER = '''    "rebuild_queue": [
        "rebuild_df"
    ],'''
AUDIT_SAMPLE_MARKER = 'audit_df = dframe("audit", audit_sample_rows)'
NDF_FIT_MARKER = '_cam = brdf_raw["sphere_camera"]'


def apply(nbk):
    # Section 8.1 builds the plan. The reader in 8.4 is the line that failed, and it wanted this table.
    nbk.edit(REBUILD_PLAN_MARKER, "rebuild_rows", "rebuild_plan_rows", count=4)
    nbk.edit(REBUILD_PLAN_MARKER, "rebuild_df", "rebuild_plan_df", count=10)
    nbk.edit(ZONE_MARKER, "rebuild_df", "rebuild_plan_df", count=1)

    # Section 8.2 builds the queue, and its contract entry has to follow the name it now binds.
    nbk.edit(REBUILD_QUEUE_MARKER, "rebuild_rows", "rebuild_queue_rows", count=16)
    nbk.edit(REBUILD_QUEUE_MARKER, "rebuild_df", "rebuild_queue_df", count=3)
    nbk.sub(CONTRACT_MARKER, CONTRACT_MARKER.replace('"rebuild_df"', '"rebuild_queue_df"'))

    nbk.edit(AUDIT_SAMPLE_MARKER, "audit_df", "audit_sample_df", count=2)
    nbk.edit(NDF_FIT_MARKER, "ndf_match_df", "ndf_render_fit_df", count=1)
