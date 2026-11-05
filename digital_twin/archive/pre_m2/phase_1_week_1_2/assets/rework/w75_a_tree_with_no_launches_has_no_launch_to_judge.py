"""w75: the Kit clean-start bar joins the bars a replay cannot evaluate.

The host dry gate executed the whole notebook and stopped at the last section but one:

    no Kit launch of this run went through src/kit_app.py, so nothing verified the application configuration

which is true, and is the definition of a dry tree rather than a defect in one. Every contained child in such a
tree is replayed from a donor's journal, no application starts, and no journal is written; the bar has nothing
to read. The notebook already has the shape for this: `dry_unmeasurable` records the bar and the reason in
DRY_RUN.json, and `dry_donor_report` brings across the donor's own statement stamped with the run that made it.
Three other bars use it, and this is the fourth.

The section keeps every assertion it had for a real run. A tree that launched nothing says so, in the printed
line, in `kit_start.json` and in the list of bars the tree did not evaluate; it does not claim the launches were
clean, and it does not claim they were dirty either.
"""

# The declaration comes before the report, because the report has to say which of the two it is describing.
DECLARE_OLD = '''kit_start_report = {
    "run_id": RUN_ID, "generated_utc": utc_now(), "attempt": globals().get("RUN_ATTEMPT", 1),'''
DECLARE_NEW = '''# A tree whose every contained child was replayed started no application, so there is no launch here to judge.
# That is what a dry execution is, and the bar joins the others such a tree records as unevaluated. In a real run
# dry_unmeasurable is the constant False, so this is exactly the old "there must be launches" and nothing else.
kit_replay_only = not kit_governed_rows and dry_unmeasurable(
    "the Kit clean-start bar",
    "no application started in this tree: every contained child was replayed from the donor's journal, so nothing "
    "went through src/kit_app.py and no launch journal was written")

kit_start_report = {
    "run_id": RUN_ID, "generated_utc": utc_now(), "attempt": globals().get("RUN_ATTEMPT", 1),'''

# The report says whether the tree it describes launched anything, so its state cannot be read as a verdict on launches.
REPORT_OLD = '''    "measured": {"governed_launches": len(kit_governed_rows), "attempts_covered": sorted({r["attempt"] for r in kit_governed_rows}),'''
REPORT_NEW = '''    "measured": {"governed_launches": len(kit_governed_rows), "attempts_covered": sorted({r["attempt"] for r in kit_governed_rows}),
                 "evaluated": not kit_replay_only,
                 "evaluated_note": ("this tree replayed every contained child, so no application started in it and the state above is "
                                    "the absence of evidence rather than a verdict on any launch" if kit_replay_only else
                                    "measured from this run's own launch journal"),'''

ASSERT_OLD = '''assert kit_governed_rows, ("no Kit launch of this run went through src/kit_app.py, so nothing verified the application "
                           "configuration, the extension lists or the settings. Either every contained step was restored from a "
                           f"checkpoint written before section 5.9 existed, or the journal at {KIT_LAUNCH_LOG} was removed")
assert len(kit_experiences_used) == 1, \\
    f"the run's launches started from more than one application configuration ({', '.join(kit_experiences_used)}), so no single experience is under test"
'''
ASSERT_NEW = '''assert kit_governed_rows or kit_replay_only, ("no Kit launch of this run went through src/kit_app.py, so nothing verified the application "
                           "configuration, the extension lists or the settings. Either every contained step was restored from a "
                           f"checkpoint written before section 5.9 existed, or the journal at {KIT_LAUNCH_LOG} was removed")
assert len(kit_experiences_used) == 1 or kit_replay_only, \\
    f"the run's launches started from more than one application configuration ({', '.join(kit_experiences_used)}), so no single experience is under test"
kit_experience_named = kit_experiences_used[0] if kit_experiences_used else f"{Path(KIT_EXPERIENCE_PATH).name} (authored here, started by nothing in this tree)"
if kit_replay_only:
    kit_start_donor = dry_donor_report("kit_start.json")
    print(f"9.8 Kit clean start: not measured in this tree, which launched nothing. The donor it replayed measured "
          f"{kit_start_donor['measured']['governed_launches']} governed launch(es) with "
          f"{kit_start_donor['measured']['unexpected_error_records']} unexpected error-severity record(s) and state {kit_start_donor['state']}")
'''

PRINT_OLD = '''print(f"9.8 Kit clean start: {len(kit_governed_rows)} governed launch(es) across attempt(s) {kit_start_report['measured']['attempts_covered']} "
      f"from {kit_experiences_used[0]} with {len(KIT_APP_EXTENSIONS)} declared extension dependencies; "'''
PRINT_NEW = '''print(f"9.8 Kit clean start: {len(kit_governed_rows)} governed launch(es) across attempt(s) {kit_start_report['measured']['attempts_covered']} "
      f"from {kit_experience_named} with {len(KIT_APP_EXTENSIONS)} declared extension dependencies; "'''

MARKDOWN_OLD = '''    f"(`{kit_experiences_used[0]}`, {len(KIT_APP_EXTENSIONS)} declared extension dependencies against the stock experience's 122), "'''
MARKDOWN_NEW = '''    f"(`{kit_experience_named}`, {len(KIT_APP_EXTENSIONS)} declared extension dependencies against the stock experience's 122), "'''

# The acceptance row and the state vector read the same name, and a tree that launched nothing has no first
# experience to index. Both of them describe the run rather than judge it, so both take the named form.
ACCEPTANCE_OLD = '''from {kit_experiences_used[0]} with {len(KIT_APP_EXTENSIONS)}'''
ACCEPTANCE_NEW = '''from {kit_experience_named} with {len(KIT_APP_EXTENSIONS)}'''

STATE_OLD = '''governed launch(es) from {kit_experiences_used[0]} ({len(KIT_APP_EXTENSIONS)} declared extension dependencies)'''
STATE_NEW = '''governed launch(es) from {kit_experience_named} ({len(KIT_APP_EXTENSIONS)} declared extension dependencies)'''


def apply(nbk):
    nbk.sub(DECLARE_OLD, DECLARE_NEW)
    nbk.sub(REPORT_OLD, REPORT_NEW)
    nbk.sub(ASSERT_OLD, ASSERT_NEW)
    nbk.sub(PRINT_OLD, PRINT_NEW)
    nbk.sub(MARKDOWN_OLD, MARKDOWN_NEW)
    nbk.sub(ACCEPTANCE_OLD, ACCEPTANCE_NEW)
    nbk.sub(STATE_OLD, STATE_NEW)
