"""w66: the ten rows packaging writes carry the same provenance stamps as the rest.

Every registry row the notebook writes says which attempt of the run wrote it, which step it belongs to, and
whether the bytes were measured in this process or restored from a checkpoint. The packaging script appends ten
rows of its own for the exports, the baseline copies and the accounting snapshot, and those three fields are
absent from them: the script is a separate process that predates the resume layer and never learned the stamps.

Packaging writes the file it registers, in the attempt it is running in, so the answer for all ten is the same
one every other written row gives: measured, in this attempt. The attempt is the count of prior attempts the
run's own attempts file records, which is what the notebook counts.
"""

OLD = '''    def register(path, note):
        row = {"path": str(path.relative_to(run_root)), "run_id": args.run_id, "producer": "13 package_run", "sha256": sha256_file(path),
               "bytes": path.stat().st_size, "parameter_hash": registry_rows[0]["parameter_hash"] if registry_rows else "", "created_utc": utc_now(), "sources": [], "note": note}'''

NEW = '''    # Packaging is its own process, so it reads the attempt off the rows the notebook left rather than counting
    # one for itself; the bytes below are written here, by this attempt, which is what "measured" means.
    packaging_attempt = max((int(r.get("attempt", 1) or 1) for r in registry_rows), default=1)
    def register(path, note):
        row = {"path": str(path.relative_to(run_root)), "run_id": args.run_id, "producer": "13 package_run", "sha256": sha256_file(path),
               "bytes": path.stat().st_size, "parameter_hash": registry_rows[0]["parameter_hash"] if registry_rows else "", "created_utc": utc_now(), "sources": [], "note": note,
               "attempt": packaging_attempt, "step": "packaging", "origin": "measured"}'''


def apply(nbk):
    nbk.sub(OLD, NEW)
