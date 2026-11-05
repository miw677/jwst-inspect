"""Assemble the Solar System Observatory publication staging directory from one attempt and one native session, ready for jwst-asset-publish."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from observatory.common import atomic_json, knob
from observatory.layout import package_root
from observatory.publication import assemble, finalize, publication_audit

DEFAULT_NAME = "solar_system_observatory/versions/v6"


def audit(argv):
    """Refuse a package or candidate that names a private folder anywhere or whose stage resolves assets outside it."""
    parser = argparse.ArgumentParser(description="List every private folder path and every unresolved USD asset path in a staged candidate or a published package; exits non-zero when any is found.")
    parser.add_argument("--candidate", required=True, type=Path, help="staged candidate, or the published package itself")
    parser.add_argument("--publication-root", type=Path, help="where the package is or will be published; read from handoff/publication.json by default")
    parser.add_argument("--report", type=Path, help="write the full findings as JSON here, outside the candidate")
    args = parser.parse_args(argv)
    candidate = args.candidate.resolve()
    publication_root = args.publication_root or Path(json.loads((candidate / "handoff/publication.json").read_text())["publication_root"])
    if args.report and args.report.resolve().is_relative_to(candidate):
        raise SystemExit("the report must live outside the candidate, whose manifest refuses extra files")
    result = publication_audit(candidate, publication_root)
    private, closure, records = result["private"]["findings"], result["usd_closure"], result["records"]
    rows = int(knob("OBS_AUDIT_PRINT_ROWS", 40))
    for row in private[:rows]:
        print(f"private {row['kind']} {row['path']}: {row['sample'][:160]}", flush=True)
    for row in closure[:rows]:
        print(f"usd_closure {row['reason']} {row['layer']}: {row['asset'][:160]}", flush=True)
    for row in records[:rows]:
        print(f"missing_record_path {row['named_in']}: {row['record_path'][:160]}", flush=True)
    if args.report:
        atomic_json(args.report, {"candidate": str(candidate), "publication_root": str(publication_root), **result})
    refused = bool(private or closure or records)
    print(
        f"Publication audit candidate={candidate} files={result['private']['files']} usd_layers={result['private']['usd_layers']} private_findings={len(private)} files_with_private_findings={len({row['path'] for row in private})} usd_closure_findings={len(closure)} missing_record_paths={len(records)} verdict={'REFUSED' if refused else 'PASS'}",
        flush=True,
    )
    return 1 if refused else 0


def clean_source_commit(source_root):
    """The canonical repository and the commit of the source tree the candidate is assembled from, which must hold no uncommitted change."""
    def git(*args):
        return subprocess.run(["git", "-C", str(source_root), *args], capture_output=True, text=True, check=True).stdout.strip()

    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit(f"refused: {source_root} has uncommitted changes; the reproduction record names the commit the candidate is assembled from")
    return {"repository": git("remote", "get-url", "canonical"), "commit": git("rev-parse", "HEAD")}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "audit":
        raise SystemExit(audit(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "finalize":
        parser = argparse.ArgumentParser(description="Attach an executed verification proof to its unchanged candidate; preserve the verified manifest and generate the final custody manifest.")
        parser.add_argument("--candidate", required=True, type=Path)
        parser.add_argument("--notebook-set", required=True, type=Path)
        parser.add_argument("--run-summary", required=True, type=Path)
        args = parser.parse_args(sys.argv[2:])
        finalize(args.candidate, args.notebook_set, args.run_summary)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=Path, help="the attempt root whose session is published")
    parser.add_argument("--session", required=True, help="native session id whose launch dependency closure becomes the payload")
    parser.add_argument("--out", required=True, type=Path, help="staging directory to create under private scratch; passed to jwst-asset-publish request --source")
    parser.add_argument("--veritas-manifest", required=True, type=Path, help="VERITAS H asset manifest.json inside the attempt")
    parser.add_argument("--mission-archive", required=True, type=Path, help="mission_archive.json of the sequence inside the attempt")
    parser.add_argument("--capabilities", required=True, type=Path, help="observatory.capabilities response of the published session, saved through tools/observatory/control.py")
    parser.add_argument("--name", default=knob("OBS_PUBLICATION_NAME", DEFAULT_NAME), help="asset name under /data/shared/assets/digital_twin")
    parser.add_argument("--film", action="append", default=[], type=Path, help="film directory or file to carry under film/")
    parser.add_argument("--closed-log", action="append", required=True, type=Path, help="closed indexed implementation log; the current verification log attaches later to the forge request")
    parser.add_argument("--log-index", type=Path, default=Path(knob("OBS_AGENT_LOG_INDEX", "/data/groups/digital_twin/agent_logs/index.csv")))
    parser.add_argument("--suite-receipt", action="append", required=True, type=Path, help="complete current-source lane receipt directory; supply container, venv and mcp")
    parser.add_argument("--sweep", action="append", default=[], type=Path, help="completed survey directory with all scientific buffers; one per configured target unless that target's survey is omitted")
    parser.add_argument("--omit-survey", action="append", default=[], metavar="TARGET=DECISION", help="publish a configured target without its survey, naming the decision that omitted it")
    parser.add_argument("--mcp-receipt", required=True, type=Path, help="passed live MCP lifecycle result.json for the publishing session")
    args = parser.parse_args()
    omitted = []
    for item in args.omit_survey:
        target, _, decision = item.partition("=")
        if not target or not decision.strip():
            parser.error(f"--omit-survey takes TARGET=DECISION: {item}")
        omitted.append((target, decision))
    publication_root = Path(knob("OBS_ASSET_ROOT", "/data/shared/assets/digital_twin")) / args.name
    out = assemble(
        args.attempt,
        args.session,
        args.out,
        args.veritas_manifest,
        args.mission_archive,
        args.capabilities,
        publication_root,
        films=args.film,
        closed_logs=args.closed_log,
        log_index=args.log_index,
        suite_receipts=args.suite_receipt,
        sweeps=args.sweep,
        mcp_receipt=args.mcp_receipt,
        omitted_surveys=omitted,
        reproduction=clean_source_commit(package_root()),
    )
    manifest = json.loads((out / "handoff/manifest.json").read_text())
    print(f"Publication candidate staged name={args.name} files={manifest['count']} bytes={manifest['bytes']} staging={out}", flush=True)
    print(f"Next: execute the full verification notebook against {out}, export its proof triplet, then run publish_package.py finalize before requesting publication", flush=True)


if __name__ == "__main__":
    main()
