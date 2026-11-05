"""Export the staged sponsor brief through the shared converter in the project dark theme, each section opening a page, and refuse a PDF longer than BRIEF_PDF_MAX_PAGES."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path


def knob(name: str, default):
    """An environment knob with its documented default, cast to the default's type."""
    return type(default)(os.environ.get(name, default))


def sha256(path: Path) -> str:
    """The sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def header_id(title: str) -> str:
    """The GitHub-style anchor the converter gives a heading."""
    return re.sub(r"\s+", "-", re.sub(r"[^\w\s-]", "", title.strip().lower()))


def pages(pdf: Path) -> int:
    """The page count pdfinfo reports."""
    out = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout
    return int(next(line.split(":", 1)[1] for line in out.splitlines() if line.startswith("Pages:")))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", type=Path, required=True, help="stage_brief.py output holding the markdown, figures/ and stage_manifest.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    converter = Path(knob("BRIEF_PDF_CONVERTER", "/data/shared/admin/JWST_Inspect/assets/docs/md_to_pdf_shared.py"))
    css = Path(knob("BRIEF_PDF_CSS", str(converter.parent / "shared_pdf_dark.css")))
    mermaid = Path(knob("BRIEF_PDF_MERMAID_CONFIG", str(converter.parent / "mermaid_dark_config.json")))
    max_pages, margin, img_height = knob("BRIEF_PDF_MAX_PAGES", 60), knob("BRIEF_PDF_MARGIN", "0.5in"), knob("BRIEF_PDF_IMG_MAX_HEIGHT", "7.5in")
    # paired figures sit side by side inside a fenced .pairs div; the shared stylesheet itself stays untouched
    extra_css = knob("BRIEF_PDF_EXTRA_CSS", ".pairs { text-align: center; } .pairs img { display: inline-block; margin: 0.3em 0.4%; vertical-align: top; }")
    manifest = json.loads((args.staged / "stage_manifest.json").read_text())
    brief = args.staged / manifest["brief"]["file"]
    text = brief.read_text()
    title = next(line[2:].strip() for line in text.splitlines() if line.startswith("# "))
    # every section after the contents opens a page, numbered or not
    sections = [line[3:].strip() for line in text.splitlines() if line.startswith("## ") and line[3:].strip() != "Contents"]
    breaks = [header_id(s) for s in sections]
    print(f"[PDF] start brief={brief} sections={len(sections)} breaks={breaks} converter={converter} css={css} margin={margin} img_max_height={img_height} max_pages={max_pages}", flush=True)
    # the converter reads its WeasyPrint binary from the environment when it is imported
    os.environ["WEASYPRINT"] = knob("BRIEF_PDF_WEASYPRINT", "/data/shared/env/miniforge3/envs/jwst-base/bin/weasyprint")
    spec = importlib.util.spec_from_file_location("md_to_pdf_shared", converter)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp.pdf")
    module.convert_md(brief, tmp, [args.staged], css=css, mermaid_cfg=mermaid, preprocess_mermaid=False, title=title, page_break_ids=breaks, margin=margin, img_max_height=img_height, extra_css=[extra_css])
    count = pages(tmp)
    tmp.replace(args.out)
    sidecar = {"schema": "jwst-brief-pdf-v1", "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "slurm_job": os.environ.get("SLURM_JOB_ID", "absent"), "brief": str(brief), "brief_sha256": sha256(brief),
               "stage_manifest_sha256": sha256(args.staged / "stage_manifest.json"), "converter": str(converter), "converter_sha256": sha256(converter), "css": str(css), "css_sha256": sha256(css), "weasyprint": os.environ["WEASYPRINT"],
               "page_breaks": breaks, "extra_css": extra_css, "margin": margin, "img_max_height": img_height, "pages": count, "max_pages": max_pages, "pdf": args.out.name, "sha256": sha256(args.out), "bytes": args.out.stat().st_size}
    args.out.with_suffix(".sidecar.json").write_text(json.dumps(sidecar, indent=1) + "\n")
    print(f"[PDF] wrote {args.out} pages={count} max={max_pages} bytes={sidecar['bytes']} sha={sidecar['sha256'][:12]}", flush=True)
    if count > max_pages:
        raise SystemExit(f"the brief exports to {count} pages, over BRIEF_PDF_MAX_PAGES={max_pages}; tighten the source, never the limit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
