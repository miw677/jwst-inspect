#!/usr/bin/env python3
"""Render the findings-first review summary to the concise dark-theme PDF through the project standard pipeline (pandoc to HTML, WeasyPrint with the vendored dark stylesheet, page numbers, H2 page breaks); images above the width knob are downscaled for the review artifact while the originals stay untouched."""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import OpenImageIO as oiio
import weasyprint

p1_root = Path(__file__).resolve().parents[2]
# The document to render, and where to put it: either argument may be given, and the defaults are the run's
# own review summary, which is what packaging renders.
summary_md = Path(sys.argv[1]) if len(sys.argv) > 1 else p1_root / "outputs/reports/phase1_review_summary.md"
out_pdf = Path(sys.argv[2]) if len(sys.argv) > 2 else summary_md.with_suffix(".pdf")
css_path = Path(__file__).parent / "shared_pdf_dark.css"
max_img_w = int(os.environ.get("DT_P1_REVIEW_PDF_IMG_W", "1600"))
assert summary_md.exists(), f"review summary missing: {summary_md}"

# Pandoc renders GitHub-flavored markdown with auto header ids; images resolve relative to the reports directory where the summary lives.
pandoc = subprocess.run(
    ["/usr/bin/pandoc", "-f", "gfm+gfm_auto_identifiers", "-t", "html5", "--metadata", "pagetitle=Digital Twin Phase 1 Review Summary", str(summary_md)],
    capture_output=True, text=True)
assert pandoc.returncode == 0, f"pandoc failed: {pandoc.stderr[-400:]}"
html_body = pandoc.stdout

# Downscale oversized figure images into a scratch dir so the review PDF stays a review-sized artifact; the full-resolution originals remain the evidence.
scratch = Path(tempfile.mkdtemp(prefix="review_pdf_"))
def shrink(match):
    src = match.group(1)
    img_path = (summary_md.parent / src).resolve()
    if not img_path.exists():
        return match.group(0)
    buf = oiio.ImageBuf(str(img_path))
    if buf.has_error or buf.spec().width <= max_img_w:
        return match.group(0)
    scale = max_img_w / buf.spec().width
    resized = oiio.ImageBufAlgo.resize(buf, roi=oiio.ROI(0, max_img_w, 0, int(buf.spec().height * scale)))
    out_img = scratch / img_path.name
    assert resized.write(str(out_img)), f"downscale failed for {img_path}"
    return match.group(0).replace(src, str(out_img))

html_body = re.sub(r'<img src="([^"]+)"', shrink, html_body)
h2_break_css = "h2 { page-break-before: always; }"
html = f"<html><head><meta charset='utf-8'><style>{css_path.read_text()}\n{h2_break_css}</style></head><body>{html_body}</body></html>"
weasyprint.HTML(string=html, base_url=str(summary_md.parent)).write_pdf(str(out_pdf))
pages = subprocess.run(["/usr/bin/pdfinfo", str(out_pdf)], capture_output=True, text=True)
page_count = next((line.split()[-1] for line in pages.stdout.splitlines() if line.startswith("Pages:")), "?")
print(f"review pdf written to {out_pdf} ({out_pdf.stat().st_size / 1024:.0f} KB, {page_count} pages, dark theme per the project document standard, images over {max_img_w}px downscaled for review)")
