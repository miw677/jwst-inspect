#!/usr/bin/env python3
"""Convert the notebook's HTML export to a thin-margin PDF through headless Chrome.

A4 at 8mm because this document is read on a screen and printed rarely: the figures are wide, the dataframes
are wider, and every millimetre of margin is a millimetre a table has to give up before Chrome starts scaling
it down. The three places that set the page have to agree, and did not before: the `@page` rule the stylesheet
declares, the margin dictionary the print call passes, and the container padding the notebook's own CSS
applies inside both. Chrome honours `prefer_css_page_size`, so a mismatch there is silently resolved in favour
of the stylesheet and the passed margins read as if they did nothing.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGE_FORMAT = "A4"
PAGE_MARGIN = "8mm"

# Thin margins + prevent common truncation of wide tables/plots in print. The @page rule below is what Chrome
# actually applies, so PAGE_FORMAT and PAGE_MARGIN are asserted against it at import rather than trusted.
PRINT_CSS = """
@page {
  size: A4;
  margin: 8mm;
}
html, body {
  margin: 0 !important;
  padding: 0 !important;
  width: 100% !important;
  max-width: 100% !important;
  overflow: visible !important;
  background: white !important;
}
#notebook-container, .container, .jp-Notebook, body > div {
  width: 100% !important;
  max-width: 100% !important;
  margin: 0 !important;
  padding: 2mm !important;
  box-sizing: border-box !important;
  overflow: visible !important;
}
div.input, div.output, div.output_wrapper, div.output_area,
.jp-Cell, .jp-OutputArea, .jp-OutputArea-output,
.rendered_html, .output_html, .output_png, .output_jpeg, .output_svg {
  overflow: visible !important;
  max-width: 100% !important;
}
img, svg, canvas, .output_png img, .output_jpeg img, .jp-OutputArea-output img {
  max-width: 100% !important;
  height: auto !important;
  page-break-inside: avoid;
  break-inside: avoid;
}
table {
  width: auto !important;
  max-width: 100% !important;
  table-layout: auto !important;
  font-size: 8.5pt !important;
  word-wrap: break-word !important;
  overflow-wrap: anywhere !important;
}
pre, code, .highlight, .jp-OutputArea-output pre {
  white-space: pre-wrap !important;
  word-wrap: break-word !important;
  overflow-wrap: anywhere !important;
  overflow: visible !important;
  max-width: 100% !important;
  font-size: 8pt !important;
}
.dataframe {
  display: block !important;
  overflow-x: visible !important;
  max-width: 100% !important;
  font-size: 8pt !important;
}
#MathJax_Message, .MathJax_Message, #notebook-container > .end_space,
#header, #menubar, #header-container, .navbar, #ipython_notebook {
  display: none !important;
}
"""

assert f"size: {PAGE_FORMAT};" in PRINT_CSS and f"margin: {PAGE_MARGIN};" in PRINT_CSS, \
    "the @page rule and the page constants disagree; Chrome would follow the stylesheet and the passed margins would read as a no-op"


def inject_print_css(html_path: Path, out_path: Path) -> None:
    html = html_path.read_text(encoding="utf-8", errors="replace")
    style = f"<style id='pdf-print-overrides'>\n{PRINT_CSS}\n</style>\n"
    if "</head>" in html:
        html = html.replace("</head>", style + "</head>", 1)
    else:
        html = style + html
    out_path.write_text(html, encoding="utf-8")


def html_to_pdf(html_path: Path, pdf_path: Path) -> None:
    uri = html_path.resolve().as_uri()
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path="/usr/bin/google-chrome-stable",
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        page = browser.new_page()
        # Wide viewport reduces horizontal clipping before print layout.
        page.set_viewport_size({"width": 1600, "height": 1200})
        page.goto(uri, wait_until="networkidle", timeout=300_000)
        page.emulate_media(media="print")
        page.evaluate(
            """() => {
              const hide = (sel) => document.querySelectorAll(sel).forEach(el => el.style.display = 'none');
              hide('#MathJax_Message, .MathJax_Message, #header, #menubar, #header-container');
              // Prefer settled typesetting; do not block forever if MathJax is absent.
              if (window.MathJax && MathJax.Hub) {
                return new Promise((resolve) => {
                  MathJax.Hub.Queue(() => resolve());
                  setTimeout(resolve, 5000);
                });
              }
            }"""
        )
        page.pdf(
            path=str(pdf_path),
            format=PAGE_FORMAT,
            print_background=True,
            prefer_css_page_size=True,
            margin={side: PAGE_MARGIN for side in ("top", "right", "bottom", "left")},
            scale=0.85,
        )
        browser.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("html", type=Path)
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()

    # The stylesheet-injected copy goes to a scratch directory rather than beside its source. Written beside it,
    # this intermediate lands inside the run tree, where every file needs a provenance record and packaging fails
    # the registry coverage gate on it. The export embeds its images, so nothing here resolves relative to the
    # original directory.
    with tempfile.TemporaryDirectory(prefix="notebook_pdf_") as scratch:
        prepared = Path(scratch) / (args.html.stem + "_print.html")
        print(f"Injecting print CSS ({PAGE_FORMAT}, {PAGE_MARGIN} margins) -> {prepared}")
        inject_print_css(args.html, prepared)
        print(f"Rendering PDF -> {args.pdf}")
        html_to_pdf(prepared, args.pdf)
    print(f"Done. PDF size: {args.pdf.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
