#!/usr/bin/env python3
"""Make the notebook HTML export fully offline: inline the vendored require.js and strip the MathJax CDN loader (no math in the notebook), then assert zero external script references remain."""
import re
import sys
from pathlib import Path

html_path = Path(sys.argv[1])
vendor_dir = Path(__file__).parent
html = html_path.read_text()
require_js = (vendor_dir / "require.min.js").read_text()
html, n_req = re.subn(r'<script src="https://cdnjs\.cloudflare\.com/ajax/libs/require\.js/[^"]+"></script>', "<script>" + require_js.replace("\\", "\\\\") + "</script>", html, count=1)
html, n_mj = re.subn(r'<script[^>]*src="https://cdnjs\.cloudflare\.com/ajax/libs/mathjax/[^"]*"[^>]*>\s*</script>', "<!-- MathJax CDN loader removed for offline export; the notebook contains no math -->", html)
external = re.findall(r'<script[^>]*src="(https?://[^"]+)"', html)
if external:
    raise SystemExit(f"offline export failed, external scripts remain: {external}")
html_path.write_text(html)
print(f"offline export ok: require.js inlined ({n_req}), mathjax loaders removed ({n_mj}), zero external script references in {html_path.name}")
