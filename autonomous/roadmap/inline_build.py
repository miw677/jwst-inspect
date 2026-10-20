#!/usr/bin/env python3
"""Fold a Vite build into one HTML file: CSS and JS inline, the three data files seeded, so it opens from disk.
When the same file is served over HTTP the page still fetches data/*.json on its timers. Usage: inline_build.py <dist> <out.html>"""
import json, re, sys
from pathlib import Path
dist, out = Path(sys.argv[1]), Path(sys.argv[2])
html = (dist / "index.html").read_text()
for m in re.finditer(r'<link rel="stylesheet"[^>]*href="\./(assets/[^"]+\.css)"[^>]*>', html):
    html = html.replace(m.group(0), "<style>" + (dist / m.group(1)).read_text() + "</style>")
for m in re.finditer(r'<script type="module"[^>]*src="\./(assets/[^"]+\.js)"[^>]*></script>', html):
    js = (dist / m.group(1)).read_text().replace("</script", "<\\/script")
    html = html.replace(m.group(0), '<script type="module">' + js + "</script>")
seed = {f"data/{n}": json.loads((dist / "data" / n).read_text()) for n in ("roadmap.json", "scores.json", "live.json")}
seed_js = "<script>window.__SEED__=" + json.dumps(seed).replace("</script", "<\\/script") + ";</script>"
html = html.replace("<div id=\"root\"></div>", seed_js + "<div id=\"root\"></div>")
out.write_text(html); print(f"wrote {out} ({out.stat().st_size:,} bytes)")
