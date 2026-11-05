#!/usr/bin/env python
"""Download the glass-validation lane sources (D-apmc5-435) into an attempt, match every text fact in the document's own text, and render every figure page whose printed labels the lane transcribes."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))

from dtlib import damage_sources as ds  # noqa: E402

DPI = int(os.environ.get("DT_GLASS_FIGURE_DPI", "110"))  # render resolution of a figure page, enough to read its printed labels
CONTEXT = int(os.environ.get("DT_GLASS_QUOTE_CONTEXT", "160"))  # characters of source text kept on each side of a matched fact


def atomic_csv(df, path):
    tmp = path.with_suffix(path.suffix + ".part")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--lane", default=str(PACKAGE / "config/damage/sources_glass_validation_v1.yaml"))
    parser.add_argument("--cache-manifest", help="manifest.csv of an earlier attempt whose copies are reused when their sha256 still matches")
    args = parser.parse_args()
    started = time.perf_counter()
    lane = yaml.safe_load(Path(args.lane).read_text())
    out = Path(args.attempt) / "outputs"
    raw, figs = out / "raw", out / "figures"
    cache = pd.read_csv(args.cache_manifest) if args.cache_manifest else None
    print(f"[glass sources] lane={args.lane} sources={len(lane['sources'])} attempt={args.attempt} dpi={DPI} cache={args.cache_manifest}", flush=True)
    manifest, facts, figures = [], [], []
    for src in lane["sources"]:
        row = ds.fetch_or_reuse(src["url"], raw / f"{src['id']}.pdf", cache)
        pages = ds.pdf_pages(Path(row["path"]))
        manifest.append({"id": src["id"], **row, "pages": len(pages), "citation": src["citation"]})
        for f in src["facts"]:
            hit = ds.find_fact(pages, f["pattern"], src.get("ocr_fixes"), CONTEXT)
            facts.append({"source": src["id"], "fact": f["id"], "page": hit["page"], "groups": json.dumps(hit["groups"]), "unit": f["unit"], "meaning": f["meaning"],
                          "snippet": hit["snippet"], "pattern": f["pattern"], "sha256": row["sha256"]})
            print(f"[glass sources] {src['id']} fact {f['id']} page {hit['page']} groups={hit['groups']}", flush=True)
        for g in src.get("figures", []):
            png = ds.render_page(Path(row["path"]), g["page"], figs / f"{src['id']}_p{g['page']}.png", DPI)
            figures.append({"source": src["id"], "figure": g["id"], "page": g["page"], "png": str(png), "png_sha256": ds.sha256_file(png), "dpi": DPI,
                            "labels": json.dumps(g["labels"], ensure_ascii=False), "values": json.dumps(g["values"]), "route": "figure_label", "pdf_sha256": row["sha256"]})
            print(f"[glass sources] {src['id']} figure {g['id']} page {g['page']} png={png.name} sha256={figures[-1]['png_sha256'][:12]} labels={g['labels']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(pd.DataFrame(manifest), out / "manifest.csv")
    atomic_csv(pd.DataFrame(facts), out / "facts.csv")
    atomic_csv(pd.DataFrame(figures), out / "figures.csv")
    record = {"decision": lane["decision"], "lane": args.lane, "lane_sha256": ds.sha256_file(Path(args.lane)), "sources": manifest, "facts": len(facts), "figures": len(figures),
              "findings": {s["id"]: s.get("findings", []) for s in lane["sources"]}, "elapsed_s": round(time.perf_counter() - started, 1)}
    tmp = out / "sources.json.part"
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str))
    tmp.replace(out / "sources.json")
    print(f"[glass sources done] sources={len(manifest)} facts={len(facts)} figures={len(figures)} out={out} elapsed={record['elapsed_s']} s", flush=True)


if __name__ == "__main__":
    main()
