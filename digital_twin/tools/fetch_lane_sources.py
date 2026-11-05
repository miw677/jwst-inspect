#!/usr/bin/env python
"""Fetch a lane source catalog into an attempt with dtlib.damage_sources: every document with its URL, retrieved-at UTC, sha256 and bytes, every fact with its page and quote, and every catalogued gap."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtlib import damage_sources as ds  # noqa: E402


def crossref_pages(path):
    """Abstract and title of a Crossref work record as one page of text."""
    import re
    m = json.loads(Path(path).read_text())["message"]
    text = " ".join([" ".join(m.get("title") or []), m.get("abstract") or ""])
    return [re.sub(r"<[^>]+>", " ", text)]


def openalex_pages(path):
    """Title and abstract of an OpenAlex work record, the abstract rebuilt from its inverted word index, as one page of text."""
    m = json.loads(Path(path).read_text())
    words = sorted((pos, word) for word, positions in (m.get("abstract_inverted_index") or {}).items() for pos in positions)
    return [" ".join([m.get("title") or "", " ".join(word for _, word in words)])]


PAGES = {"crossref": crossref_pages, "openalex": openalex_pages}


def main():
    """Fetch or reuse every source, extract every fact, and write the manifest, facts and gaps tables atomically."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--cache-manifest", help="prior source_manifest.csv whose downloads are reused when their sha256 still matches")
    args = parser.parse_args()
    catalog = yaml.safe_load(Path(args.catalog).read_text())
    out = Path(args.attempt) / "outputs/sources"
    (out / "raw").mkdir(parents=True, exist_ok=True)
    cache = pd.read_csv(args.cache_manifest) if args.cache_manifest else None
    print(f"[lane sources] catalog={args.catalog} sources={len(catalog['sources'])} attempt={args.attempt} cache={args.cache_manifest}", flush=True)
    manifest, facts = [], []
    for src in catalog["sources"]:
        suffix = {"pdf": ".pdf", "html": ".html", "crossref": ".json", "openalex": ".json"}[src["kind"]]
        row = ds.fetch_or_reuse(src["url"], out / "raw" / f"{src['id']}{suffix}", cache)
        manifest.append({"source_id": src["id"], **row})
        pages = PAGES[src["kind"]](row["path"]) if src["kind"] in PAGES else ds.document_pages(Path(row["path"]), src["kind"])
        print(f"[lane sources] {src['id']} pages={len(pages)} facts={len(src.get('facts', []))}", flush=True)
        for f in src.get("facts", []):
            hit = ds.find_fact(pages, f["pattern"], src.get("fixes"))
            facts.append({"source_id": src["id"], "fact": f["id"], "values": json.dumps(hit["groups"]), "unit": f["unit"], "page": hit["page"], "meaning": f["meaning"], "snippet": hit["snippet"]})
            print(f"[lane sources] fact {src['id']}.{f['id']} = {hit['groups']} page {hit['page']}", flush=True)
    for name, rows in (("source_manifest", manifest), ("facts", facts), ("gaps", catalog.get("gaps", []))):
        tmp = out / f"{name}.csv.part"
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(out / f"{name}.csv")
    print(f"[lane sources] wrote {len(manifest)} sources, {len(facts)} facts, {len(catalog.get('gaps', []))} gaps under {out}", flush=True)


if __name__ == "__main__":
    main()
