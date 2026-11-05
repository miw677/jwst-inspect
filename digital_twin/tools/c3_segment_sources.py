#!/usr/bin/env python3
"""Fetch and quote the public sources on JWST primary segment structure and on the cause of the 2022 May C3 segment-scale change, through dtlib.damage_sources (URL, retrieved-at, sha256, page, exact quote)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtlib import damage_sources as ds  # noqa: E402  fetch, page text and fact matching

NTRS = "https://ntrs.nasa.gov/api/citations"
REFS = [
    {"id": "menzel_2023", "url": f"{NTRS}/20230009106/downloads/Design%20of%20JWST%20Final%20in%20Publication.pdf",
     "citation": "Menzel, M. et al. (2023), The Design, Verification, and Performance of the James Webb Space Telescope, PASP 135, 058002, NTRS 20230009106"},
    {"id": "mcelwain_2023", "url": "https://arxiv.org/pdf/2301.01779",
     "citation": "McElwain, M. W., Feinberg, L. D., Perrin, M. D. et al. (2023), The JWST Mission: Optical Telescope Element Design, Development, and Performance, PASP 135, 058001, arXiv 2301.01779"},
    {"id": "rigby_2023", "url": "https://arxiv.org/pdf/2207.05632",
     "citation": "Rigby, J. et al. (2023), The Science Performance of JWST as Characterized in Commissioning, PASP 135, 048001, arXiv 2207.05632"},
    {"id": "cohen_2015", "url": f"{NTRS}/20150019873/downloads/20150019873.pdf",
     "citation": "Cohen, L. M., NASA James Webb Space Telescope Engineering of the Primary Mirror Segment Assemblies (PMSA) and the Primary Mirror Backplane Support Structure (PMBSS), NTRS 20150019873"},
    {"id": "stahl_2007", "url": f"{NTRS}/20070038371/downloads/20070038371.pdf",
     "citation": "JWST Mirror Technology Development Results, NTRS 20070038371"},
    {"id": "stahl_2010", "url": f"{NTRS}/20100035687/downloads/20100035687.pdf",
     "citation": "Stahl, H. P., JWST Primary Mirror Technology Development, NTRS 20100035687"},
    {"id": "melendez_2026", "url": f"{NTRS}/20260007759/downloads/Melendez%20HWO%20Micrometeoroids.pdf",
     "citation": "Melendez et al., Impact of Micrometeoroids on Habitable Worlds Observatory Contrast Stability, NTRS 20260007759"},
    {"id": "smith_aaac", "url": "https://nsf-gov-resources.nsf.gov/attachments/305471/public/5_James_Webb_Space_Telescope_Eric_Smith.pdf",
     "citation": "Smith, E., Webb Technologies and Challenges, presentation to the Astronomy and Astrophysics Advisory Committee (NSF attachment 305471)"},
    {"id": "moorhead_2023", "url": f"{NTRS}/20230008990/downloads/ACM_slides_no3rdparty.pdf",
     "citation": "Moorhead, A., Cooke, W., Pitman, J., Bowers, C., Ryden, G., Telfer, R., The Meteoroid Environment Encountered By the James Webb Space Telescope, NTRS 20230008990"},
    {"id": "jdox_maz", "url": "https://jwst-docs.stsci.edu/jwst-observatory-characteristics/jwst-target-viewing-constraints/jwst-micrometeoroid-avoidance-zone", "kind": "html",
     "citation": "JWST User Documentation, JWST Micrometeoroid Avoidance Zone"},
]
# key -> regex without capture groups, so its whole match is the exact quote on the page; \S* spans PDF ligature glyphs
QUOTES: dict[str, list[tuple[str, str]]] = {
    "menzel_2023": [
        ("prior_event", r"resulted in signi\S*cantly higher WFE to PMSA segment C3, a segment that had already experienced a previous micrometeor event"),
        ("cause_whiffletree", r"The team found the most likely cause of the 2022 May 22 event involved a micrometeor with su\S*ciently high energy to penetrate the Be PMSA and strike the whi\S*etree support structure behind it\. "
                              r"The resulting structural distortion of this whi\S*e tree and its resulting load into the PMSA produced a larger than anticipated WFE"),
    ],
    "mcelwain_2023": [
        ("sensitive_area", r"preliminary models suggest this was a higher than average energy impact on a sensitive area of C3"),
        ("next_to_strut", r"The large C3 segment event, which had the largest wavefront e\S*ect, can be seen next to the secondary mirror support strut \(bottom right\)"),
        ("flat_to_flat", r"Each of the 18 primary mirror segments are 1\.32 m \(flat-to-flat\) separated by 7 mm gaps"),
        ("honeycomb", r"weighted by removing over 92% of the material in a honeycomb shape by Axsys Technologies"),
        ("hexapod_roc", r"Active control of primary mirror segment position was achieved using actuators mounted in a hexapod arrangement, plus a center actuator for active control of radius of curvature"),
    ],
    "rigby_2023": [
        ("c3_wfe", r"The impact raised the wave front error of segment C3 from 56 to 280 nm rms\. Mirror commanding to adjust segment position and curvature reduced this error to 178 nm rms"),
        ("uncorrectable_figure", r"which caused signi\S*cant uncorrectable change in the overall \S*gure of that segment"),
    ],
    "cohen_2015": [
        ("o30_pel", r"Relatively Low Precision Elastic Limit \(PEL\) \(~21MPa , so we limited the stress to approx 14Mpa\)"),
        ("mount_materials", r"S-200 Beryllium .{1,3}Whi\S*es.{1,6}Delta Frame.{1,6}Strong Back Struts.{1,6}Much Stronger Than O-30 & Higher PEL.{1,6}Titanium Flexures between the Substrate & the Whi\S*es"),
        ("pockets_facesheet", r"The optimum number of pockets was a trade-o\S* between machining capability & machining time, RoC uniformity, and stress due to launch loads\. "
                              r"The thickness of the face sheet was also optimized for these e\S*ects as well as e\S*ects of polishing \(the so-called .print thru. e\S*ect\)"),
        ("area", r"surface \S*gure was < 25nm RMS over the 1\.5m \(point to point\), 1\.5m2 surface area"),
    ],
    "stahl_2007": [("quilting", r"This shape change consisted of a low-order mount induced error and a high-order quilting error associated with the substrate rib structure")],
    "stahl_2010": [
        ("design_table", r"Number of pockets Substrate thickness .{0,120}?1\.4 m 864 60 mm 180 Hz 10\.4 kg/m2 19\.1 kg/m2 22 nm-rms 1\.52 m 600 59 mm 260 Hz 13\.8 kg/m ?2"),
        ("components", r"6X Strongback Struts 6X Actuators Delta Frame 3X Whi\S*es M ?irror Substrate 16X Mirror Flexures"),
    ],
    "smith_aaac": [
        ("fe_model", r"Team performed 3D hydrodynamics impact and \S*nite element modeling of cryogenic mirror using the statistically likely energy"),
        ("sensitive_part", r"Best explanation is the C3 micro-meteoroid was a higher energy particle \(statistically unlikely\) and hit a particularly sensitive part of the mirror and structure"),
    ],
    "moorhead_2023": [
        ("heading", r"What about that big June 2022 impact\?"),
        ("energy_estimate", r"We estimate it at 20 J but the 95% con\S*dence interval ranges from 3 J to 340 J"),
        ("hydrocode_energy", r"Hydrocode simulations of the impact suggest an energy around 7 J"),
    ],
    "jdox_maz": [("local_deviations", r"Local deviations in wavefront on segment C3 can be seen, but the overall impact on the achieved wavefront error was minimal")],
    "melendez_2026": [("telfer_report", r"OTE Science Performance Memo 8: Characterizing the E\S*ects of Micrometeoroid Impacts on the James Webb Space Telescope Optics")],
}
RENDER = {"stahl_2010": [41, 64]}  # pages whose tables and labelled drawing are checked by eye against the text layer
RENDER_DPI = int(os.environ.get("DT_C3SRC_RENDER_DPI", "110"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-manifest", type=Path, action="append", default=[], help="prior manifest.csv whose downloads are reused when their sha256 still verifies")
    ap.add_argument("--dump-text", action="store_true", help="write each source's normalised page text for reading")
    args = ap.parse_args()
    out = args.out
    (out / "raw").mkdir(parents=True, exist_ok=True)
    cache = pd.concat([pd.read_csv(p) for p in args.cache_manifest], ignore_index=True) if args.cache_manifest else None
    print(f"[c3 sources] out={out} refs={len(REFS)} cache manifests={[str(p) for p in args.cache_manifest]} at {ds.utc_now()}", flush=True)
    rows, quotes = [], []
    for ref in REFS:
        kind = ref.get("kind", "pdf")
        row = {"id": ref["id"], "citation": ref["citation"], **ds.fetch_or_reuse(ref["url"], out / "raw" / f"{ref['id']}.{kind}", cache)}
        rows.append(row)
        pages = ds.document_pages(Path(row["path"]), kind)
        print(f"[c3 sources] {ref['id']} pages={len(pages)} bytes={row['bytes']} sha256={row['sha256'][:12]} cache={row['cache']}", flush=True)
        if args.dump_text:
            (out / "text").mkdir(exist_ok=True)
            (out / "text" / f"{ref['id']}.txt").write_text("\n\f\n".join(f"[page {i}] " + ds.normalise(p) for i, p in enumerate(pages, start=1)))
        for key, pattern in QUOTES.get(ref["id"], []):
            fact = ds.find_fact(pages, pattern)
            quotes.append({"id": ref["id"], "key": key, "page": fact["page"], "quote": fact["groups"][0],
                           "snippet": fact["snippet"], "url": row["url"], "sha256": row["sha256"], "retrieved_at_utc": row["retrieved_at_utc"]})
            print(f"[c3 sources] {ref['id']}.{key} page {fact['page']}: {quotes[-1]['quote'][:160]}", flush=True)
        for page in RENDER.get(ref["id"], []):
            png = ds.render_page(Path(row["path"]), page, out / "pages" / f"{ref['id']}_p{page}.png", RENDER_DPI)
            # a render keeps the source URL out of the url column so a later cache lookup never mistakes it for the download
            rows.append({"id": f"{ref['id']}_p{page}_render", "citation": f"{ref['citation']}, page {page} rendered at {RENDER_DPI} dpi", "url": None, "derived_from_url": row["url"], "path": str(png),
                         "bytes": png.stat().st_size, "sha256": ds.sha256_file(png), "retrieved_at_utc": row["retrieved_at_utc"], "cache": "derived", "cached_from": row["path"]})
            print(f"[c3 sources] rendered {ref['id']} page {page} to {png} sha256={rows[-1]['sha256'][:12]}", flush=True)
    pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
    pd.DataFrame(quotes, columns=["id", "key", "page", "quote", "snippet", "url", "sha256", "retrieved_at_utc"]).to_csv(out / "quotes.csv", index=False)
    print(f"[c3 sources] wrote {out / 'manifest.csv'} ({len(rows)} sources) and {out / 'quotes.csv'} ({len(quotes)} quotes)", flush=True)


if __name__ == "__main__":
    main()
