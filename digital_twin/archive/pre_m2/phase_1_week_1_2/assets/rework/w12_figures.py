#!/usr/bin/env python3
"""W12: figures and reports to publication grade.

One style module owns typography, palette and layout; every plot-type figure ships a vector companion and a
caption that names the deciding metric, its bar and its sample count; the eight named figure defects are fixed at
their sites; the telemetry phase labels are keyed to the sections they actually open (and the section numbering
they drifted against is repaired, with the contents list regenerated from the headings); the review PDF opens on
the state matrix and the open rows; and outputs/media carries a scientific media set in every run mode instead of
only in the presentation lane.
"""

# --------------------------------------------------------------------------------------------- knobs

FIG_KNOBS_OLD = '''FIG_DPI = knob("FIG_DPI", 150, int)
FIG_W_WIDE = knob("FIG_W_WIDE", 16.0, float)
FIG_W_MED = knob("FIG_W_MED", 13.0, float)
FIG_H_STD = knob("FIG_H_STD", 4.5, float)
FONT_SMALL = knob("FONT_SMALL", 7, int)
FONT_MED = knob("FONT_MED", 9, int)
'''

FIG_KNOBS_NEW = '''FIG_DPI = knob("FIG_DPI", 220, int, units="dots per inch",
               source_note="raster resolution for image plates and for the preview companion of a plot. 150 dpi at these figure widths lands under 120 dots per printed inch, below what a page review can read; the raster is now the preview and the vector beside it is the record")
FIG_MAX_MPIX = knob("FIG_MAX_MPIX", 3.0, float, units="megapixels",
                    source_note="ceiling on any figure's raster, enforced by lowering that figure's dots per inch rather than by cropping it. provenance_graph.png shipped at 5.38 megapixels, which is a screenshot of a line drawing; the drawing itself now ships as vector")
FIG_BASE_PT = knob("FIG_BASE_PT", 11, int, units="points",
                   source_note="base type size every other size in the style is derived from. The previous figures set 7 and 9 point text by hand, which the review could not read at figure width")
FIG_PALETTE = knob("FIG_PALETTE", "#76b900,#1f78b4,#d55e00,#7b4fa8,#e69f00,#0f9b8e,#8c564b,#cc79a7,#7f7f7f",
                   source_note="NVIDIA green first for the subject series, then an Okabe-Ito-derived set chosen so adjacent series stay distinguishable in greyscale printing and under the common colour vision deficiencies")
FIG_VECTOR_KINDS = knob("FIG_VECTOR_KINDS", "plot,table",
                        source_note="figure kinds that must ship a vector companion. Plates are rendered pixels and are raster by nature, which the kind records rather than leaving to a reader to infer")
FIG_W_WIDE = knob("FIG_W_WIDE", 16.0, float)
FIG_W_MED = knob("FIG_W_MED", 13.0, float)
FIG_H_STD = knob("FIG_H_STD", 4.8, float)
FONT_SMALL = knob("FONT_SMALL", 9, int, units="points", source_note="the smallest type any figure may use, for dense tick and tile labels; below 9 point the review could not read the texture gallery or the baseline frames")
FONT_MED = knob("FONT_MED", 11, int, units="points", source_note="panel title and axis label size, matched to FIG_BASE_PT so a figure that sets it explicitly agrees with the style rather than fighting it")
'''

REVIEW_FIGS_OLD = '''REVIEW_VECTOR_FIGS = knob("REVIEW_VECTOR_FIGS", "scale_residuals.png,instance_visibility.png,render_latency_waterfall.png,persistent_render_sweep.png,registry_coverage.png,taxonomy_evidence.png,class_targeted_views.png", source_note="figures that also export SVG so the review PDF embeds vector plots")'''

REVIEW_FIGS_NEW = '''REVIEW_REQUIRED_FIGS = knob("REVIEW_REQUIRED_FIGS",
                            "state_matrix.png,persistent_render_sweep.png,spp_quality_study.png,render_latency_waterfall.png,"
                            "render_baseline_frames.png,scale_residuals.png,class_targeted_views.png,sensor_mosaic.png,"
                            "material_plates.png,physics_dynamics.png,lighting_model.png,exposure_calibration.png,"
                            "brdf_attribution.png,backend_dispatch.png,provenance_graph.png,registry_coverage.png,compute_usage_timeseries.png",
                            source_note="the figure set the review report must embed, checked against what the run actually wrote rather than trusted. Vector kinds are embedded as their SVG companion, so the PDF carries text and lines instead of resampled pixels; the previous knob listed 7 of 23 figures for vector export and nothing checked that the report used them")
MEDIA_FLIPBOOK_W = knob("MEDIA_FLIPBOOK_W", 1600, int, units="px", source_note="width of the validation flipbook frames; every source render is letterboxed into one canvas so the encoder receives a single frame size")
MEDIA_FLIPBOOK_H = knob("MEDIA_FLIPBOOK_H", 900, int, units="px")
MEDIA_FPS = knob("MEDIA_FPS", 2, int, units="frames per second", source_note="the flipbook is evidence, not motion: two frames a second is slow enough to read each label and short enough to page through")
MEDIA_CRF = knob("MEDIA_CRF", 20, int, source_note="x264 quality for the flipbook; the turntables keep their own TURNTABLE_CRF")
MEDIA_MIN_FRAMES = knob("MEDIA_MIN_FRAMES", 6, int, units="frames", source_note="floor on the flipbook: below this the media set is not evidence of the capture lane and the media bar fails rather than reporting an empty directory as success")'''

RELEASE_STATES_OLD = '''                               "kit_clean_start=kit_clean_start_pass;"'''
RELEASE_STATES_NEW = '''                               "kit_clean_start=kit_clean_start_pass;"
                               "figure_publication=figure_publication_pass;"
                               "media_delivery=media_delivery_pass;"'''


def _knobs(nb):
    nb.sub(FIG_KNOBS_OLD, FIG_KNOBS_NEW)
    nb.sub(REVIEW_FIGS_OLD, REVIEW_FIGS_NEW)
    nb.sub(RELEASE_STATES_OLD, RELEASE_STATES_NEW)


# --------------------------------------------------------------------------------------------- style module

STYLE_MD = '''<a id="sec5-1-1"></a>
### 5.1.1 Publication Figure Style

Twenty-three figures each set their own type sizes, colours and layout, which is how the review found seven-point
titles, a 5.38-megapixel raster of a line drawing, two charts whose labels collide, and vector companions for 7 of
23 figures. The style is declared once here and applied to every figure through `plt.rcParams`: type derived from a
single base size, a palette that stays separable in greyscale and under the common colour vision deficiencies,
constrained layout instead of a per-figure `tight_layout` call, and text that stays text in the vector export.

`save_fig` in section 5.2 is the only writer, and it takes three caption fields no figure here can omit: what the
figure decides, the bar that decision is measured against, and how many samples are behind it. They travel into the
figure's sidecar, into `outputs/reports/figure_ledger.csv`, and into the review report's caption for that figure, so
a caption cannot drift from the figure it describes. The kind (`plot`, `plate` or `table`) decides the export: plots
and tables ship a vector companion because a reader zooms into them, plates stay raster because rendered pixels are
what the evidence is.
'''

STYLE_CELL = '''# The style is data rather than a call sequence, and it is hashed: every figure sidecar carries the hash of the
# style that produced it, so a figure made under a different style is identifiable as such instead of merely
# looking different. Constrained layout replaces the per-figure tight_layout calls the previous revision sprinkled
# around; it is the layout engine that understands suptitles, figure legends and colourbars, which is what the
# sensor mosaic's internal whitespace and the provenance graph's clipped legend were.
PALETTE = [c.strip() for c in FIG_PALETTE.split(",") if c.strip()]
assert len(PALETTE) >= 8 and all(re.fullmatch(r"#[0-9a-fA-F]{6}", c) for c in PALETTE), \\
    f"FIG_PALETTE must be at least 8 six-digit hex colours so a chart with eight series never reuses one; got {PALETTE}"
FIGURE_STYLE = {
    "figure.dpi": 110, "savefig.dpi": FIG_DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.03,
    "figure.constrained_layout.hspace": 0.03, "figure.constrained_layout.wspace": 0.03,
    "font.size": FIG_BASE_PT, "axes.titlesize": FIG_BASE_PT, "axes.labelsize": FIG_BASE_PT,
    "xtick.labelsize": FIG_BASE_PT - 1, "ytick.labelsize": FIG_BASE_PT - 1,
    "legend.fontsize": FIG_BASE_PT - 1, "figure.titlesize": FIG_BASE_PT + 2,
    "axes.prop_cycle": plt.cycler(color=PALETTE), "axes.grid": True, "axes.axisbelow": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 1.5, "lines.markersize": 5.0,
    "svg.fonttype": "none", "pdf.fonttype": 42, "figure.max_open_warning": 0,
}
plt.rcParams.update(FIGURE_STYLE)
FIGURE_STYLE_SHA = hashlib.sha256(json.dumps({k: str(v) for k, v in FIGURE_STYLE.items()}, sort_keys=True).encode()).hexdigest()
FIGURE_KINDS = {
    "plot": "measured numbers drawn as lines, bars or points; vector, because a reader zooms into it",
    "plate": "rendered or decoded pixels; raster, because the pixels are the evidence",
    "table": "typeset numbers; vector, because it is text",
}
FIGURE_VECTOR_KINDS = [k.strip() for k in FIG_VECTOR_KINDS.split(",") if k.strip()]
assert set(FIGURE_VECTOR_KINDS) <= set(FIGURE_KINDS), f"FIG_VECTOR_KINDS names kinds that do not exist: {sorted(set(FIGURE_VECTOR_KINDS) - set(FIGURE_KINDS))}"
REVIEW_REQUIRED_FIG_LIST = [f.strip() for f in REVIEW_REQUIRED_FIGS.split(",") if f.strip()]
FIGURE_LEDGER = []

def figure_row(name):
    """The ledger row for one saved figure, or an assertion naming what was saved instead."""
    row = next((r for r in FIGURE_LEDGER if r["figure"] == name), None)
    assert row is not None, f"no figure named {name} has been saved; this run wrote {sorted(r['figure'] for r in FIGURE_LEDGER)}"
    return row

def figure_caption(name, prefix="Figure"):
    """One caption line for a saved figure, carrying the deciding metric, the bar and the sample count it was saved with."""
    row = figure_row(name)
    return (f"{prefix}: {row['decides']} Deciding metric against {row['bar']}; {row['samples']}. "
            f"Sidecar `outputs/figures/{name}.sidecar.json`, style {row['style_sha']}.")

def figure_ref(name):
    """The markdown image reference a report should embed: the vector companion when the figure carries one."""
    row = figure_row(name)
    return f"![{row['figure'].removesuffix('.png').replace('_', ' ')}](../figures/{row['vector'] or row['figure']})"

def figure_audit(required=()):
    """Score every figure written so far against the publication bar.

    Four things are checked per figure and none of them is a matter of taste: a plot or table carries the vector
    companion its kind promises, its raster stays under the megapixel ceiling, its caption fields are all present,
    and it was drawn under this run's style. The required list is checked only where it can be: at the acceptance
    cut four figures do not exist yet, and the close-out re-runs this over the complete set."""
    problems = []
    for row in FIGURE_LEDGER:
        if row["kind"] in FIGURE_VECTOR_KINDS and not (row["vector"] and (DIR_FIGS / row["vector"]).exists()):
            problems.append(f"{row['figure']} is a {row['kind']} figure with no vector companion on disk")
        if row["megapixels"] > FIG_MAX_MPIX + 1e-6:
            problems.append(f"{row['figure']} rasterises to {row['megapixels']:.2f} MPix over the {FIG_MAX_MPIX} ceiling")
        if not (row["decides"] and row["bar"] and row["samples"]):
            problems.append(f"{row['figure']} is missing a caption field: {[k for k in ('decides', 'bar', 'samples') if not row[k]]}")
        if row["style_sha"] != FIGURE_STYLE_SHA[:16]:
            problems.append(f"{row['figure']} was drawn under style {row['style_sha']} rather than this run's {FIGURE_STYLE_SHA[:16]}")
    written = {r["figure"] for r in FIGURE_LEDGER}
    missing = [name for name in required if name not in written]
    return {"figures": len(FIGURE_LEDGER), "vector": sum(1 for r in FIGURE_LEDGER if r["vector"]),
            "raster_only": sorted(r["figure"] for r in FIGURE_LEDGER if not r["vector"]),
            "megapixels_max": round(max((r["megapixels"] for r in FIGURE_LEDGER), default=0.0), 2),
            "style_sha": FIGURE_STYLE_SHA[:16], "problems": problems, "missing_required": missing,
            "state": "figure_publication_pass" if not problems and not missing else "figure_publication_fail",
            "rows": list(FIGURE_LEDGER)}

def md_cell(text, width=110):
    """One markdown table cell: pipes escaped, newlines flattened, long evidence elided rather than breaking the row."""
    flat = " ".join(str(text).split()).replace("|", "\\\\|")
    return flat if len(flat) <= width else flat[:width - 1].rstrip() + "\\u2026"

def md_table(headers, rows, widths=None):
    """One markdown table. The reports typeset their matrices as tables rather than as bullet lists, because a
    reader compares rows and a bullet list makes that a reading exercise."""
    widths = widths or [110] * len(headers)
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(md_cell(value, width) for value, width in zip(row, widths)) + " |" for row in rows]
    return "\\n".join(lines)

print("5.1.1 Publication Figure Style: " + ", ".join(f"{_n}={str(globals()[_n])[:60]}" for _n in ["FIG_BASE_PT", "FIG_DPI", "FIGURE_STYLE_SHA", "FIGURE_VECTOR_KINDS"]) + f" ({len(FIGURE_STYLE)} rcParam(s) applied)")
'''


def _style_cell(nb):
    nb.insert_after("print(\"5.1 Seeds, Logger & Artifact Registry: \"", [("markdown", STYLE_MD), ("code", STYLE_CELL)])


# --------------------------------------------------------------------------------------------- save_fig

SAVE_FIG_OLD = '''def save_fig(fig, name, data=None, sources=()):
    """Save a figure into outputs/figures at the configured DPI with its JSON sidecar and registry row; figures on the review-PDF list also export SVG so the primary artifact carries vector plots."""
    out = DIR_FIGS / name
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    if name in {n.strip() for n in REVIEW_VECTOR_FIGS.split(",")}:
        vector_out = out.with_suffix(".svg")
        fig.savefig(vector_out, bbox_inches="tight")
        record_artifact(vector_out, sources=sources, note="vector companion for the review PDF")
    sidecar = {"figure": name, "run_id": RUN_ID, "created_utc": utc_now(), "dpi": FIG_DPI, "seed": GLOBAL_SEED, "parameter_hash": STABLE_CONFIG_HASH,
               "provenance": {"attempt": globals().get("RUN_ATTEMPT", 1), "step": globals().get("CURRENT_STEP"), "origin": "measured",
                              "restored_steps": sorted(name for name, origin in globals().get("STEP_ORIGIN", {}).items() if origin == "restored")}}
    if data is not None:
        sidecar["data"] = data
    atomic_write_text(out.with_suffix(out.suffix + ".sidecar.json"), json.dumps(sidecar, indent=2, default=str), sources=sources)
    record_artifact(out, sources=sources, note="figure")
    logger.info(f"figure {out} bytes {out.stat().st_size}")
    return out'''

SAVE_FIG_NEW = '''def save_fig(fig, name, data=None, sources=(), kind="plot", decides=None, bar=None, samples=None):
    """Save one figure into outputs/figures with its caption, its sidecar, its registry row, and the vector companion its kind promises.

    Three things a reader needs from every figure are arguments here rather than conventions: what the figure
    decides, the bar that decision is against, and the sample count behind it. A figure that cannot answer them is
    a picture, and the assertion says so at the call site instead of leaving it to review. The kind decides the
    export: `plot` and `table` also write SVG, because the review PDF should carry text and lines rather than
    resampled pixels, and `plate` stays raster because rendered pixels are the evidence. The raster is capped at
    FIG_MAX_MPIX by lowering this figure's dots per inch, which is what makes a 5-megapixel raster of a line
    drawing impossible rather than merely discouraged."""
    assert kind in FIGURE_KINDS, f"figure {name}: kind {kind!r} is not one of {sorted(FIGURE_KINDS)}"
    assert decides and bar and samples, f"figure {name} must state what it decides, the bar, and the sample count; got decides={decides!r} bar={bar!r} samples={samples!r}"
    out = DIR_FIGS / name
    width_in, height_in = (float(v) for v in fig.get_size_inches())
    raster_dpi = max(72, min(int(FIG_DPI), int((FIG_MAX_MPIX * 1e6 / max(width_in * height_in, 1e-6)) ** 0.5)))
    fig.savefig(out, dpi=raster_dpi)
    vector_name = None
    if kind in FIGURE_VECTOR_KINDS:
        vector_out = out.with_suffix(".svg")
        fig.savefig(vector_out)
        vector_name = vector_out.name
        record_artifact(vector_out, sources=sources, note=f"vector companion of a {kind} figure, embedded by the review report")
    caption = {"figure": name, "kind": kind, "decides": str(decides).strip(), "bar": str(bar).strip(), "samples": str(samples).strip(),
               "vector": vector_name, "raster_dpi": raster_dpi, "size_in": [round(width_in, 2), round(height_in, 2)],
               "megapixels": round(width_in * height_in * raster_dpi ** 2 / 1e6, 3), "style_sha": FIGURE_STYLE_SHA[:16]}
    # A resumed step redraws its figures, so the ledger is keyed by name rather than appended to blindly; two rows
    # for one figure would make the publication audit count a figure twice and disagree with the directory.
    FIGURE_LEDGER[:] = [r for r in FIGURE_LEDGER if r["figure"] != name] + [caption]
    sidecar = {"figure": name, "run_id": RUN_ID, "created_utc": utc_now(), "dpi": raster_dpi, "seed": GLOBAL_SEED, "parameter_hash": STABLE_CONFIG_HASH,
               "caption": caption, "style": {"sha256": FIGURE_STYLE_SHA, "base_pt": FIG_BASE_PT, "palette": PALETTE},
               "provenance": {"attempt": globals().get("RUN_ATTEMPT", 1), "step": globals().get("CURRENT_STEP"), "origin": "measured",
                              "restored_steps": sorted(name for name, origin in globals().get("STEP_ORIGIN", {}).items() if origin == "restored")}}
    if data is not None:
        sidecar["data"] = data
    atomic_write_text(out.with_suffix(out.suffix + ".sidecar.json"), json.dumps(sidecar, indent=2, default=str), sources=sources)
    record_artifact(out, sources=sources, note=f"{kind} figure: {caption['decides'][:80]}")
    logger.info(f"figure {out} bytes {out.stat().st_size} kind {kind} {caption['megapixels']:.2f} MPix at {raster_dpi} dpi" + (f" plus {vector_name}" if vector_name else ""))
    return out'''


def _save_fig(nb):
    nb.sub(SAVE_FIG_OLD, SAVE_FIG_NEW)


# --------------------------------------------------------------------------------------------- call sites

def _call_sites(nb):
    """Every figure states its kind and its caption at the site that draws it, and drops its own layout call."""
    # 6.3 corpus overview
    nb.sub('''axes[1].invert_yaxis()
fig.tight_layout()
fig_path = save_fig(fig, "corpus_overview.png")''',
           '''axes[1].invert_yaxis()
fig_path = save_fig(fig, "corpus_overview.png", kind="plot",
                    decides="the relative weight of each input dataset, by bytes on disk and by file count.",
                    bar="none: this is the inventory every later audit is scoped from",
                    samples=f"{len(datasets)} dataset(s), {int(counts.sum())} file(s), {sizes_gb.sum():.1f} GB")''')

    # 7.1.5 converted map gallery and resolution histogram
    nb.sub('''    ax.set_title(f"{name}\\n{img.shape[1]}x{img.shape[0]} {conv_by_src[next(r['src'] for r in conversion_rows if r['dst'] == name)]['target_usd_colorspace']}", fontsize=FONT_SMALL)''',
           '''    ax.set_title(f"{Path(name).stem}\\n{img.shape[1]}x{img.shape[0]}, {conv_by_src[next(r['src'] for r in conversion_rows if r['dst'] == name)]['target_usd_colorspace']}", fontsize=FONT_SMALL + 1)''')
    nb.sub('''fig.tight_layout()
save_fig(fig, "texture_gallery.png", data={"maps": dst_names})''',
           '''save_fig(fig, "texture_gallery.png", data={"maps": dst_names}, kind="plate",
         decides="that every converted map decodes to the pixels it should, at its native resolution and in its authored colour space.",
         bar="native resolution preserved and one target colour space authored per map",
         samples=f"{len(dst_names)} converted map(s)")''')
    nb.sub('''save_fig(fig2, "texture_resolutions.png", data={"widths": res_counts["width"].to_arrow().to_pylist(), "counts": res_counts["maps"].to_arrow().to_pylist()})''',
           '''save_fig(fig2, "texture_resolutions.png", data={"widths": res_counts["width"].to_arrow().to_pylist(), "counts": res_counts["maps"].to_arrow().to_pylist()}, kind="plot",
         decides="the native resolution distribution of the converted set, which is what a downscaling regression would move.",
         bar="no map downscaled: every width is the source's own",
         samples=f"{len(dst_names)} map(s) across {len(res_counts)} distinct width(s)")''')

    # 7.1.6.1 roughness calibration
    nb.edit('save_fig(fig, "roughness_calibration.png"', "fontsize=7, frameon=False", "fontsize=FONT_SMALL, frameon=False", count=3)
    nb.edit('save_fig(fig, "roughness_calibration.png"', "fontsize=6, xytext=(3, -9)", "fontsize=FONT_SMALL - 1, xytext=(3, -9)")
    nb.sub('''fig.tight_layout()
save_fig(fig, "roughness_calibration.png", data=roughness_calibration, sources=[BRDF_PROBE_PATH, SHADING_NETWORK_JSON])''',
           '''save_fig(fig, "roughness_calibration.png", data=roughness_calibration, sources=[BRDF_PROBE_PATH, SHADING_NETWORK_JSON], kind="plot",
         decides="that the recorded Maya Blinn eccentricities convert to microfacet roughness through a matched lobe and the renderer's own measured response, rather than through the identity multiply this replaces.",
         bar=f"fitted response slope {SPECULAR_RESPONSE_SLOPE:.3f} at R2 {SPECULAR_RESPONSE_R2:.4f} against the UsdPreviewSurface square law",
         samples=f"{len(specular_rows)} rendered specular plate(s) over {len(BLINN_ROUGHNESS_FOR_ECCENTRICITY)} recorded eccentricity(ies)")''')

    # 7.3.2 taxonomy evidence
    nb.sub('''fig.tight_layout()
save_fig(fig, "taxonomy_evidence.png", data={"evidence": evidence, "subtrees": len(subtree_df)})''',
           '''save_fig(fig, "taxonomy_evidence.png", data={"evidence": evidence, "subtrees": len(subtree_df)}, kind="plot",
         decides="which model A subtrees carry the hierarchy's weight, and how much prim-name evidence each authored component class has in the delivered asset.",
         bar=f"taxonomy definition completeness floor {LABEL_COVERAGE_FLOOR}; this figure is the evidence behind it, not the score",
         samples=f"{len(subtree_df)} subtree(s), {len(evidence)} authored class(es)")''')

    # 7.4.1 and 7.4.2 measured inputs
    nb.edit('save_fig(fig, "optical_constants_nk.png")', "ax.legend(fontsize=7)", "ax.legend(fontsize=FONT_SMALL)")
    nb.sub('''fig.tight_layout()
save_fig(fig, "optical_constants_nk.png")''',
           '''save_fig(fig, "optical_constants_nk.png", kind="plot",
         decides="that the measured refractive index and extinction of each material cover the band the renderer works in.",
         bar=f"the {NK_BAND_UM[0]}-{NK_BAND_UM[1]} um visible band tabulated for every material this run shades with",
         samples=f"{len(nk_pairs)} material-source pair(s), {len(nk_df)} tabulated wavelength row(s)")''')
    nb.sub('''fig2.tight_layout()
save_fig(fig2, "solar_and_starmap.png", data={"solar_rows": len(solar_df), "starmaps": starmap_rows})''',
           '''save_fig(fig2, "solar_and_starmap.png", data={"solar_rows": len(solar_df), "starmaps": starmap_rows}, kind="plate",
          decides="that the TSIS-1 HSRS solar spectrum and the star-map inventory this run lights with are the measured products they are cited as.",
          bar="none: an input audit, whose numbers the lighting model in 7.4.3 then has to carry",
          samples=f"{len(solar_df)} spectral row(s), {len(starmap_df)} star map(s)")''')

    # 7.4.3 lighting model
    nb.edit('save_fig(fig, "lighting_model.png"', 'fontsize=7', 'fontsize=FONT_SMALL', count=2)
    nb.edit('save_fig(fig, "lighting_model.png"', 'ha="center", fontsize=8', 'ha="center", fontsize=FONT_SMALL')
    nb.sub('''fig.tight_layout()
save_fig(fig, "lighting_model.png", data=lighting_model, sources=[SOLAR_CSV, DOME_TEXTURE])''',
           '''save_fig(fig, "lighting_model.png", data=lighting_model, sources=[SOLAR_CSV, DOME_TEXTURE], kind="plate",
         decides="how this run's illumination is derived: the measured solar spectrum, the irradiance budget at the epoch, and the sky's own direction distribution.",
         bar=f"one exposure carries {lighting_dynamic_range_decades:.1f} decades from sun to sky without clipping either end",
         samples=f"{len(_wl_host)} spectral sample(s), {len(_labels)} illumination source(s), {_dome_host.size:,} dome texel(s)")''')

    # 7.4.4 radiometric response
    nb.edit('save_fig(fig, "radiometric_response.png"', "fontsize=7", "fontsize=FONT_SMALL", count=2)
    nb.sub('''fig.tight_layout()
save_fig(fig, "radiometric_response.png", data=radiometric_calibration)''',
           '''save_fig(fig, "radiometric_response.png", data=radiometric_calibration, kind="plot",
         decides="that the path tracer's scene-linear output is proportional to authored light intensity, so an irradiance budget can be authored as UsdLux intensities rather than tuned by eye.",
         bar=f"linearity R2 floor {RADIOMETRY_LINEARITY_R2_MIN}, measured {radiometry_r2:.6f} with worst residual {radiometry_max_residual * 100:.2f} percent",
         samples=f"{len(radiometry_df)} render(s) over {len(set(_alb.tolist()))} albedo(s) and {len(RADIOMETRY_INTENSITIES)} intensity(ies)")''')

    # 8.1.2 GPU decode preview
    nb.edit('save_fig(fig, "lit_spot_check.png")', "fontsize=9", "fontsize=FONT_SMALL + 1")
    nb.edit('save_fig(fig, "lit_spot_check.png")', "fontsize=10", "fontsize=FONT_MED")
    nb.sub('''fig.tight_layout()
save_fig(fig, "lit_spot_check.png")''',
           '''save_fig(fig, "lit_spot_check.png", kind="plate",
         decides="that each converted map decodes and shades the way its channel semantics say it should, before any of it reaches a renderer.",
         bar="none: a decode and shading spot check, whose failures are visible rather than scored",
         samples=f"{len(SPOT_CHECK_MAPS)} map(s) under light direction {LIT_LIGHT_DIR}")''')

    # 8.1.7 physics dynamics
    nb.edit('physics_fig = save_fig(_fig, "physics_dynamics.png"', "fontsize=7", "fontsize=FONT_SMALL", count=4)
    nb.edit('physics_fig = save_fig(_fig, "physics_dynamics.png"', "fontsize=9", "fontsize=FONT_MED", count=3)
    nb.edit('physics_fig = save_fig(_fig, "physics_dynamics.png"', "fontsize=6.5", "fontsize=FONT_SMALL - 1")
    nb.sub('''physics_fig = save_fig(_fig, "physics_dynamics.png", data={
    "closed_form": dynamics_rows, "conservation": conservation_rows, "levels_of_detail": [{k: v for k, v in r.items() if k != "error"} for r in lod_rows],
    "selected_lod": physics_lod_selected["lod"], "rays": int(PHYSICS_LOD_RAYS)},''',
           '''physics_fig = save_fig(_fig, "physics_dynamics.png", kind="plot",
    decides="that PhysX moves the authored mass and inertia the way the closed forms say it must, conserves momentum and energy when nothing is applied, and that the selected collider level of detail is the one measurement recommends.",
    bar=f"closed-form agreement {float(PHYSICS_CLOSED_FORM_TOL):.0%}, momentum drift {float(PHYSICS_MOMENTUM_TOL):.0e}, collider hit-distance error {PHYSICS_LOD_FIDELITY_TOL_M} m under a {PHYSICS_STEP_COST_MS_MAX:.1f} ms step",
    samples=f"{len(dynamics_rows)} closed-form comparison(s), {conservation['steps']} unforced step(s), {ray_reference_hits:,} reference ray hit(s) over {len(lod_rows)} collider level(s)",
    data={
    "closed_form": dynamics_rows, "conservation": conservation_rows, "levels_of_detail": [{k: v for k, v in r.items() if k != "error"} for r in lod_rows],
    "selected_lod": physics_lod_selected["lod"], "rays": int(PHYSICS_LOD_RAYS)},''')

    # 8.3.8 baseline figures
    nb.sub('''fig.tight_layout()
save_fig(fig, "render_latency_waterfall.png", data={"waterfall": waterfall_rows, "persistent_stats": persistent_stats_rows}, sources=[DIR_REPORTS / "render_baseline_sidecar.json"])''',
           '''save_fig(fig, "render_latency_waterfall.png", data={"waterfall": waterfall_rows, "persistent_stats": persistent_stats_rows}, sources=[DIR_REPORTS / "render_baseline_sidecar.json"], kind="plot",
         decides="where a launch's wall time actually goes, per stage and per launch kind, beside the per-frame cost of the persistent renderer living inside that same process.",
         bar=f"every launch under the {RENDER_MAX_WALL_S:.0f}s ceiling; renderer cost reported per stage-device pair rather than pooled",
         samples=f"{len(baseline_rows)} launch(es) over {len(LATENCY_MILESTONES)} milestone(s), {len(persistent_rows)} timed frame(s)")''')
    nb.sub('''    ax.set_title(f"{row['stage']}, {row['kind']}\\n{RENDER_W}x{RENDER_H} at {RENDER_SPP} spp, non-background {row['nonbg_frac']:.2f}", fontsize=FONT_SMALL)
    ax.axis("off")
fig.tight_layout()
save_fig(fig, "render_baseline_frames.png", data={"launches": baseline_rows})''',
           '''    ax.set_title(f"{row['stage']} ({row['kind']})\\n{RENDER_W}x{RENDER_H}, {RENDER_SPP} spp, non-background {row['nonbg_frac']:.2f}", fontsize=FONT_MED)
    ax.axis("off")
save_fig(fig, "render_baseline_frames.png", data={"launches": baseline_rows}, kind="plate",
         decides="that every baseline launch rendered the subject rather than an empty frame, framed by one bounds solve per stage.",
         bar=f"content and image-quality gates on each launch: {'pass' if baseline_gates_ok else 'fail'} this run",
         samples=f"{len(baseline_rows)} launch frame(s) at {RENDER_W}x{RENDER_H}, {RENDER_SPP} spp")''')
    nb.sub('''fig, axes = plt.subplots(1, len(baseline_rows), figsize=(FIG_W_MED / 2 * len(baseline_rows), FIG_H_STD))''',
           '''fig, axes = plt.subplots(1, len(baseline_rows), figsize=(FIG_W_MED / 2 * len(baseline_rows), FIG_H_STD + 0.7))''')

    # 8.5.5 mission geometry
    nb.edit('save_fig(fig, "ephemeris_overview.png")', "labelsize=7", "labelsize=FONT_SMALL")
    nb.sub('''fig.tight_layout()
save_fig(fig, "ephemeris_overview.png")''',
           '''save_fig(fig, "ephemeris_overview.png", kind="plot",
         decides="the mission geometry the epoch module drives: the L2 halo oscillation in earth-centred range, the sun distance behind the inverse-square light scale, and the trajectory projection.",
         bar="none: the ephemeris is a measured input, and the lighting model is what has to carry it",
         samples=f"{len(earth_t):,} plotted epoch(s) of {len(eph_frames['earth']):,} (stride {plot_stride})")''')
    nb.sub('''fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))''', '''fig, axes = plt.subplots(1, 3, figsize=(FIG_W_WIDE, FIG_H_STD))''')

    # 9.2.9 sweep figures
    nb.sub('''fig.tight_layout()
save_fig(fig, "persistent_render_sweep.png", data={"stats": sweep_stat_rows, "pareto": pareto_rows, "concurrency": concurrency},
         sources=[DIR_REPORTS / "persistent_render_sweep.json"])''',
           '''save_fig(fig, "persistent_render_sweep.png", data={"stats": sweep_stat_rows, "pareto": pareto_rows, "concurrency": concurrency},
         sources=[DIR_REPORTS / "persistent_render_sweep.json"], kind="plot",
         decides="what a frame costs at each sample count, and where more samples stop buying accuracy per second and per joule.",
         bar=f"masked log-luminance error {SWEEP_QUALITY_LOGLUM_TOL} against the {reference_spp} spp reference",
         samples=f"{len(sweep_rows)} timed frame(s) over {len(sweep_block_records)} block(s) on {len(device_colors)} device(s)")''')
    nb.sub('''fig_q.tight_layout()
save_fig(fig_q, "spp_quality_study.png"''',
           '''save_fig(fig_q, "spp_quality_study.png", kind="plot",
         decides="how far each sample count sits from an independent high-sample reference, split into highlights, shadows, structure and frame-to-frame noise instead of one pooled number.",
         bar=f"log-luminance {SWEEP_QUALITY_LOGLUM_TOL}, structural similarity {SWEEP_QUALITY_SSIM_FLOOR}, edge agreement {SWEEP_QUALITY_EDGE_FLOOR}",
         samples=f"{len(quality_frame_rows)} frame(s) across {len(quality_spp_rows)} sample count(s) and {len(quality_reference)} camera(s), reference {reference_spp} spp"''')

    # 9.2.10 exposure calibration
    nb.edit('save_fig(fig, "exposure_calibration.png"', "fontsize=7", "fontsize=FONT_SMALL")
    nb.sub('''fig.tight_layout()
save_fig(fig, "exposure_calibration.png", data={"exposure": lighting_model["exposure"], "frames": exposure_evidence_rows})''',
           '''save_fig(fig, "exposure_calibration.png", data={"exposure": lighting_model["exposure"], "frames": exposure_evidence_rows}, kind="plate",
         decides="that the solved exposure lands the subject's luminance where the image gates require it, measured against the renderer's own display path on the same frames.",
         bar=f"display median floor {GATE_LUM_P50_MIN:.0f} of 255 with saturation kept under the gate",
         samples=f"{len(_exposure_pairs)} capture(s), {len(exposure_evidence_rows)} scored frame(s)")''')

    # 9.3.1 class visibility
    nb.sub('''    fig.suptitle(f"Class-targeted validation views at {CLASS_VIEW_W}x{CLASS_VIEW_H}, {CLASS_VIEW_SPP} spp; the tint and outline are the instance-id segmentation's own target-class mask and the labels are component instance ids", fontsize=FONT_MED)
    save_fig(fig, "class_targeted_views.png", data={"classes": class_visibility_rows}, sources=[DIR_REPORTS / "class_visibility.json"])''',
           '''    fig.suptitle(f"Class-targeted validation views at {CLASS_VIEW_W}x{CLASS_VIEW_H}, {CLASS_VIEW_SPP} spp; the tint and outline are the instance-id segmentation's own target-class mask and the labels are component instance ids", fontsize=FONT_MED)
    save_fig(fig, "class_targeted_views.png", data={"classes": class_visibility_rows}, sources=[DIR_REPORTS / "class_visibility.json"], kind="plate",
             decides="that every instanced class is separably visible in a view framed on it, with the segmentation's own target mask drawn over the pixels it claims.",
             bar=f"occupancy {CLASS_VIEW_MIN_TARGET_FRAC * 100:.1f} percent of frame and {CLASS_VIEW_MIN_INSTANCE_PX} px per instance",
             samples=f"{len(class_view_previews)} class view(s), {len(visibility_rows)} instance(s) scored")''')
    nb.sub('''save_fig(fig, "instance_visibility.png", data={"instances": visibility_rows}, sources=[vis_path])''',
           '''save_fig(fig, "instance_visibility.png", data={"instances": visibility_rows}, sources=[vis_path], kind="plot",
         decides="how the visible pixels of each class divide across its component instances, which is what tells a separable part from one hidden behind another.",
         bar=f"{CLASS_VIEW_MIN_INSTANCE_PX} px per instance in its own class view",
         samples=f"{len(visibility_rows)} instance(s) over {len({r['semantic_class'] for r in visibility_rows})} class(es)")''')

    # 9.4.2 sensor mosaic
    nb.sub('''fig.legend(handles=legend_handles, loc="lower center", ncol=min(len(legend_handles), 6), fontsize=FONT_SMALL, frameon=False, title="classes in view 0", title_fontsize=FONT_SMALL)''',
           '''fig.legend(handles=legend_handles, loc="outside lower center", ncol=min(len(legend_handles), 6), fontsize=FONT_SMALL, frameon=False, title="classes in view 0", title_fontsize=FONT_SMALL)''')
    nb.sub('''fig.tight_layout(rect=(0, 0.05, 1, 1))
save_fig(fig, "sensor_mosaic.png", data={"classes_present_view0": present_labels, "multiview_pixel_fraction": semantic_pixel_fraction,
                                          "view_stats": view_stats, "per_class": per_class_rows, "stage": MOSAIC_STAGE,
                                          "ambiguity_queue_rows": int(len(queue_df))})''',
           '''save_fig(fig, "sensor_mosaic.png", data={"classes_present_view0": present_labels, "multiview_pixel_fraction": semantic_pixel_fraction,
                                          "view_stats": view_stats, "per_class": per_class_rows, "stage": MOSAIC_STAGE,
                                          "ambiguity_queue_rows": int(len(queue_df))}, kind="plate",
         decides="that the Replicator sensor set (colour, semantics, instance ids, depth with its invalid mask, normals, motion) is mutually coherent on one stage and one camera set.",
         bar=f"one canonical class per prim and a nonzero labelled pixel fraction in more than one view; measured {semantic_pixel_fraction:.4f} across {MOSAIC_VIEWS} views",
         samples=f"{MOSAIC_VIEWS} view(s) at {MOSAIC_W}x{MOSAIC_H}, {len(per_class_rows)} class(es), {len(present_labels)} of them in view 0")''')
    nb.sub('''grid = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.85])''',
           '''grid = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.78])''')

    # 9.4.3 per-class close-ups
    nb.sub('''    fig_cu.tight_layout()
    save_fig(fig_cu, "semantic_closeups.png", data={"classes": closeup_classes})''',
           '''    save_fig(fig_cu, "semantic_closeups.png", data={"classes": closeup_classes}, kind="plate",
             decides="that each visible component class carries its own pixels at a readable scale, cropped to its mask rather than judged from one distant frame.",
             bar="none: the per-class occupancy bars are scored in 9.3.1; this figure is how a reviewer checks them",
             samples=f"{len(closeup_classes)} class(es) from view 0")''')

    # 9.4.4 MDL against preview surface
    nb.edit('save_fig(fig, "mdl_pair.png"', "fontsize=7.5", "fontsize=FONT_SMALL", count=2)
    nb.edit('save_fig(fig, "mdl_pair.png"', "fontsize=8)", "fontsize=FONT_SMALL)")
    nb.sub('''fig.tight_layout()
save_fig(fig, "mdl_pair.png", data=mdl_pair_report, sources=[mdl_pair_path])''',
           '''save_fig(fig, "mdl_pair.png", data=mdl_pair_report, sources=[mdl_pair_path], kind="plate",
         decides="what the MDL tier is worth against UsdPreviewSurface on identical plates under one light, in stops rather than in impressions.",
         bar="none this phase: the MDL library is G1-05 scope, and this figure is the measurement the decision will be made on",
         samples=f"{len(mdl_pair_report['pairs'])} regime pair(s), {len(mdl_pair_rows)} plate(s)")''')
    nb.sub('''fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4), gridspec_kw={"width_ratios": [1.5, 1.0]})''',
           '''fig, axes = plt.subplots(1, 2, figsize=(FIG_W_MED, FIG_H_STD), gridspec_kw={"width_ratios": [1.5, 1.0]})''')

    # 9.4.5 lighting versus BRDF attribution
    nb.edit('save_fig(fig, "brdf_attribution.png"', 'fontsize=5.6', 'fontsize=FONT_SMALL - 2')
    nb.edit('save_fig(fig, "brdf_attribution.png"', 'fontsize=7, va="center"', 'fontsize=FONT_SMALL, va="center"')
    nb.edit('save_fig(fig, "brdf_attribution.png"', 'textprops={"fontsize": 7.5}', 'textprops={"fontsize": FONT_SMALL}')
    nb.edit('save_fig(fig, "brdf_attribution.png"', 'fontsize=8.4, wrap=True', 'fontsize=FONT_SMALL, wrap=True')
    nb.sub('''save_fig(fig, "brdf_attribution.png", data=brdf_attribution, sources=[DIR_REPORTS / "roughness_calibration.json"])''',
           '''save_fig(fig, "brdf_attribution.png", data=brdf_attribution, sources=[DIR_REPORTS / "roughness_calibration.json"], kind="plate",
         decides="how much of the frame's luminance change belongs to the physical illumination and how much to the BRDF conversion, factor by factor, with the interaction share stated.",
         bar=f"the design's own span {brdf_attribution['span']['stops']:.2f} stops explained to R2 {FACTORIAL_R2:.3f}",
         samples=f"{len(brdf_attribution['cells'])} factorial cell(s) over {len(brdf_attribution['design'])} factor(s)")''')

    # 9.4.6 material plates and safety view
    nb.sub('''save_fig(fig2, "material_plates.png", data={"plates": {**plates_metrics, "gates": plates_gates}, "annotated": annotated_gates})''',
           '''save_fig(fig2, "material_plates.png", data={"plates": {**plates_metrics, "gates": plates_gates}, "annotated": annotated_gates}, kind="plate",
         decides="that the gold and sunshield materials render under RTX path tracing at gate quality, and that the safety-zone overlay stays legible without hiding the subject it annotates.",
         bar=f"subject luminance and saturation gates per view family, overlay occlusion cap {GATE_OVERLAY_OCCLUSION_MAX}",
         samples=f"2 view(s): plates {'pass' if plates_gates['gates_ok'] else 'fail'}, safety view {'pass' if annotated_gates['gates_ok'] else 'fail'}")''')
    nb.sub('''fig2, axes2 = plt.subplots(1, 2, figsize=(FIG_W_MED, FIG_H_STD))''',
           '''fig2, axes2 = plt.subplots(1, 2, figsize=(FIG_W_MED, FIG_H_STD + 0.4))''')

    # 9.5.1 hero and turntable
    nb.sub('''    save_fig(fig2, "hero_frame.png", data={"hero_png": hero_path.name, "epoch": HERO_EPOCH, "sun_dir": hero_sun_dir, "fill_intensity": HERO_FILL_INTENSITY, "rim_intensity": HERO_RIM_INTENSITY, "solar_array_prims": solar_prims, "solar_array_centroid_px": solar_centroid, "quality_gates": hero_gates})''',
           '''    save_fig(fig2, "hero_frame.png", data={"hero_png": hero_path.name, "epoch": HERO_EPOCH, "sun_dir": hero_sun_dir, "fill_intensity": HERO_FILL_INTENSITY, "rim_intensity": HERO_RIM_INTENSITY, "solar_array_prims": solar_prims, "solar_array_centroid_px": solar_centroid, "quality_gates": hero_gates}, kind="plate",
             decides="what the presentation preset looks like composited over the star map, with the detached rectangular component named from its own segmentation rather than guessed at.",
             bar=f"presentation image gates, occupancy {hero_gates['occupancy']:.2f}: {'pass' if hero_gates['gates_ok'] else 'fail'}",
             samples=f"1 frame at {HERO_W}x{HERO_H}, {HERO_SPP} spp")''')
    nb.sub('''        fig.tight_layout()
        save_fig(fig, f"{tt_name}_contact_sheet.png", data={"frames": len(turn_frames), "mp4": tt_mp4.name, "fps": TURNTABLE_FPS, "crf": TURNTABLE_CRF})''',
           '''        save_fig(fig, f"{tt_name}_contact_sheet.png", data={"frames": len(turn_frames), "mp4": tt_mp4.name, "fps": TURNTABLE_FPS, "crf": TURNTABLE_CRF}, kind="plate",
                 decides=f"that the {tt_title} turntable holds framing and exposure all the way around the subject, which is what its master encodes.",
                 bar="constant framing distance and no dropped frame: the sheet is sampled from the encoded frames themselves",
                 samples=f"{len(sheet_idx)} of {len(turn_frames)} frame(s) at {TURNTABLE_W}x{TURNTABLE_H}")''')

    # 9.6.1 triptychs
    nb.sub('''    fig.tight_layout()
    save_fig(fig, out_name, data=metrics)''',
           '''    save_fig(fig, out_name, data=metrics, kind="plate",
             decides=f"what changed between the two frames of the {title.lower()} pair, as an absolute difference, a structural similarity map and a saturation mask rather than as a single number.",
             bar=f"difference clipped at {TRIPTYCH_DIFF_CLIP} for display; the determinism pair's own residual is the noise floor every other comparison is read against",
             samples=f"1 frame pair, {ref.shape[1]}x{ref.shape[0]}, SSIM window {SSIM_WINDOW}")''')

    # 9.7.2 provenance graph
    nb.sub('''fig.tight_layout(rect=(0, 0.03, 1, 0.99))
save_fig(fig, "provenance_graph.png", data={"nodes": len(nodes), "edges": len(prov_edges), "dag_checks": dag_checks_df.to_arrow().to_pylist(), "registry_artifacts": len(registry_paths)})''',
           '''save_fig(fig, "provenance_graph.png", data={"nodes": len(nodes), "edges": len(prov_edges), "dag_checks": dag_checks_df.to_arrow().to_pylist(), "registry_artifacts": len(registry_paths)}, kind="plot",
         decides="that the run's lineage is acyclic and every product has a producer, laid out by lane and tier so each node's label has a line of its own.",
         bar=f"acyclic with no unproduced node, over the {len(registry_paths)} registered artifact(s) the same audit checks",
         samples=f"{len(nodes)} node(s), {len(prov_edges)} edge(s) across {len(facets)} lane(s)")''')

    # 12.2 registry coverage
    nb.sub('''fig.tight_layout()
save_fig(fig, "registry_coverage.png", data={"coverage": registry_coverage_notebook, "unregistered": unregistered[:50]})''',
           '''save_fig(fig, "registry_coverage.png", data={"coverage": registry_coverage_notebook, "unregistered": unregistered[:50]}, kind="plot",
         decides="which parts of the run tree carry provenance at notebook exit and which do not, by directory rather than as one ratio.",
         bar=f"registry coverage floor {REGISTRY_COVERAGE_FLOOR}, measured {registry_coverage_notebook:.3f} here and decided again by packaging",
         samples=f"{len(countable)} countable file(s), {len(unregistered)} without a provenance row")''')

    # 13.1 compute timeseries
    nb.sub('''fig.tight_layout()
save_fig(fig, "compute_usage_timeseries.png", data={"samples": len(telemetry_df), "phases": int(telemetry_df["phase"].nunique()), "job_columns": [c for c in tel_host if c.startswith("job_")]})''',
           '''save_fig(fig, "compute_usage_timeseries.png", data={"samples": len(telemetry_df), "phases": int(telemetry_df["phase"].nunique()), "job_columns": [c for c in tel_host if c.startswith("job_")]}, kind="plot",
         decides="what this job itself consumed over the run, drawn apart from the whole-host pressure a shared workstation's other tenants also shape.",
         bar="none: an accounting record, whose per-section aggregates in 13.3 are what a budget decision reads",
         samples=f"{len(telemetry_df):,} sample(s) at {TELEMETRY_INTERVAL_S}s across {int(telemetry_df['phase'].nunique())} section(s)")''')

    # 13.2 backend dispatch
    nb.sub('''fig.tight_layout()
save_fig(fig, "backend_dispatch.png", data=dispatch_summary)''',
           '''save_fig(fig, "backend_dispatch.png", data=dispatch_summary, kind="plot",
         decides="where the GPU actually wins for this run's table, parse and array operations, and where this run's own data paths sit against those break-evens.",
         bar=f"{DISPATCH_MIN_SPEEDUP}x end-to-end margin before a data path moves to the device",
         samples=f"{len(dispatch_calibration_rows)} calibration point(s), {len(dispatch_array_rows)} array point(s), {len(dispatch['tables'])} dispatched table path(s)")''')
    nb.sub('''fig, axes = plt.subplots(1, 3, figsize=(FIG_W_WIDE, 4.6))''',
           '''fig, axes = plt.subplots(1, 3, figsize=(FIG_W_WIDE, FIG_H_STD))''')


# --------------------------------------------------------------------------------------------- named defects

def _defects(nb):
    """The figure defects the review named, fixed where they are drawn rather than in the caption."""
    # The provenance graph's labels were unreadable because four lanes shared a square canvas whatever their node
    # count: the height is now set by the tallest tier stack in each lane, so every label keeps its own line.
    nb.sub('''fig, axes = plt.subplots(len(facets), 1, figsize=(FIG_W_WIDE, FIG_W_WIDE * 0.95))
pos_host = {}''',
           '''_facet_members = {facet: [n for n in nodes if prov_facet[n] == facet or (facet == "validation" and n == "acceptance_verdict")] for facet in facets}
_facet_rows = {}
for facet, members in _facet_members.items():
    _stack = {}
    for n in members:
        _stack[prov_tier[n]] = _stack.get(prov_tier[n], 0) + 1
    _facet_rows[facet] = max([1, *_stack.values()])
_facet_heights = [PROV_ROW_IN * _facet_rows[facet] + 0.55 for facet in facets]
fig, axes = plt.subplots(len(facets), 1, figsize=(FIG_W_WIDE, min(sum(_facet_heights) + 1.1, PROV_FIG_H_MAX_IN)), height_ratios=_facet_heights)
pos_host = {}''')
    nb.sub('''    facet_nodes = [n for n in nodes if prov_facet[n] == facet or (facet == "validation" and n == "acceptance_verdict")]''',
           '''    facet_nodes = _facet_members[facet]''')
    nb.sub('''    ax.set_xlim(-0.5, max(prov_tier.values()) + 1.6)''',
           '''    ax.set_xlim(-0.5, max(prov_tier.values()) + 2.0)''')
    nb.sub('''fig.legend(handles=handles, fontsize=FONT_SMALL, loc="lower center", ncol=4, frameon=False)''',
           '''fig.legend(handles=handles, fontsize=FONT_SMALL, loc="outside lower center", ncol=4, frameon=False)''')

    # The compute chart's labels collided because thirty section names were rotated under grouped vertical bars.
    # Horizontal bars in execution order give each section a full line and drop the rotation entirely.
    nb.sub('''width = 0.84 / len(cap_metrics)
fig, axes = plt.subplots(2, 1, figsize=(FIG_W_WIDE, 9), height_ratios=[2, 1])
for i, (metric, label) in enumerate(cap_metrics):
    axes[0].bar(x + (i - (len(cap_metrics) - 1) / 2) * width, agg[metric].to_numpy(), width, label=label)
axes[0].set_xticks(x)
axes[0].set_xticklabels(phases_list, rotation=35, ha="right", fontsize=FONT_SMALL)
axes[0].set_ylabel("percent of hardware capacity")
axes[0].set_title("Compute per pipeline section, capacity-normalized (whole-host readings on the shared workstation)")
axes[0].legend(fontsize=FONT_SMALL, ncol=3)
disk_total = (agg["disk_read_mb_s"] + agg["disk_write_mb_s"]).to_numpy()
net_total = (agg["net_sent_mb_s"] + agg["net_recv_mb_s"]).to_numpy()
axes[1].bar(x - 0.18, disk_total, 0.36, label="disk r+w (MB/s)", color="#9467bd")
axes[1].bar(x + 0.18, net_total, 0.36, label="network s+r (MB/s)", color="#7f7f7f")
axes[1].set_xticks(x)
axes[1].set_xticklabels(phases_list, rotation=35, ha="right", fontsize=FONT_SMALL)
axes[1].set_ylabel("absolute throughput (MB/s)")
axes[1].legend(fontsize=FONT_SMALL)
fig.tight_layout()''',
           '''height = 0.84 / len(cap_metrics)
fig, axes = plt.subplots(1, 2, figsize=(FIG_W_WIDE, max(FIG_H_STD, SECTION_ROW_IN * len(phases_list) + 1.4)), width_ratios=[2.3, 1])
for i, (metric, label) in enumerate(cap_metrics):
    axes[0].barh(x + (i - (len(cap_metrics) - 1) / 2) * height, agg[metric].to_numpy(), height, label=label)
axes[0].set_yticks(x)
axes[0].set_yticklabels(phases_list, fontsize=FONT_SMALL)
axes[0].invert_yaxis()
axes[0].set_xlabel("percent of hardware capacity")
axes[0].set_title("Compute per pipeline section, capacity-normalized (whole-host readings on the shared workstation), in execution order")
axes[0].legend(fontsize=FONT_SMALL, ncol=2, loc="lower right")
disk_total = (agg["disk_read_mb_s"] + agg["disk_write_mb_s"]).to_numpy()
net_total = (agg["net_sent_mb_s"] + agg["net_recv_mb_s"]).to_numpy()
axes[1].barh(x - 0.19, disk_total, 0.38, label="disk r+w (MB/s)", color=PALETTE[3])
axes[1].barh(x + 0.19, net_total, 0.38, label="network s+r (MB/s)", color=PALETTE[8])
axes[1].set_yticks(x)
axes[1].set_yticklabels([])
axes[1].invert_yaxis()
axes[1].set_xlabel("absolute throughput (MB/s)")
axes[1].set_title("Input and output per section")
axes[1].legend(fontsize=FONT_SMALL, loc="lower right")''')
    nb.sub('''save_fig(fig, "compute_usage_per_section.png", data={"phases": phases_list, "gpu_total_gb": gpu_total_gb, "ram_total_gb": ram_total_gb})''',
           '''save_fig(fig, "compute_usage_per_section.png", data={"phases": phases_list, "gpu_total_gb": gpu_total_gb, "ram_total_gb": ram_total_gb}, kind="plot",
         decides="what each pipeline section cost in capacity-normalized terms and in bytes moved, in execution order, which is the row a budget or a scheduling decision reads.",
         bar="none: an accounting record; the per-section wall, energy and artifact counts ship beside it as phase_summary.csv",
         samples=f"{len(phases_list)} section(s) over {len(telemetry_df):,} telemetry sample(s)")''')

    # The timeseries phase bands labelled every band, so thirty rotated names overprinted each other. Only bands
    # wide enough to carry their text are labelled, and the figure says where the rest are listed.
    nb.sub('''        ax_norm.text(t_axis[band_start + (i - band_start) // 2], ax_norm.get_ylim()[1] * 0.03, phases[band_start], rotation=90, fontsize=FONT_SMALL - 1, va="bottom", ha="center", alpha=0.75)''',
           '''        if (i - band_start) >= TELEMETRY_BAND_LABEL_MIN_SAMPLES:
            ax_norm.text(t_axis[band_start + (i - band_start) // 2], ax_norm.get_ylim()[1] * 0.03, phases[band_start], rotation=90, fontsize=FONT_SMALL - 1, va="bottom", ha="center", alpha=0.8)''')
    nb.sub('''ax_norm.set_title("Whole-host pressure (shared workstation context; other tenants shape these lines)", fontsize=FONT_MED + 1)''',
           '''ax_norm.set_title(f"Whole-host pressure (shared workstation context; other tenants shape these lines). Bands are pipeline sections, labelled where the band holds at least {TELEMETRY_BAND_LABEL_MIN_SAMPLES} samples; all {len(set(phases))} are in reports/phase_summary.csv", fontsize=FONT_MED)''')

    # The scale residual figure carried neither the fit's uncertainty nor the distribution the interval came from.
    # Each landmark now carries the residual it would have at the interval's endpoints, and the bootstrap medians
    # are drawn beside it with the leave-one-family-out span, which is the honest width of this estimate.
    nb.sub('''fig, (ax_res, ax_axis) = plt.subplots(1, 2, figsize=(FIG_W_WIDE, FIG_H_STD), gridspec_kw={"width_ratios": [2.2, 1]})''',
           '''fig, (ax_res, ax_axis, ax_boot) = plt.subplots(1, 3, figsize=(FIG_W_WIDE, FIG_H_STD + 0.5), gridspec_kw={"width_ratios": [2.1, 1, 1.25]})''')
    nb.sub('''ax_res.barh(positions, [r["residual_at_best_fit"] * 100 for r in plot_rows],
            color=[role_colour[r["role"]] if r["admissible_for_scale"] else "#d62728" for r in plot_rows])''',
           '''def residual_percent_at(row, mpu):
    """One landmark's residual at a candidate metersPerUnit, which is how the fit's interval reaches each bar."""
    return (row["measured_units"] * mpu - row["published_m"]) / row["published_m"] * 100
ax_res.barh(positions, [r["residual_at_best_fit"] * 100 for r in plot_rows],
            color=[role_colour[r["role"]] if r["admissible_for_scale"] else "#d62728" for r in plot_rows],
            xerr=[[r["residual_at_best_fit"] * 100 - residual_percent_at(r, mpu_ci_lo) for r in plot_rows],
                  [residual_percent_at(r, mpu_ci_hi) - r["residual_at_best_fit"] * 100 for r in plot_rows]],
            error_kw={"ecolor": "#333333", "elinewidth": 0.9, "capsize": 2})''')
    nb.sub('''ax_res.set_xlabel(f"residual at best-fit metersPerUnit {best_fit_mpu:.4f} (percent)")''',
           '''ax_res.set_xlabel(f"residual at best-fit metersPerUnit {best_fit_mpu:.4f} (percent); the bar on each landmark is that landmark's residual across the {SCALE_CI_PCT:.0f} percent interval")''')
    nb.sub('''ax_axis.legend(fontsize=FONT_SMALL)
save_fig(fig, "scale_residuals.png", data={"landmarks": scale_rows, "axes": axis_rows, "best_fit_mpu": best_fit_mpu},
         sources=[DIR_REPORTS / "scale_analysis.json"])''',
           '''ax_axis.legend(fontsize=FONT_SMALL)
ax_boot.hist(boot_medians, bins=SCALE_BOOTSTRAP_BINS, color=role_colour["fit"], alpha=0.85,
             label=f"{SCALE_BOOTSTRAP_B} family-first resamples,\\n{scale_bootstrap_family_draws} distinct family draw(s)")
ax_boot.axvline(best_fit_mpu, color="#333333", linewidth=1.4, label=f"best fit {best_fit_mpu:.4f}")
ax_boot.axvspan(mpu_ci_lo, mpu_ci_hi, color=role_colour["holdout"], alpha=0.18, label=f"{SCALE_CI_PCT:.0f} percent interval {mpu_ci_lo:.4f}-{mpu_ci_hi:.4f}")
for _drop, _value in sorted(scale_leave_one_out.items()):
    ax_boot.axvline(_value, color="#d62728", linestyle=":", linewidth=1.1)
    ax_boot.annotate(f"without {_drop}", (_value, ax_boot.get_ylim()[1] * 0.92), rotation=90, fontsize=FONT_SMALL - 1, ha="right", va="top", color="#d62728")
ax_boot.axvline(authored_mpu, color=role_colour["informational"], linestyle="--", linewidth=1.2, label=f"authored {authored_mpu}")
ax_boot.set_xlabel("metersPerUnit")
ax_boot.set_ylabel("resamples")
ax_boot.set_title(f"Where the estimate lives\\n{scale_interval_kind.split(':')[0]}", fontsize=FONT_MED)
ax_boot.legend(fontsize=FONT_SMALL - 1, loc="upper left")
save_fig(fig, "scale_residuals.png", data={"landmarks": scale_rows, "axes": axis_rows, "best_fit_mpu": best_fit_mpu,
                                           "bootstrap": {"resamples": int(SCALE_BOOTSTRAP_B), "distinct_family_draws": scale_bootstrap_family_draws,
                                                         "ci": [mpu_ci_lo, mpu_ci_hi], "leave_one_family_out": scale_leave_one_out}},
         sources=[DIR_REPORTS / "scale_analysis.json"], kind="plot",
         decides="whether the authored metersPerUnit agrees with the geometry, per landmark with the fit's uncertainty carried onto each one, and what the interval behind that claim is actually made of.",
         bar=f"every admissible fit landmark inside {SCALE_TOL_FRAC:.0%} and an untouched holdout inside it too; anisotropy reported with its error model rather than as a gate",
         samples=f"{len(plot_rows)} landmark(s) over {len(fit_families)} family(ies), {SCALE_BOOTSTRAP_B} resample(s), {len(axis_rows)} axis(es)")''')

    # Small plotting knobs the fixes above read, kept beside the other figure knobs rather than inline.
    nb.sub('''GALLERY_TILE_IN = knob("GALLERY_TILE_IN", 3.2, float)''',
           '''GALLERY_TILE_IN = knob("GALLERY_TILE_IN", 3.4, float, units="inches per tile", source_note="tile size in the converted-map gallery; at 3.2 inches the per-tile name and resolution label had to be set at 7 point to fit")
PROV_ROW_IN = knob("PROV_ROW_IN", 0.3, float, units="inches per node row", source_note="vertical space per stacked node in the provenance graph, which is what decides whether its labels have their own line; the previous figure gave four lanes a square canvas whatever their node count")
PROV_FIG_H_MAX_IN = knob("PROV_FIG_H_MAX_IN", 26.0, float, units="inches")
SECTION_ROW_IN = knob("SECTION_ROW_IN", 0.34, float, units="inches per section", source_note="vertical space per section in the per-section compute chart, now drawn horizontally so thirty section names do not have to be rotated under grouped bars")
TELEMETRY_BAND_LABEL_MIN_SAMPLES = knob("TELEMETRY_BAND_LABEL_MIN_SAMPLES", 8, int, units="samples", source_note="a phase band is labelled in the timeseries only when it is this wide; the previous figure labelled every band and thirty rotated names overprinted each other. phase_summary.csv carries all of them regardless")
SCALE_BOOTSTRAP_BINS = knob("SCALE_BOOTSTRAP_BINS", 40, int, units="bins", source_note="resolution of the bootstrap-median histogram beside the scale residuals, which is the distribution context the figure was missing")''')


# --------------------------------------------------------------------------------------------- phases and sections

PHASE_FIXES = [
    ('TEL.set_phase("3 harness")', 'TEL.set_phase("5 harness")'),
    ('TEL.set_phase("6.3 render baseline")', 'TEL.set_phase("8.3 render baseline")'),
    ('TEL.set_phase("9.1b nsys profile")', 'TEL.set_phase("8.3.9 nsys profile")'),
    ('TEL.set_phase("9.2a dcgm diagnostic")', 'TEL.set_phase("9.2.4 dcgm diagnostic")'),
    ('TEL.set_phase("9.3 mosaic")', 'TEL.set_phase("9.4 mosaic")'),
    ('TEL.set_phase("9.4 hero and turntable")', 'TEL.set_phase("9.5 hero and turntable")'),
    ('TEL.set_phase("9.5 triptychs")', 'TEL.set_phase("9.6 triptychs")'),
    ('TEL.set_phase("9.6 provenance")', 'TEL.set_phase("9.7 provenance")'),
    ('TEL.set_phase("9 run manifest")', 'TEL.set_phase("12.1 run manifest")'),
]

SECTION_FIXES = [
    # duplicated or out-of-sequence section numbers; the anchors follow from the headings and are repaired by the
    # anchor pass below, which also regenerates the contents list
    ('### 3.2 Host And Device Tables Behind One Surface', '### 3.1.1 Host And Device Tables Behind One Surface'),
    ('## 4b. Measured Backend Dispatch', '## 4.9 Measured Backend Dispatch'),
    ('## 4.9 Run Staging & Review Snapshot', '## 4.10 Run Staging & Review Snapshot'),
    ('### 8.1.4 GPU Geometry Audit (NVIDIA Warp)', '### 8.1.5 GPU Geometry Audit (NVIDIA Warp)'),
    ('### 8.1.5 Physics Reconstruction & Mass Properties', '### 8.1.6 Physics Reconstruction & Mass Properties'),
    ('### 8.1.6 Collider Levels Of Detail & The Ray Reference', '### 8.1.7 Collider Levels Of Detail & The Ray Reference'),
    ('### 8.1.7 Contained Physics Measurement: Rest, Applied Loads, Conservation, Colliders', '### 8.1.8 Contained Physics Measurement: Rest, Applied Loads, Conservation, Colliders'),
    ('#### 8.3.8 What The Benchmark Now Measures', '#### 8.3.7.1 What The Benchmark Now Measures'),
    ('#### 9.1b.1 What The Trace Can Now Show', '#### 8.3.9.1 What The Trace Can Now Show'),
    ('#### 9.2a.1 A Health Baseline That Exercises The Hardware', '#### 9.2.4.1 A Health Baseline That Exercises The Hardware'),
    ('#### 9.2.8b What The Quality Axis Now Measures', '#### 9.2.8.1 What The Quality Axis Now Measures'),
    ('### 9.4.5 MDL Against Preview Surface', '### 9.4.4 MDL Against Preview Surface'),
    ('### 9.4.6 Lighting Versus BRDF Attribution', '### 9.4.5 Lighting Versus BRDF Attribution'),
    ('### 9.4.4 Material Plates & Safety View Gates', '### 9.4.6 Material Plates & Safety View Gates'),
    # producer strings and prose that quoted the drifted numbers
    ('producer="9.4.5 MDL pair"', 'producer="9.4.4 MDL pair"'),
    ('"outputs/reports/nsys": "9.1b nsys"', '"outputs/reports/nsys": "8.3.9 nsys"'),
    ('"4b dispatch calibration"', '"4.9 dispatch calibration"'),
    ('print("4b Measured Backend Dispatch: "', 'print("4.9 Measured Backend Dispatch: "'),
]


def _phases_and_sections(nb):
    """Telemetry phase labels, and the section numbering they had drifted against.

    Section 13.3 aggregates the compute record by the phase string and attributes artifacts by its leading number,
    so a phase labelled `6.3 render baseline` inside section 8.3 mis-keys both. The labels are corrected here, the
    duplicated and out-of-sequence section numbers they drifted against are repaired, and a test keeps every phase
    label inside the section it opens.
    """
    for old, new in PHASE_FIXES:
        nb.sub(old, new)
    for old, new in SECTION_FIXES:
        nb.sub(old, new)
    nb.edit('nsys_spec_path, json.dumps(nsys_spec, indent=2), producer="9.1b nsys"', 'producer="9.1b nsys"', 'producer="8.3.9 nsys"', count=4)
    nb.edit('producer="9.2a dcgm"', 'producer="9.2a dcgm"', 'producer="9.2.4 dcgm"', count=2)
    nb.sub('# Measured backend dispatch (section 4b).', '# Measured backend dispatch (section 4.9).')
    nb.sub('replaced by the calibrated dispatcher in section 4b', 'replaced by the calibrated dispatcher in section 4.9')
    nb.edit('The arrays are dispatched on the section 4b measurement', 'section 4b', 'section 4.9', count=2)
    nb.sub('What the calibration in section 4b measured', 'What the calibration in section 4.9 measured')
    nb.sub('the calibration curves in section 4b', 'the calibration curves in section 4.9')


def _move_kit_section(nb):
    """Move the Kit clean-start section ahead of section 10, where its number says it is."""
    heading = nb.find("## 9.8 Kit Clean Start")
    assert nb.nb.cells[heading + 1].cell_type == "code" and "kit_clean_start_state" in nb.nb.cells[heading + 1].source, \
        "expected the 9.8 markdown to be followed by its own code cell"
    block = [nb.nb.cells.pop(heading), nb.nb.cells.pop(heading)]
    target = nb.find("# 10. Experiment Loop Verification")
    nb.nb.cells[target:target] = block
    nb.edits += 1


ANCHOR_RE = r'<a id="([^"]+)"></a>'


def _anchor_and_toc(nb):
    """Give every numbered heading its anchor, and regenerate the contents list from the headings themselves.

    The contents list in cell 0 was hand-maintained and had fallen four revisions behind: it named sections that
    had been renumbered, missed nine that exist, and titled three of them from an earlier design. A reader of the
    review PDF navigates by it, so it is derived from the headings rather than remembered, and a test regenerates
    it to check that they still agree."""
    import re as _re

    headings = []
    for index, cell in enumerate(nb.nb.cells):
        if cell.cell_type != "markdown" or index == 0:
            continue
        lines = cell.source.split("\n")
        for line_no, line in enumerate(lines):
            match = _re.match(r"(#{1,4})\s+(\d+(?:\.\d+)*|\d+[a-z]?)\.?\s+(.*)", line)
            if not match:
                continue
            hashes, number, title = match.group(1), match.group(2), match.group(3).strip()
            anchor = "sec" + number.replace(".", "-")
            existing = _re.findall(ANCHOR_RE, cell.source)
            if anchor not in existing:
                if existing and line_no > 0 and _re.fullmatch(ANCHOR_RE, lines[line_no - 1].strip()):
                    lines[line_no - 1] = f'<a id="{anchor}"></a>'
                else:
                    lines.insert(line_no, f'<a id="{anchor}"></a>')
                cell.source = "\n".join(lines)
                nb.edits += 1
            headings.append((len(hashes), number, title, anchor))
            break
    toc_lines = ["# 2. Contents", ""]
    for level, number, title, anchor in headings:
        if level > 3:
            continue
        toc_lines.append(f"{'  ' * (level - 1)}- [{number}{'.' if level == 1 else ''} {title}](#{anchor})")
    first = nb.nb.cells[0]
    head, _, _ = first.source.partition("# 2. Contents")
    first.source = head + "\n".join(toc_lines) + "\n"
    nb.edits += 1
    return headings


# --------------------------------------------------------------------------------------------- media set

MEDIA_MD = '''### 9.5.2 Scientific Media Set

`outputs/media/` was empty in the run the review examined, while the step above reported success: the directory is
written entirely by the presentation lane, and that lane is skipped by design outside `extended_visuals`. An empty
media directory is not evidence of anything, so the validation renders this run already wrote are assembled here
into a flipbook every run mode produces: one labelled frame per validation view, encoded at `MEDIA_FPS` frames a
second with a poster frame and a manifest naming the source render behind each frame. The presentation hero and the
two turntable masters join it when the presentation lane ran. The media bar then reads the directory rather than
trusting the step that filled it.
'''

MEDIA_CELL = '''# The flipbook costs an encode rather than a render: every frame is a validation view this run already produced,
# drawn onto one canvas (an encoder needs a single frame size) and labelled with what it shows. The intermediate
# frames are staged outside the run tree, because every file inside it owes the registry a provenance row and a
# scratch frame is not a deliverable.
TEL.set_phase("9.5 media set")
media_frame_specs = [(f"baseline render: {r['stage']} ({r['kind']})", DIR_RENDERS / f"baseline_{r['stage']}_{r['kind']}.png") for r in baseline_rows]
media_frame_specs += [(f"class-targeted view: {r['class']}", DIR_CAPTURE / f"{r['view']}/rgb_f000.png") for r in class_visibility_rows]
media_frame_specs += [("sensor mosaic, path traced", DIR_CAPTURE / "mosaic_pt/rgb_f000.png"),
                      ("sensor mosaic, real time", DIR_CAPTURE / "mosaic_rt/rgb_f000.png"),
                      ("semantic colour variant", DIR_CAPTURE / "semantic_view/rgb_f000.png"),
                      ("material plates: gold and sunshield", DIR_CAPTURE / "material_plates/rgb_f000.png"),
                      ("safety-zone overlay", DIR_CAPTURE / "annotated_view/rgb_f000.png")]
media_frames = [(label, path) for label, path in media_frame_specs if path.exists()]
assert len(media_frames) >= MEDIA_MIN_FRAMES, \\
    f"the validation flipbook needs at least {MEDIA_MIN_FRAMES} source render(s) and this run wrote {len(media_frames)}; missing: " + \\
    ", ".join(str(p.relative_to(RUN_ROOT)) for _, p in media_frame_specs if not p.exists())
_flip_dir = Path(tempfile.mkdtemp(prefix=f"dt_p1_flipbook_{RUN_ID}_"))
for _index, (_label, _path) in enumerate(media_frames):
    _frame_fig, _frame_ax = plt.subplots(figsize=(MEDIA_FLIPBOOK_W / 100.0, MEDIA_FLIPBOOK_H / 100.0))
    _frame_ax.imshow(np.asarray(plt.imread(str(_path)))[..., :3])
    _frame_ax.set_title(f"{RUN_ID}  |  {_index + 1}/{len(media_frames)}  |  {_label}", fontsize=FONT_MED + 2)
    _frame_ax.axis("off")
    _frame_fig.savefig(_flip_dir / f"f{_index:03d}.png", dpi=100)
    plt.close(_frame_fig)
flipbook_mp4 = DIR_MEDIA / "validation_flipbook.mp4"
_flip_code, _flip_lines, _flip_timed_out = run_streamed(
    ["ffmpeg", "-y", "-framerate", str(MEDIA_FPS), "-i", str(_flip_dir / "f%03d.png"), "-c:v", "libx264",
     "-crf", str(MEDIA_CRF), "-preset", "slow", "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
     str(flipbook_mp4)], TOOL_TIMEOUT_S, label="ffmpeg_validation_flipbook")
assert not _flip_timed_out and _flip_code == 0 and flipbook_mp4.exists(), \\
    f"ffmpeg failed for the validation flipbook (exit {_flip_code}): " + " | ".join(_flip_lines[-4:])
flipbook_poster = DIR_MEDIA / "validation_flipbook_poster.png"
shutil.copy2(_flip_dir / "f000.png", flipbook_poster)
shutil.rmtree(_flip_dir, ignore_errors=True)
record_artifact(flipbook_mp4, producer="9.5 media", sources=[p for _, p in media_frames],
                note=f"validation flipbook: {len(media_frames)} labelled validation view(s) at {MEDIA_FPS} fps, crf {MEDIA_CRF}")
record_artifact(flipbook_poster, producer="9.5 media", sources=[media_frames[0][1]], note="validation flipbook poster frame")

# The bar reads the directory: what a run mode should deliver is declared, and what is on disk is measured against
# it. A zero-byte file counts as absent, because that is what an interrupted encode leaves behind.
media_expected = {"validation_flipbook.mp4": "validation flipbook, every run mode",
                  "validation_flipbook_poster.png": "flipbook poster frame, every run mode"}
if EXTENDED_VISUALS:
    media_expected.update({"hero_scene_check_model_a.png": "presentation hero composite",
                           "turntable_clean.mp4": "clean technical turntable master",
                           "turntable_annotated.mp4": "annotated turntable master"})
media_rows = [{"file": p.name, "megabytes": round(p.stat().st_size / 1024**2, 3),
               "kind": {".mp4": "video", ".png": "image", ".json": "sidecar"}.get(p.suffix, p.suffix.lstrip(".")),
               "expected_by": media_expected.get(p.name, "beside a declared deliverable")}
              for p in sorted(DIR_MEDIA.glob("*")) if p.is_file()]
media_missing = sorted(name for name in media_expected if not (DIR_MEDIA / name).exists() or (DIR_MEDIA / name).stat().st_size == 0)
media_delivery_state = "media_delivery_pass" if not media_missing else "media_delivery_fail"
media_report = {"run_id": RUN_ID, "run_mode": RUN_MODE, "extended_visuals": bool(EXTENDED_VISUALS),
                "expected": media_expected, "missing_or_empty": media_missing, "files": media_rows,
                "flipbook": {"frames": len(media_frames), "frames_floor": int(MEDIA_MIN_FRAMES), "fps": int(MEDIA_FPS), "crf": int(MEDIA_CRF),
                             "sources": [str(p.relative_to(RUN_ROOT)) for _, p in media_frames], "labels": [label for label, _ in media_frames]},
                "state": media_delivery_state}
atomic_write_text(DIR_MEDIA / "media_manifest.json", json.dumps(media_report, indent=2, default=str),
                  producer="9.5 media", sources=[flipbook_mp4, flipbook_poster])
assert media_delivery_state == "media_delivery_pass", f"outputs/media is missing a declared deliverable for run mode {RUN_MODE}: {media_missing}"
print(f"9.5.2 media set: {len(media_rows)} file(s), {sum(r['megabytes'] for r in media_rows):.1f} MB; flipbook {len(media_frames)} frame(s) at {MEDIA_FPS} fps; {media_delivery_state}")
display(dframe("media set", media_rows))
display(Video(str(flipbook_mp4), embed=True, width=720))
'''


def _media(nb):
    nb.insert_after('step_done("turntable_media", frames=TURNTABLE_FRAMES * 2',
                    [("markdown", MEDIA_MD), ("code", MEDIA_CELL)])


# --------------------------------------------------------------------------------------------- figure bar

FIGURE_BAR_MD = '''## 9.9 Figure Publication Bar

Every figure this run drew is scored against the publication bar declared in section 5.1.1: a plot or a table ships
the vector companion its kind promises, no raster exceeds `FIG_MAX_MPIX`, the three caption fields are present, and
the figure was drawn under this run's style hash rather than a stale one from a resumed step. The ledger it produces
is what the review report's captions are generated from, so a caption cannot drift from the figure above it. The
required-figure list is checked at close-out, once the state matrix and the compute charts exist.
'''

FIGURE_BAR_CELL = '''TEL.set_phase("9.9 figure audit")
figure_publication = figure_audit()
figure_publication_state = figure_publication["state"]
figure_ledger_path = DIR_REPORTS / "figure_ledger.csv"
figure_ledger_df = dframe("figure ledger", [{k: v for k, v in row.items() if k != "size_in"} for row in figure_publication["rows"]])
atomic_write_text(figure_ledger_path, figure_ledger_df.to_pandas().to_csv(index=False), producer="9.9 figures")
atomic_write_text(DIR_REPORTS / "figure_publication.json", json.dumps(figure_publication, indent=2, default=str),
                  producer="9.9 figures", sources=[figure_ledger_path])
assert figure_publication_state == "figure_publication_pass", \\
    "figures fall short of the publication bar declared in 5.1.1:\\n  " + "\\n  ".join(figure_publication["problems"])
print(f"9.9 Figure Publication Bar: {figure_publication['figures']} figure(s), {figure_publication['vector']} with a vector companion, "
      f"largest raster {figure_publication['megapixels_max']} MPix against {FIG_MAX_MPIX}, style {figure_publication['style_sha']}; {figure_publication_state}")
display(figure_ledger_df)
'''


def _figure_bar(nb):
    nb.insert_after("kit_clean_start_state = ", [("markdown", FIGURE_BAR_MD), ("code", FIGURE_BAR_CELL)])


# --------------------------------------------------------------------------------------------- state matrix figure

MATRIX_MD = '''### 11.4.1 The State Matrix As A Figure

The review report opened on a bullet list of state names, which is the one table a reader wants at a glance and the
one thing a page-one layout should carry. The same state graph is typeset here as a figure so it can be page one of
the PDF and stand on its own in a slide: each release-required state is shaded by whether its measured value is the
required one, and the states packaging decides are marked as such rather than left looking unmet.
'''

MATRIX_CELL = '''# The figure is generated from STATE_VECTOR, so it cannot disagree with the table beside it or with the report that
# embeds it. Height follows the row count rather than a fixed figure size: a state added to the graph widens the
# figure by one row instead of squeezing thirteen rows into twelve rows of space.
matrix_rows = [[row["state"], md_cell(row["value"], 46), row.get("decided_by", "evidence only"),
                md_cell(row.get("required") or "not a gate: evidence only", 34)] for row in STATE_VECTOR]
matrix_status = ["evidence" if not row.get("required") else
                ("deferred" if row["state"] in PACKAGING_DECIDED else ("holds" if row["value"] == row["required"] else "open"))
                for row in STATE_VECTOR]
matrix_required = [row for row in STATE_VECTOR if row.get("required")]
matrix_holding = sum(1 for row, status in zip(STATE_VECTOR, matrix_status) if status == "holds")
fig, ax = plt.subplots(figsize=(FIG_W_MED, 0.34 * (len(matrix_rows) + 4)))
ax.axis("off")
ax.grid(False)
matrix_table = ax.table(cellText=matrix_rows, colLabels=["state", "measured value", "decided by", "release requires"],
                        cellLoc="left", colLoc="left", loc="center", colWidths=[0.20, 0.38, 0.14, 0.28])
matrix_table.auto_set_font_size(False)
matrix_table.set_fontsize(FONT_SMALL)
matrix_table.scale(1.0, 1.5)
for (_row, _col), _cell in matrix_table.get_celld().items():
    _cell.set_edgecolor("#d9d9d9")
    _cell.set_linewidth(0.6)
    if _row == 0:
        _cell.set_text_props(weight="bold")
        _cell.set_facecolor("#f0f0f0")
    else:
        _cell.set_facecolor({"holds": "#eef7e2", "open": "#fdeceb", "deferred": "#fff6e0", "evidence": "#f4f4f4"}[matrix_status[_row - 1]])
ax.set_title(f"Technical state matrix, run {RUN_ID} ({RUN_MODE}): {matrix_holding} of {len(matrix_required)} release-required state(s) hold at notebook exit, "
             f"{len(PACKAGING_DECIDED)} deferred to packaging; open acceptance rows {', '.join(blockers) if blockers else 'none'}", fontsize=FONT_MED, pad=12)
save_fig(fig, "state_matrix.png", data={"states": STATE_VECTOR, "status": dict(zip([r["state"] for r in STATE_VECTOR], matrix_status)),
                                        "release_required_holding": matrix_holding,
                                        "release_required": len(matrix_required), "open_rows": blockers}, kind="table",
         decides="which technical states this run's evidence supports, which of them the release gate requires, and which are still open at notebook exit.",
         bar=f"every release-required state at its required value; {matrix_holding} of {len(matrix_required)} hold here and packaging decides the remainder",
         samples=f"{len(STATE_VECTOR)} state(s), {len(acceptance_rows)} acceptance row(s), {len(blockers)} open row(s)")
plt.show()
'''


def _state_matrix(nb):
    nb.insert_after("display(state_df)\ndisplay(acceptance_df)", [("markdown", MATRIX_MD), ("code", MATRIX_CELL)])


# --------------------------------------------------------------------------------------------- states

def _states(nb):
    """The two new bars join the measured values, the state graph and the acceptance rows."""
    nb.sub('''    "kit_clean_start": kit_clean_start_state,
}''',
           '''    "kit_clean_start": kit_clean_start_state,
    "figure_publication": figure_publication_state,
    "media_delivery": media_delivery_state,
}''')
    nb.sub('''    {"state": "kit_clean_start", "required": "kit_clean_start_pass", "decided_by": "notebook",''',
           '''    {"state": "figure_publication", "required": "figure_publication_pass", "decided_by": "notebook", "value": MEASURED_STATE_VALUES["figure_publication"], "evidence": f"{figure_publication['figures']} figure(s) under one style ({figure_publication['style_sha']}), {figure_publication['vector']} with a vector companion, largest raster {figure_publication['megapixels_max']} MPix against {FIG_MAX_MPIX}; every figure carries the metric it decides, its bar and its sample count in reports/figure_ledger.csv"},
    {"state": "media_delivery", "required": "media_delivery_pass", "decided_by": "notebook", "value": MEASURED_STATE_VALUES["media_delivery"], "evidence": f"{len(media_rows)} file(s) in outputs/media for run mode {RUN_MODE}: a {len(media_frames)}-frame validation flipbook at {MEDIA_FPS} fps with its poster" + (f", the presentation hero and {sum(1 for r in media_rows if r['file'].startswith('turntable') and r['kind'] == 'video')} turntable master(s)" if EXTENDED_VISUALS else " (the presentation lane is out of scope for this run mode)")},
    {"state": "kit_clean_start", "required": "kit_clean_start_pass", "decided_by": "notebook",''')
    nb.sub('''    "backend_dispatch": ["W2-N"], "contract_rules": ["W2-B"], "kit_clean_start": ["W2-R"],''',
           '''    "backend_dispatch": ["W2-N"], "contract_rules": ["W2-B"], "kit_clean_start": ["W2-R"],
    "figure_publication": ["W2-S"], "media_delivery": ["W2-S"],''')
    nb.sub('''    {"id": "W2-R", "tier": "release",''',
           '''    {"id": "W2-S", "tier": "release", "criterion": f"every figure in the deliverable is drawn under one declared style, states the metric it decides with that metric's bar and sample count, ships a vector companion when it is a plot or a table, stays under {FIG_MAX_MPIX} megapixels as a raster, and outputs/media carries this run mode's declared media set",
     "plan_ref": "notebook-local addition (review-driven): the review found seven-point titles, a 5.4-megapixel raster of a line drawing, colliding labels on two charts, vector companions for 7 of 23 figures, and an empty outputs/media beside a step that reported success",
     "evidence": "reports/figure_ledger.csv, reports/figure_publication.json, outputs/figures/*.svg, outputs/media/media_manifest.json, figures/state_matrix.png",
     "measured": f"{figure_publication['figures']} figure(s), {figure_publication['vector']} vector companion(s), largest raster {figure_publication['megapixels_max']} MPix, style {figure_publication['style_sha']}; {len(media_rows)} media file(s) including a {len(media_frames)}-frame validation flipbook; missing media {media_missing or 'none'}",
     "status": "pass" if MEASURED_STATE_VALUES["figure_publication"] == "figure_publication_pass" and MEASURED_STATE_VALUES["media_delivery"] == "media_delivery_pass" else "fail", "owner": "Sarthak"},
    {"id": "W2-R", "tier": "release",''')


# --------------------------------------------------------------------------------------------- reports

REPORT_PREAMBLE = '''# Close-out figure audit. At the 9.9 bar four of the required figures did not exist yet (the state matrix, the two
# compute charts and the dispatch chart), so the required set is decided here, where the run is complete and the
# report is about to embed it. A figure the report needs and the run never wrote fails here rather than shipping a
# broken image in the deliverable.
figures_final = figure_audit(required=REVIEW_REQUIRED_FIG_LIST)
assert figures_final["state"] == "figure_publication_pass", "figures fall short of the publication bar at close-out:\\n  " + "\\n  ".join(
    figures_final["problems"] + [f"required figure never written by this run: {name}" for name in figures_final["missing_required"]])
atomic_write_text(DIR_REPORTS / "figure_publication_closeout.json", json.dumps(figures_final, indent=2, default=str),
                  producer="14.2 reports", sources=[DIR_REPORTS / "figure_ledger.csv"],
                  note="the same audit as the 9.9 bar, re-scored over the complete figure set including the four figures that did not exist yet at the bar")

# The state matrix is the one table a reader opens the report for, so it is typeset as a table on page one instead of
# as a bullet list, with the release column saying what each state is measured against.
state_matrix_table = md_table(
    ["state", "measured value", "release requires", "decided by", "holds"],
    [[row["state"], row["value"], row.get("required") or "evidence only, not a gate", row.get("decided_by", "notebook"),
      ("n/a" if not row.get("required") else ("deferred to packaging" if row["state"] in PACKAGING_DECIDED else ("yes" if row["value"] == row["required"] else "NO")))]
     for row in STATE_VECTOR], widths=[34, 46, 46, 22, 22])
open_rows_table = md_table(["id", "tier", "status", "owner", "what is open"],
                           [[r["id"], r["tier"], r["status"], r["owner"], r["measured"]] for r in open_bars] or [["none", "-", "-", "-", "every acceptance row passes"]],
                           widths=[8, 14, 12, 12, 150])
figure_inventory_table = md_table(["figure", "kind", "decides", "bar", "samples"],
                                  [[r["figure"], r["kind"], r["decides"], r["bar"], r["samples"]] for r in figures_final["rows"]],
                                  widths=[34, 8, 130, 90, 70])
media_table = md_table(["file", "kind", "MB", "expected because"], [[r["file"], r["kind"], f"{r['megabytes']:.2f}", r["expected_by"]] for r in media_rows], widths=[40, 10, 8, 60])

report_figure_seq = []

def report_figure(name):
    """One embedded figure with the caption the figure itself was saved with, numbered as the report embeds it."""
    report_figure_seq.append(name)
    return f"{figure_ref(name)}\\n\\n{figure_caption(name, f'Figure {len(report_figure_seq)}')}"

report_inline_figs = ["state_matrix.png", "scale_residuals.png", "class_targeted_views.png", "persistent_render_sweep.png",
                      "compute_usage_timeseries.png"] + (["hero_frame.png"] if EXTENDED_VISUALS else [])
report_appendix_figs = [name for name in REVIEW_REQUIRED_FIG_LIST if name not in report_inline_figs]
report_appendix_figs += [name for name in ("illustrative_render_mode_comparison.png", "semantic_closeups.png", "texture_gallery.png",
                                           "roughness_calibration.png", "radiometric_response.png", "ephemeris_overview.png", "mdl_pair.png",
                                           "compute_usage_per_section.png", "taxonomy_evidence.png", "instance_visibility.png")
                         if any(row["figure"] == name for row in FIGURE_LEDGER) and name not in report_appendix_figs and name not in report_inline_figs]

'''

REPORT_HEAD_OLD = '''hero_image_line = "![hero](../media/hero_scene_check_model_a.png)" if EXTENDED_VISUALS else "Presentation hero deferred to the extended_visuals profile; validation visuals below are the scientific record."
review_report_md = f"""# Digital Twin Phase 1 Technical Review Report

## Technical State Matrix

{chr(10).join(f"- **{r['state']}:** {r['value']}" for r in STATE_VECTOR)}

**Release gate at notebook exit:** {sum(1 for r in gate_states if r['holds'])}/{len(gate_states)} required states hold; packaging decides the rest and finalizes the gate beside the bundle.

**Top blockers:** {'; '.join(f"{r['id']} ({r['status']})" for r in acceptance_rows if r['status'] not in ('pass',)) or 'none'}.

![](../figures/registry_coverage.svg)

## 1. Scope and Identity'''

REPORT_HEAD_NEW = '''hero_image_line = (report_figure("hero_frame.png") if EXTENDED_VISUALS
                   else f"The presentation lane is out of scope for {RUN_MODE} mode; the validation media set is this run's visual record.")
media_line = (f"**Media.** `outputs/media/validation_flipbook.mp4`: {len(media_frames)} labelled validation view(s) at {MEDIA_FPS} frames a second, "
              f"poster frame `validation_flipbook_poster.png`, sources listed in `outputs/media/media_manifest.json`"
              + (f"; presentation hero and {sum(1 for r in media_rows if r['kind'] == 'video' and r['file'].startswith('turntable'))} turntable master(s) beside it." if EXTENDED_VISUALS else "."))
review_report_md = f"""# Digital Twin Phase 1 Technical Review Report

**Run {RUN_ID}** ({RUN_MODE} mode, {GPU_PROFILE} GPU profile, seed {GLOBAL_SEED}) on {socket.gethostname()}, elapsed {RESULTS['elapsed_s']}s. Plan revision {PLAN_REVISION} (sha256 {PLAN_SHA256_EXPECTED[:16]}, {PLAN_HASH_STATE}); config {CONFIG_HASH[:16]}; notebook source {NOTEBOOK_SRC_SHA[:16]}.

**Release gate at notebook exit:** {sum(1 for r in gate_states if r['holds'])} of {len(gate_states)} required state(s) hold and {len(PACKAGING_DECIDED)} are deferred to packaging, which finalizes the gate beside the bundle. **Open rows:** {'; '.join(f"{r['id']} ({r['tier']}, {r['status']})" for r in open_bars) or 'none'}.

### Technical State Matrix

{state_matrix_table}

### Open Bars At Notebook Exit

{open_rows_table}

<div class="page-break"></div>

{report_figure("state_matrix.png")}

## 1. Scope and Identity'''

REPORT_BODY_EDITS = [
    ('''{hero_image_line}

## 2. Plan-to-Execution Status''',
     '''{hero_image_line}

{media_line}

## 2. Plan-to-Execution Status'''),
    ('''![scale residuals](../figures/scale_residuals.png)

Figure: landmark residuals at the best fit with the tolerance band, and the per-axis fit with each axis's leverage (sidecar outputs/reports/scale_analysis.json).''',
     '''{report_figure("scale_residuals.png")}'''),
    ('''![class targeted views](../figures/class_targeted_views.png)

Figure: one framed render per instanced class with measured occupancy and instance separability (sidecar outputs/reports/class_visibility.json).''',
     '''{report_figure("class_targeted_views.png")}'''),
    ('''![render sweep](../figures/persistent_render_sweep.png)

Figure: isolated spp sweep with bootstrap confidence intervals ({caption}, sidecar outputs/reports/persistent_render_sweep.json).''',
     '''{report_figure("persistent_render_sweep.png")}'''),
    ('''![compute](../figures/compute_usage_timeseries.png)

Figure: job-attributed use and capacity-normalized host pressure ({caption}, sidecar outputs/figures/compute_usage_timeseries.png.sidecar.json).''',
     '''{report_figure("compute_usage_timeseries.png")}'''),
    ('''## 13. Visual Evidence Appendix

![sensor mosaic](../figures/sensor_mosaic.png)

Figure: multi-view sensor mosaic ({caption}, sidecar outputs/figures/sensor_mosaic.png.sidecar.json).

![baseline frames](../figures/render_baseline_frames.png)

Figure: validation renders with image quality gates ({caption}, sidecar outputs/figures/render_baseline_frames.png.sidecar.json).

![render mode comparison](../figures/illustrative_render_mode_comparison.png)

Figure: illustrative render-mode comparison, not an autonomy or reliability measurement ({caption}, sidecar outputs/reports/illustrative_render_mode_comparison.json).

![provenance](../figures/provenance_graph.png)

Figure: provenance DAG with registry checks ({caption}, sidecar outputs/figures/provenance_graph.png.sidecar.json).
"""''',
     '''<div class="page-break"></div>

## 13. Visual Evidence Appendix

Every figure is this run's own output, drawn under one style ({figures_final['style_sha']}) and embedded as its vector companion where the kind carries one. Each caption names what the figure decides, the bar that decision is measured against, and the samples behind it, taken from `outputs/reports/figure_ledger.csv` rather than written beside the figure by hand.

{(chr(10) * 2).join(report_figure(name) for name in report_appendix_figs)}
"""'''),
]

REPORT_TAIL_OLD = '''atomic_write_text(DIR_REPORTS / "review_report.md", review_report_md, sources=[results_json_path])'''

REPORT_TAIL_NEW = '''# What the report embeds is checked against what the run wrote, in both directions: every required figure has to
# appear, and every embedded path has to exist. A review PDF with a broken image is a defect the reader finds.
report_embedded = re.findall(r"!\\[[^\\]]*\\]\\(\\.\\./figures/([^)\\s]+)\\)", review_report_md)
report_missing = [name for name in REVIEW_REQUIRED_FIG_LIST if (figure_row(name)["vector"] or name) not in report_embedded]
assert not report_missing, f"the review report must embed every required figure and misses {report_missing}"
report_absent = sorted({name for name in report_embedded if not (DIR_FIGS / name).exists()})
assert not report_absent, f"the review report embeds figure(s) this run did not write: {report_absent}"
atomic_write_text(DIR_REPORTS / "review_report.md", review_report_md, sources=[results_json_path] + [DIR_FIGS / name for name in sorted(set(report_embedded))])
print(f"14.2 review report: {len(review_report_md.split(chr(10)))} line(s), {len(report_figure_seq)} numbered figure(s) "
      f"({sum(1 for name in report_figure_seq if figure_row(name)['vector'])} embedded as vector), state matrix and open rows on page 1")'''

EXEC_REPORT_OLD = '''## Experiments

{experiment_lines}
"""'''

EXEC_REPORT_NEW = '''## Experiments

{experiment_lines}

## Figures

Every figure this run wrote, with the metric it decides, that metric's bar, and its sample count. Style {figures_final['style_sha']}; {figures_final['vector']} of {figures_final['figures']} carry a vector companion, largest raster {figures_final['megapixels_max']} megapixels against a {FIG_MAX_MPIX} ceiling.

{figure_inventory_table}

## Media

{media_table}
"""'''


def _reports(nb):
    """The two reports are generated from the ledger and the state graph rather than from remembered captions."""
    nb.sub('execution_report_md = f"""# Phase 1 Execution Report (run {RUN_ID})',
           REPORT_PREAMBLE + 'execution_report_md = f"""# Phase 1 Execution Report (run {RUN_ID})')
    nb.sub('caption = f"run {RUN_ID}, config {CONFIG_HASH[:12]}"\n', "")
    nb.sub(REPORT_HEAD_OLD, REPORT_HEAD_NEW)
    for old, new in REPORT_BODY_EDITS:
        nb.sub(old, new)
    nb.sub(EXEC_REPORT_OLD, EXEC_REPORT_NEW)
    nb.sub(REPORT_TAIL_OLD, REPORT_TAIL_NEW)


# --------------------------------------------------------------------------------------------- pdf styling

CSS_OLD = '''ul { padding-left: 16px; }
li { margin-bottom: 3px; page-break-inside: avoid; }
img { max-width: 100%; page-break-inside: avoid; }
p, li { orphans: 3; widows: 3; }
"""'''

CSS_NEW = '''ul { padding-left: 16px; }
li { margin-bottom: 3px; page-break-inside: avoid; }
/* A figure is capped at roughly two thirds of the text height so its caption stays on the same page as the figure,
   which is what makes a generated caption worth generating. */
img { max-width: 100%; max-height: 160mm; page-break-inside: avoid; }
p, li { orphans: 3; widows: 3; }
/* The state matrix and the figure inventory are tables rather than bullet lists, so the stylesheet has to render a
   table: full width, hairline rules, a header that reads as one, and rows that do not split across a page. */
table { border-collapse: collapse; width: 100%; font-size: 8.6px; margin: 5px 0 9px 0; }
th { background: #1d2a10; color: #cbe89a; text-align: left; font-weight: 600; border-bottom: 1px solid #76b900; }
th, td { padding: 2.5px 5px; border-bottom: 1px solid #2c2c2c; vertical-align: top; }
tr { page-break-inside: avoid; }
tbody tr:nth-child(even) { background: #181818; }
.page-break { page-break-after: always; }
"""'''


def _pdf_css(nb):
    nb.sub(CSS_OLD, CSS_NEW)


# --------------------------------------------------------------------------------------------- apply

def apply(nb):
    _knobs(nb)
    _style_cell(nb)
    _save_fig(nb)
    _call_sites(nb)
    _defects(nb)
    _phases_and_sections(nb)
    _move_kit_section(nb)
    _media(nb)
    _figure_bar(nb)
    _state_matrix(nb)
    _ckpt(nb)
    _states(nb)
    _deliverables(nb)
    _reports(nb)
    _report_sections(nb)
    _pdf_css(nb)
    _anchor_and_toc(nb)


def _ckpt(nb):
    """The media set reads the baseline launch rows, so a resumed render baseline has to restore them."""
    nb.sub('''    "render_baseline": [
        "persistent_rows",''',
           '''    "render_baseline": [
        "baseline_rows",
        "persistent_rows",''')


REPORT_SECTION_FIXES = [
    ("## 8b. Component Instances", "## 9. Component Instances"),
    ("## 9. Render Latency Distributions", "## 10. Render Latency Distributions"),
    ("## 10. Compute and Resources", "## 11. Compute and Resources"),
    ("## 11. Reproducibility and Artifacts", "## 12. Reproducibility and Artifacts"),
    ("## 12. Required Next Actions", "## 13. Required Next Actions"),
    ("## 13. Visual Evidence Appendix", "## 14. Visual Evidence Appendix"),
]


def _report_sections(nb):
    """The review report's own numbering: an `8b` between 8 and 9 is the same drift the notebook headings had."""
    for old, new in reversed(REPORT_SECTION_FIXES):
        nb.sub(old, new)


DELIVERABLES_OLD = '''    "outputs/ephemeris/jwst_ephemeris_sun.parquet",
    "outputs/ephemeris/jwst_ephemeris_earth.parquet",
]'''

DELIVERABLES_NEW = '''    "outputs/ephemeris/jwst_ephemeris_sun.parquet",
    "outputs/ephemeris/jwst_ephemeris_earth.parquet",
    "outputs/reports/figure_ledger.csv",
    "outputs/reports/figure_publication.json",
    "outputs/figures/state_matrix.svg",
    "outputs/media/validation_flipbook.mp4",
    "outputs/media/media_manifest.json",
]'''

PRODUCERS_OLD = '''"outputs/renders": "9.1 render baseline", "outputs/logs": "13 telemetry", "outputs/media": "9.4 media"'''
PRODUCERS_NEW = '''"outputs/renders": "8.3 render baseline", "outputs/logs": "13 telemetry", "outputs/media": "9.5 media"'''


def _deliverables(nb):
    """The two new products are deliverables the manifest validates by provenance, like every other product."""
    nb.sub(DELIVERABLES_OLD, DELIVERABLES_NEW)
    nb.sub(PRODUCERS_OLD, PRODUCERS_NEW)
