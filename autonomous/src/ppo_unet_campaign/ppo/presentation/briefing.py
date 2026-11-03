"""Rebuild the public briefing from portable, hash-verified inputs; CPU only.

Run with --data pointing to first-iteration/briefing-data.json and --output
pointing to a new directory. No models, network calls or simulation are used.
"""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
from PIL import Image as PIL
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image, Spacer, PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon
import fitz

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
data = json.loads(args.data.read_bytes())
assert data["schema"] == "jwst-public-briefing-v1"
assert len(data["cells"]) == 8
assert {(c["seed"],c["training_domain"],c["evaluation_domain"]) for c in data["cells"]} == {
    (seed,train,target) for seed in [50,51] for train in ["raster","pt"] for target in ["raster","pt"]}
root = args.data.resolve().parent
image_paths = {}
for name, ref in data["images"].items():
    path = (root/ref["path"]).resolve()
    assert path.is_relative_to(root)
    assert path.stat().st_size == ref["bytes"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ref["sha256"]
    image_paths[name] = path
OUT = args.output.resolve()
assert not OUT.exists(), "Use a new output directory"
OUT.mkdir(parents=True)
PDF = OUT/"JWST-inspection-and-image-guided-flight.pdf"
NAVY, TEAL, BLUE = "#102b44", "#087f8c", "#7798b2"
plt.rcParams.update({"font.family": "Arial", "font.size": 11.5,
                    "text.color": "#243b4b", "axes.labelcolor": "#243b4b",
                    "xtick.color": "#243b4b", "ytick.color": "#243b4b",
                    "axes.spines.top": False, "axes.spines.right": False,
                    "axes.spines.left": False, "axes.edgecolor": "#bac7cf",
                    "savefig.facecolor": "white"})
cells = data["cells"]
def vals(train, target, cid=None):
    cs = [c for c in cells if c["training_domain"] == train and c["evaluation_domain"] == target]
    return np.array([100 * (c["core_IoU"] if cid is None else next(m["IoU"] for m in c["class_metrics"] if m["class_id"] == cid)) for c in cs])

fig, ax = plt.subplots(figsize=(8, 3.05))
fig.subplots_adjust(left=.28, right=.95, top=.93, bottom=.20)
for y, train, target in [(4, "raster", "raster"), (3, "pt", "raster"), (1, "raster", "pt"), (0, "pt", "pt")]:
    v = vals(train, target)
    ax.barh(y, v.mean(), .58, color=BLUE if train == "raster" else TEAL)
    ax.text(v.mean()+1.8, y, f"{v.mean():.1f}%", va="center", fontsize=13, color=NAVY, weight="bold")
ax.set_yticks([3.5, .5], ["Test on\nrasterized images", "Test on\npath-traced images"], fontsize=12)
ax.tick_params(axis="y", length=0, pad=14)
ax.set_xlim(0, 50)
ax.set_xticks([0, 10, 20, 30, 40, 50])
ax.set_xlabel("Core component overlap (IoU, %)  |  Higher is better", fontsize=11.5)
ax.grid(axis="x", alpha=.16)
ax.set_axisbelow(True)
fig.savefig(OUT / "transfer-bars.png", dpi=230)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.15))
fig.subplots_adjust(left=.23, right=.96, top=.96, bottom=.19)
friendly = ["Main mirror", "Support structure", "Sunshield", "Spacecraft bus", "Solar array", "Antenna", "Sensors", "Insulation"]
for off, train, color in [(-.17, "raster", BLUE), (.17, "pt", TEAL)]:
    means = np.array([vals(train, "pt", cid).mean() for cid in range(1, 9)])
    ax.barh(np.arange(8)+off, means, .30, color=color)
ax.set_yticks(np.arange(8), friendly, fontsize=11.5)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Per-component overlap on path-traced images (IoU, %)", fontsize=11.5)
ax.grid(axis="x", alpha=.16)
ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
fig.savefig(OUT / "component-bars.png", dpi=230)
plt.close(fig)

styles = {
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=25, leading=29, textColor=colors.HexColor(NAVY), spaceAfter=14),
    "head": ParagraphStyle("head", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=colors.HexColor(NAVY), spaceBefore=4, spaceAfter=8),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=10.6, leading=15, textColor=colors.HexColor("#243b4b"), spaceAfter=10),
    "caption": ParagraphStyle("caption", fontName="Helvetica", fontSize=9.2, leading=12.5, textColor=colors.HexColor("#526878"), spaceBefore=4, spaceAfter=10),
    "table": ParagraphStyle("table", fontName="Helvetica", fontSize=10.6, leading=15, textColor=colors.HexColor("#243b4b")),
    "tablehead": ParagraphStyle("tablehead", fontName="Helvetica-Bold", fontSize=10.6, leading=15, textColor=colors.HexColor(NAVY)),
    "kicker": ParagraphStyle("kicker", fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=colors.HexColor(TEAL), spaceAfter=8),
}
def p(text, style="body"):
    return Paragraph(text, styles[style])
def img(path, width, maxheight=1000):
    path = Path(path["path"]) if isinstance(path, dict) else Path(path)
    with PIL.open(path) as im:
        w, h = im.size
    s = min(width / w, maxheight / h)
    return Image(str(path), width=w*s, height=h*s)
def tab(rows, widths):
    t = Table([[p(str(v), "tablehead" if i == 0 else "table") for v in row] for i, row in enumerate(rows)], colWidths=widths)
    t.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "TOP"), ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#eaf1f5")),
                           ("LINEBELOW", (0,0), (-1,-1), .4, colors.HexColor("#d3dfe6")), ("TOPPADDING", (0,0), (-1,-1), 7),
                           ("BOTTOMPADDING", (0,0), (-1,-1), 4)]))
    return t
def legend():
    d = Drawing(515, 23)
    for x, color, text in [(0, BLUE, "Trained on rasterized images"), (264, TEAL, "Trained on path-traced images")]:
        d.add(Rect(x, 7, 12, 10, fillColor=colors.HexColor(color), strokeColor=None))
        d.add(String(x+18, 8, text, fontName="Helvetica", fontSize=10, fillColor=colors.HexColor(NAVY)))
    return d
def flow():
    d = Drawing(515, 75)
    labels = [("Camera", "images"), ("Estimated", "position / attitude"), ("PPO", "inspection decision"), ("Motion", "controller")]
    for i, (a,b) in enumerate(labels):
        x = i*133
        d.add(Rect(x, 17, 116, 50, rx=6, ry=6, fillColor=colors.HexColor("#eaf4f5"), strokeColor=colors.HexColor("#c5dde0")))
        d.add(String(x+58, 47, a, textAnchor="middle", fontName="Helvetica-Bold", fontSize=10, fillColor=colors.HexColor(NAVY)))
        d.add(String(x+58, 31, b, textAnchor="middle", fontName="Helvetica", fontSize=9.2, fillColor=colors.HexColor(NAVY)))
        if i < 3:
            d.add(Line(x+118,42,x+130,42,strokeColor=colors.HexColor(TEAL)))
            d.add(Polygon([x+130,42,x+125,45,x+125,39],fillColor=colors.HexColor(TEAL),strokeColor=None))
    return d

story = []
def add(*items): story.extend(items)
flight = data["original_flight"]
add(p("JWST INSPECTION  /  FIRST ITERATION  /  OCTOBER 2026", "kicker"),
    p("Autonomous inspection:<br/>learning where to look", "title"),
    p("A spacecraft inspector needs to do two things well: move around its target safely, and understand the images it collects. This project brings those capabilities together in a simulation of the James Webb Space Telescope (JWST)."),
    p("This first iteration demonstrates a completed PPO-guided inspection mission and measures how component recognition changes between rasterized and path-traced images. PPO is a reinforcement-learning method: here, it selects inspection views and mission actions, while a motion controller executes the flight."),
    tab([["Images captured", "Route travelled", "Return to start"], ["63", f"{flight['path_length_m']:.1f} m", f"Within {flight['home_error_m']:.2f} m"]], [171,172,172]),
    Spacer(1,10), img(image_paths["flight"], 515, 272),
    p("Recorded simulated flight. Yellow dots mark image captures along the route. The route display is schematic; the illustrative Milky Way background is credited to ESO/S. Brunier (CC BY 4.0).", "caption"),
    p("A complete inspection sequence", "head"),
    p(f"The craft collected images around the mirror assembly, sunshield, spacecraft bus and support structures, met the mission's defined inspection targets, and returned home. The simulated mission lasted {flight['mission_time_s']/60:.1f} minutes with zero recorded contacts."),
    p("The next question is whether visual changes alter what the inspector recognizes. The following pages show the paired-image experiment, its results, and the path to image-controlled flight."),
    PageBreak())

add(p("MEASURING THE RASTER-TO-PATH-TRACING GAP", "kicker"),
    p("Same view. Different light.", "title"),
    p("Rasterization creates an image by projecting and shading visible surfaces. Path tracing simulates light paths, producing different shadows and reflections. The raster-to-path-tracing (R2P) gap measures how recognition changes when the rendering method changes."),
    tab([["Rasterization", "Path tracing"]], [257.5,257.5]),
    Table([[img(image_paths["raster"],253),img(image_paths["pt"],253)]], colWidths=[257.5,257.5],
          style=[("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0)]),
    p("Paired test view 86, shown at its original exposure. This well-lit example was chosen for visual clarity; the results include every test view, including shadowed views.", "caption"),
    Spacer(1,3),
    Table([[img(image_paths["reference"],166), [
        p("What is the ground truth?", "head"),
        p("The reference is a component map generated from the labelled 3D model. Each pixel identifies a part of JWST. Both rendered images are scored against this same map."),
        p("The U-Net predicts a component label for each pixel. Comparing its prediction with the reference tells us how much of each component it recognized. The path-traced image is an input, not the answer.")
    ]]], colWidths=[180,335], style=[("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),0)]),
    p("Reference colours: yellow = mirror; red = support structure; blue = sunshield; pink = spacecraft bus; green = solar array. Other component labels are retained in the evidence viewer.", "caption"),
    p("A matched comparison", "head"),
    p("We trained fresh U-Nets on each image type using the same camera views, labels and training budget. Each model was then tested on both image types: four train/test combinations, repeated in two matched runs."),
    p("Per image type: 65 training views, 20 development views for model selection, and 20 held-out test views. Each run used 30 training epochs. All test views contribute to the reported scores."),
    PageBreak())

add(p("RECOGNITION RESULTS", "kicker"),
    p("Training images affect transfer", "title"),
    p("On path-traced test images, path-tracing training increased the mean core recognition score from 16.5% to 33.2%: a 16.7 percentage-point gain. The core score averages the mirror, sunshield and spacecraft bus."),
    legend(), img(OUT/"transfer-bars.png",515),
    p("IoU measures overlap between predicted and labelled component regions: 100% means a perfect match. Bars show the mean of two matched runs, with every held-out test view included.", "caption"),
    p("Where the improvement comes from", "head"),
    img(OUT/"component-bars.png",515),
    p("Path-tracing training helps several components on path-traced images, particularly the mirror and support structure. The spacecraft bus and smaller components remain priorities for improvement: bus IoU averages 7.1%; antenna and sensor IoU are zero."),
    p("Results vary between runs. On path-traced tests, the core gain was +21.0 and +12.5 points. Sunshield recognition declined in one run, and path-tracing training did not improve the average score on rasterized images."),
    p("Interpretation: matching training imagery to the intended visual conditions helps in this controlled study. Neither renderer is universally easier for recognition."),
    PageBreak())

add(p("NEXT ITERATION", "kicker"),
    p("Let the images drive the flight", "title"),
    p("The main next step is vision-based navigation: camera images should help determine where the inspector is and what it does next. This follows Option A in the Group 2 / Group 3 comparison, building on the perception-replay work described as Option B."),
    flow(),
    p("The current policy receives numerical navigation and inspection information. The proposed change is to estimate position and orientation from camera images, then use those estimates in the flight loop."),
    p("1. Connect perception to navigation", "head"),
    p("Add an image-to-pose model, or a keypoint model with geometric pose solving, using agreed camera calibration and coordinate frames. Keep U-Net for identifying components and inspection progress. Check pose error and uncertainty before flight integration."),
    p("2. Fly the full loop", "head"),
    p("Run complete inspection missions with image-derived position and orientation feeding the estimator and PPO policy. Include low-confidence handling, recovery and safe return. Compare against the current numerical-state baseline under matched starting conditions."),
    p("3. Measure the gap in mission outcomes", "head"),
    p("Repeat matched flights with rasterized and path-traced camera inputs. Measure pose error, route length, inspection coverage, safety violations and return success. This moves the R2P comparison from image recognition to its effect on the mission."),
    p("What this first iteration supports", "head"),
    p("The evidence combines a completed simulated inspection flight, a controlled rendering-and-recognition study, and a fixed-route decision replay. In the replay, switching rasterized and path-traced inputs changed 9 to 30 of 127 proposed actions across the four models. Executing image-controlled flights is the next validation step."),
    p("The scene uses shared material and lighting approximations. Its image-stability checks support this comparison, rather than physical radiometric validation. Two training runs and shifted test distances provide an initial transfer result; real-camera validation and broader generalization remain future work. Inspection targets cover defined samples of major components, rather than every spacecraft surface or defect detection."))

def footer(c, doc):
    c.setStrokeColor(colors.HexColor("#d3dfe6"))
    c.line(40,34,555,34)
    c.setFont("Helvetica",8)
    c.setFillColor(colors.HexColor("#526878"))
    c.drawString(40,22,"JWST-Inspect  |  Simulated mission and controlled recognition study")
    c.drawRightString(555,22,str(doc.page))

SimpleDocTemplate(str(PDF),pagesize=A4,leftMargin=40,rightMargin=40,topMargin=34,bottomMargin=47).build(story,onFirstPage=footer,onLaterPages=footer)
doc = fitz.open(PDF)
assert len(doc)==4, f"Expected 4 pages, got {len(doc)}"
for i, page in enumerate(doc):
    page.get_pixmap(matrix=fitz.Matrix(1.5,1.5)).save(OUT/f"page-{i+1}.png")
(OUT/"report-text.txt").write_text("\n".join(page.get_text() for page in doc),encoding="utf-8")
print(json.dumps({"pdf":str(PDF),"pages":len(doc),
                  "sha256":hashlib.sha256(PDF.read_bytes()).hexdigest(),
                  "input_sha256":hashlib.sha256(args.data.read_bytes()).hexdigest(),
                  "new_training_or_scoring":False}))
