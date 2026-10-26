import { useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import type { Scores, Block, Token } from "../types";
import { Inline } from "./Inline";
import { SectionHead } from "./SectionHead";
import { InfoButton, NoteDialog, noteFor } from "./NoteDialog";

interface Row { label: string; vals: { v: number; cls: string }[]; marker: number | null }
interface Note { rows: string[]; lines: string[] }
const fmt = (x: number) => x.toFixed(2);

/** Horizontal paired bars drawn to scale in SVG, with optional notes written beside the rows they describe. A zero is drawn as a stub and labelled 0.00. */
function Bars({ rows, maxv = 1, pct = false, bold = [], legend = [], notes = [] }: { rows: Row[]; maxv?: number; pct?: boolean; bold?: string[]; legend?: { label: string; cls: string }[]; notes?: Note[] }) {
  // Every chart shares one drawing width (the notes column is reserved even when empty) so type and bars stay the same size from chart to chart.
  const labelw = 120, rowh = 26, barw = 400, noteW = 210, width = labelw + barw + 64 + noteW, n = rows.length, height = n * rowh + 30;
  const rowY = (label: string) => 10 + rows.findIndex((r) => r.label === label) * rowh;
  return (
    <>
      {legend.length > 0 && <div className="legend">{legend.map((l) => <span key={l.label}><i className={l.cls} />{l.label}</span>)}</div>}
      <svg className="bars" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="bar chart">
        {[0, 1, 2, 3, 4].map((k) => { const x = labelw + (barw * k) / 4; return (<g key={k}><line x1={x} y1={8} x2={x} y2={n * rowh + 8} className="grid" /><text x={x} y={n * rowh + 24} className="tick" textAnchor="middle">{pct ? `${Math.round((maxv * k * 100) / 4)} %` : ((maxv * k) / 4).toFixed(2)}</text></g>); })}
        {rows.map((r, i) => { const y = 10 + i * rowh; const bh = (rowh - 8) / Math.max(1, r.vals.length); return (
          <g key={r.label}>
            <text x={labelw - 8} y={y + rowh / 2 + 4} className={bold.includes(r.label) ? "lab core" : "lab"} textAnchor="end">{r.label.replace("_", " ")}</text>
            {r.vals.map((v, j) => { const w = Math.max(0, Math.min(barw, (barw * v.v) / maxv)); const drawn = Math.max(w, 2); const lab = pct ? `${Math.round(v.v * 100)} %` : fmt(v.v); return (
              <g key={j}><rect x={labelw} y={y + 2 + j * bh} width={drawn} height={bh - 1} className={v.cls} /><text x={labelw + drawn + 4} y={y + 2 + j * bh + bh / 2 + 3} className="val">{lab}</text></g>); })}
            {r.marker !== null && (<line x1={labelw + barw * Math.max(0, Math.min(1, r.marker / maxv))} y1={y} x2={labelw + barw * Math.max(0, Math.min(1, r.marker / maxv))} y2={y + rowh - 4} className="marker" />)}
          </g>); })}
        {notes.map((nt, k) => { const ys = nt.rows.map(rowY).filter((y) => y >= 0); if (!ys.length) return null; const top = Math.min(...ys) + 2, bottom = Math.max(...ys) + rowh - 6; const x = labelw + barw + 54; return (
          <g key={k} className="note">
            <line x1={x} y1={top} x2={x} y2={bottom} /><line x1={x} y1={top} x2={x + 6} y2={top} /><line x1={x} y1={bottom} x2={x + 6} y2={bottom} />
            {nt.lines.map((ln, j) => <text key={j} x={x + 12} y={(top + bottom) / 2 + 4 + (j - (nt.lines.length - 1) / 2) * 15}>{ln}</text>)}
          </g>); })}
      </svg>
    </>
  );
}

interface Slide { key: string; title: string; caption: string; chart: ReactNode; after?: ReactNode }

/** One chart at a time; the arrows slide the previous chart out and the next one in. */
function Carousel({ slides }: { slides: Slide[] }) {
  const [i, setI] = useState(0);
  const [h, setH] = useState<number | undefined>(undefined);
  const refs = useRef<(HTMLDivElement | null)[]>([]);
  const n = slides.length;
  // The window follows the height of the chart on show, so a short chart leaves no blank band under it.
  useLayoutEffect(() => {
    const el = refs.current[i]; if (!el) return;
    const measure = () => setH(el.offsetHeight);
    measure();
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(measure) : null;
    ro?.observe(el);
    return () => ro?.disconnect();
  }, [i]);
  const go = (k: number) => setI(((k % n) + n) % n);
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => { if (e.key === "ArrowLeft") { e.preventDefault(); go(i - 1); } if (e.key === "ArrowRight") { e.preventDefault(); go(i + 1); } };
  return (
    <div className="carousel" tabIndex={0} onKeyDown={onKey} aria-roledescription="carousel" aria-label="Three charts">
      <div className="carhead">
        <div className="cartitle"><span className="carcount">{i + 1} / {n}</span> {slides[i].title}</div>
        <div className="carnav">
          <button type="button" className="carbtn" aria-label="Previous chart" onClick={() => go(i - 1)}>‹</button>
          <div className="cardots">{slides.map((s, k) => <button type="button" key={s.key} aria-label={`Chart ${k + 1}: ${s.title}`} aria-current={k === i} onClick={() => go(k)} />)}</div>
          <button type="button" className="carbtn" aria-label="Next chart" onClick={() => go(i + 1)}>›</button>
        </div>
      </div>
      <div className="carwin" style={h ? { height: h } : undefined}>
        <div className="cartrack" style={{ transform: `translateX(-${i * 100}%)` }}>
          {slides.map((s, k) => (
            <div className="carslide" key={s.key} aria-hidden={k !== i} ref={(el) => { refs.current[k] = el; }}>
              <figure><figcaption>{s.caption}</figcaption>{s.chart}</figure>
              {s.after}
            </div>))}
        </div>
      </div>
    </div>
  );
}

const labelled = (blocks: Block[], label: string): Token[] | null => { const b = blocks.find((x) => x.kind === "para" && x.label === label); return b && b.kind === "para" ? b.tokens : null; };

export function GapCharts({ scores, text }: { scores: Scores; text: Block[] }) {
  const [termsOpen, setTermsOpen] = useState(false);
  const latest = scores.latest; if (!latest) return null;
  const ft = scores.finetuned ?? null;
  const perClass: Row[] = scores.classes.map((c) => ({ label: c, vals: [{ v: latest.perClass[c]?.rt ?? 0, cls: "rt" }, { v: latest.perClass[c]?.pt ?? 0, cls: "pt" }, ...(ft ? [{ v: ft.perClass[c]?.rt ?? 0, cls: "ft" }] : [])], marker: scores.testPerClass[c] ?? null }));
  const dark: Row[] = scores.classes.map((c) => ({ label: c, vals: [{ v: latest.dark[c]?.rt ?? 0, cls: "rt" }, { v: latest.dark[c]?.pt ?? 0, cls: "pt" }], marker: null }));
  const gaps: Row[] = latest.models.map((m) => ({ label: m.name.replace("_", " "), vals: [{ v: m.pt - m.rt, cls: "pt" }], marker: null }));
  const ptMinusRt = latest.models.map((m) => m.pt - m.rt); const lo = Math.min(...ptMinusRt), hi = Math.max(...ptMinusRt);
  const notes: Note[] = [
    { rows: ["mirror", "sunshield"], lines: ["about half of their", "own test score"] },
    { rows: ["bus", "solar_array", "antenna", "sensor"], lines: ft ? ["bus side: never by Group 2's,", `${(ft.perClass.bus?.rt ?? 0).toFixed(2)} fine-tuned`] : ["never recognised:", "the bus side"] },
    { rows: ["mli"], lines: [`path-traced +${fmt(lo)} to +${fmt(hi)}`, "on every checkpoint"] },
  ];
  const headline = labelled(text, "Headline"), meaning = labelled(text, "What it means"), why = labelled(text, "Why the fast render scores lower"), ppo = labelled(text, "The PPO report saw the same thing");
  const termsTitle = "Terms: the two renders and the R2P question";
  const slides: Slide[] = [
    { key: "recognition", title: "How often each component is recognised in our views",
      caption: ft ? `Score per component, 0 to 1, on our 1,100 flight views: Group 2's recommended checkpoint (filled bars) and the team's ${ft.model} fine-tuned on our views (outlined bar, fast render). The dashed marker is Group 2's recogniser on its own test images; bar to marker is the transfer gap, filled to outlined is what training on our views recovers.` : "Score per component, 0 to 1, for the recommended checkpoint on our 1,100 flight views. The dashed marker is the same recogniser on Group 2's own test images; the distance from bar to marker is the transfer gap.",
      chart: <Bars rows={perClass} bold={scores.core} notes={notes} legend={[{ label: "rasterized (fast render, real-time RTX), our views", cls: "rt" }, { label: "path-traced render (128 spp), our views", cls: "pt" }, ...(ft ? [{ label: `${ft.model} fine-tuned on our views (fast render)`, cls: "ft" }] : []), { label: "same recogniser on their own test images", cls: "marker" }]} /> },
    { key: "dark", title: "Why the fast render scores lower: nearly-black pixels",
      caption: "Share of labelled pixels that are nearly black (max RGB below 12 of 255) in our captures, per component and renderer. A black pixel carries no information for the recogniser.",
      chart: <Bars rows={dark} maxv={0.5} pct bold={scores.core} legend={[{ label: "rasterized (fast render)", cls: "rt" }, { label: "path-traced", cls: "pt" }]} />,
      after: why ? <p className="carnote"><Inline tokens={why} /></p> : undefined },
    { key: "gap", title: "The gap is small and consistent",
      caption: "Path-traced minus fast-render core score for every checkpoint Group 2 scored. All positive: small, consistent, in path tracing's favour.",
      chart: <Bars rows={gaps} maxv={0.1} /> },
  ];
  return (
    <section id="gap">
      <SectionHead n="05">Seeing the gap <InfoButton onClick={() => setTermsOpen(true)} label={termsTitle} /></SectionHead>
      <div className="gaphead">
        {headline && <p className="lede"><Inline tokens={headline} /></p>}
        <aside className="readbox" aria-label="How to read the charts">
          <div className="q">Read the charts</div>
          <ul>
            <li><i className="rt" />Orange: our flight views in the rasterized (fast) render.</li>
            <li><i className="pt" />Blue: the same views in the path-traced render.</li>
            <li><i className="marker" />Dashed: the same recogniser on Group 2's own test images.</li>
            {ft && <li><i className="ft" />Outlined: the team's {ft.model} fine-tuned on our own views, from the benchmark package on main; "unseen" views are at least 2 m or 10 degrees from any view it trained on.</li>}
            <li>A 0.00 bar is a real reading, not missing data: that component was never recognised in any of our 1,100 views.</li>
            <li>Use the arrows, the dots or the ← → keys to move between the three charts.</li>
          </ul>
        </aside>
      </div>
      <Carousel slides={slides} />
      <div className="takeaways">
        {meaning && <div className="take"><div className="q">What it means</div><p><Inline tokens={meaning} /></p></div>}
        {ppo && <div className="take"><div className="q">The PPO report saw the same thing</div><p><Inline tokens={ppo} /></p></div>}
      </div>
      <NoteDialog title={termsTitle} items={noteFor(text, "Terms")} open={termsOpen} onClose={() => setTermsOpen(false)} />
    </section>
  );
}
