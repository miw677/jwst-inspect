import type { Scores, Block, Token } from "../types";
import { Inline } from "./Inline";
import { Fold } from "./Fold";
import { SectionHead } from "./SectionHead";

interface Row { label: string; vals: { v: number; cls: string }[]; marker: number | null }
interface Note { rows: string[]; lines: string[] }
const fmt = (x: number) => x.toFixed(2);

/** Horizontal paired bars drawn to scale in SVG, with optional notes written beside the rows they describe. */
function Bars({ rows, maxv = 1, pct = false, bold = [], legend = [], notes = [] }: { rows: Row[]; maxv?: number; pct?: boolean; bold?: string[]; legend?: { label: string; cls: string }[]; notes?: Note[] }) {
  const labelw = 120, rowh = 26, barw = 400, noteW = notes.length ? 210 : 0, width = labelw + barw + 64 + noteW, n = rows.length, height = n * rowh + 30;
  const rowY = (label: string) => 10 + rows.findIndex((r) => r.label === label) * rowh;
  return (
    <>
      {legend.length > 0 && <div className="legend">{legend.map((l) => <span key={l.label}><i className={l.cls} />{l.label}</span>)}</div>}
      <svg className="bars" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="bar chart">
        {[0, 1, 2, 3, 4].map((k) => { const x = labelw + (barw * k) / 4; return (<g key={k}><line x1={x} y1={8} x2={x} y2={n * rowh + 8} className="grid" /><text x={x} y={n * rowh + 24} className="tick" textAnchor="middle">{pct ? `${Math.round((maxv * k * 100) / 4)} %` : ((maxv * k) / 4).toFixed(2)}</text></g>); })}
        {rows.map((r, i) => { const y = 10 + i * rowh; const bh = (rowh - 8) / Math.max(1, r.vals.length); return (
          <g key={r.label}>
            <text x={labelw - 8} y={y + rowh / 2 + 4} className={bold.includes(r.label) ? "lab core" : "lab"} textAnchor="end">{r.label.replace("_", " ")}</text>
            {r.vals.map((v, j) => { const w = Math.max(0, Math.min(barw, (barw * v.v) / maxv)); const lab = pct ? `${Math.round(v.v * 100)} %` : Math.abs(v.v) < 0.005 ? "0" : fmt(v.v); return (
              <g key={j}><rect x={labelw} y={y + 2 + j * bh} width={w} height={bh - 1} className={v.cls} /><text x={labelw + w + 4} y={y + 2 + j * bh + bh / 2 + 3} className="val">{lab}</text></g>); })}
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

const labelled = (blocks: Block[], label: string): Token[] | null => { const b = blocks.find((x) => x.kind === "para" && x.label === label); return b && b.kind === "para" ? b.tokens : null; };

export function GapCharts({ scores, text }: { scores: Scores; text: Block[] }) {
  const latest = scores.latest; if (!latest) return null;
  const perClass: Row[] = scores.classes.map((c) => ({ label: c, vals: [{ v: latest.perClass[c]?.rt ?? 0, cls: "rt" }, { v: latest.perClass[c]?.pt ?? 0, cls: "pt" }], marker: scores.testPerClass[c] ?? null }));
  const dark: Row[] = scores.classes.map((c) => ({ label: c, vals: [{ v: latest.dark[c]?.rt ?? 0, cls: "rt" }, { v: latest.dark[c]?.pt ?? 0, cls: "pt" }], marker: null }));
  const gaps: Row[] = latest.models.map((m) => ({ label: m.name.replace("_", " "), vals: [{ v: m.pt - m.rt, cls: "pt" }], marker: null }));
  const ptMinusRt = latest.models.map((m) => m.pt - m.rt); const lo = Math.min(...ptMinusRt), hi = Math.max(...ptMinusRt);
  const notes: Note[] = [
    { rows: ["mirror", "sunshield"], lines: ["about half of their", "own test score"] },
    { rows: ["bus", "solar_array", "antenna", "sensor"], lines: ["almost never:", "unlit hot side"] },
    { rows: ["mli"], lines: [`path-traced +${fmt(lo)} to +${fmt(hi)}`, "on every checkpoint"] },
  ];
  const headline = labelled(text, "Headline"), message = labelled(text, "The bigger message"), why = labelled(text, "Why the fast render scores lower"), terms = labelled(text, "Terms"), second = labelled(text, "A second study, same direction");
  return (
    <section id="gap">
      <SectionHead n="05">Seeing the gap</SectionHead>
      {headline && <p className="lede"><Inline tokens={headline} /></p>}
      {terms && <p className="terms"><span className="k">Terms</span> <Inline tokens={terms} /></p>}
      <figure><figcaption>How often each component is recognised in our views, rasterized (fast render) and path-traced. The three in green are the core components the scoreboard counts. The dashed marker is the same model on Group 2's own test images: the distance from bar to marker is the transfer gap.</figcaption>
        <Bars rows={perClass} bold={scores.core} notes={notes} legend={[{ label: "rasterized (fast render, real-time RTX), our views", cls: "rt" }, { label: "path-traced render (128 spp), our views", cls: "pt" }, { label: "same model on their own test images", cls: "marker" }]} /></figure>
      {message && <div className="callout"><span className="clabel">The bigger message</span><div className="ctext"><Inline tokens={message} /></div></div>}
      {second && <div className="callout quiet"><span className="clabel">A second study, same direction</span><div className="ctext"><Inline tokens={second} /></div></div>}
      <Fold summary="Two more charts: why the fast render scores lower, and how consistent the gap is">
        {why && <div className="callout quiet"><span className="clabel">Why the fast render scores lower</span><div className="ctext"><Inline tokens={why} /></div></div>}
        <figure><figcaption>Share of labelled pixels that are nearly black (max RGB below 12 of 255) in our captures, per component and renderer.</figcaption>
          <Bars rows={dark} maxv={0.5} pct bold={scores.core} legend={[{ label: "rasterized (fast render)", cls: "rt" }, { label: "path-traced", cls: "pt" }]} /></figure>
        <figure><figcaption>Path-traced minus fast-render core score for every checkpoint Group 2 scored. All positive: small, consistent, in path tracing's favour.</figcaption>
          <Bars rows={gaps} maxv={0.1} /></figure>
      </Fold>
    </section>
  );
}
