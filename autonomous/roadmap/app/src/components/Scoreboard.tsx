import { useEffect, useRef, useState } from "react";
import type { Scores, Block } from "../types";
import { InfoButton, NoteDialog, noteFor } from "./NoteDialog";
import { PathChip } from "./PathChip";
import { Fold } from "./Fold";
import { reducedMotion } from "../data";
import { tierFor, TIER_LABEL, TIER_BOUNDS, TIER_NAME } from "../tiers";
import { SectionHead } from "./SectionHead";

const fmt = (x: number) => x.toFixed(2);

/** A number that counts up to its value when it first appears or changes. */
function CountUp({ value }: { value: number }) {
  const [shown, setShown] = useState(0);
  const from = useRef(0);
  useEffect(() => {
    const start = from.current, target = value, dur = reducedMotion() ? 0 : 1100; let t0: number | null = null; let raf = 0;
    const frame = (ts: number) => { if (t0 === null) t0 = ts; const k = dur ? Math.min(1, (ts - t0) / dur) : 1; const e = 1 - Math.pow(1 - k, 3);
      const v = start + (target - start) * e; setShown(v); if (k < 1) raf = requestAnimationFrame(frame); else from.current = target; };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [value]);
  return <>{fmt(shown)}</>;
}

export function Scoreboard({ scores, readAt, error, notes }: { scores: Scores; readAt: Date | null; error: boolean; notes: Block[] }) {
  const latest = scores.latest; const prev = scores.previous;
  const [note, setNote] = useState<string | null>(null);
  const noteTitle: Record<string, string> = { test: "Their test images", rt: "How our frames were scored", pt: "How our frames were scored", ft: "Our fine-tuned DeepLabV3+" };
  if (!latest) return <p className="small">No scoring record yet.</p>;
  const delta = (cur: number, key: "rt" | "pt") => {
    if (!prev) return null;
    const dv = cur - prev[key];
    if (prev.date === latest.date) return null;   // a same-day rescoring is a method check, not movement; the fold's table has it
    const cls = dv > 0.0005 ? "up" : dv < -0.0005 ? "down" : "flat"; const arrow = cls === "up" ? "▲" : cls === "down" ? "▼" : "=";
    return <span className={`delta ${cls}`}>{arrow} {Math.abs(dv).toFixed(2)} since {prev.date}</span>;
  };
  // Every header follows one pattern: which model, then whose pictures and which render. The meaning line says it in plain words.
  const cards: { key: string; model: string; pictures: string; meaning: string; val: number; sub: string; tail: JSX.Element | null }[] = [
    { key: "test", model: "Group 2's DeepLabV3", pictures: "their own test pictures", meaning: "At home, on the pictures it learned from. The bar to reach.", val: scores.testCore, sub: `release ${scores.release}`, tail: null },
    { key: "rt", model: "Group 2's DeepLabV3", pictures: "our flight pictures, fast render", meaning: "Away from home: our route, the cheap render.", val: latest.rt, sub: `${latest.captures.toLocaleString()} captures · ${latest.resize} · ${latest.date}`, tail: delta(latest.rt, "rt") },
    { key: "pt", model: "Group 2's DeepLabV3", pictures: "our flight pictures, path-traced render", meaning: "Away from home: our route, the realistic render.", val: latest.pt, sub: `${latest.captures.toLocaleString()} captures · ${latest.resize} · ${latest.date}`, tail: delta(latest.pt, "pt") },
    ...(scores.finetuned ? [{ key: "ft", model: `Our fine-tuned ${scores.finetuned.model}`, pictures: "our flight pictures, fast render", meaning: "Retrained on our route, then scored on it.", val: scores.finetuned.rt,
      sub: `${scores.finetuned.model} (${scores.finetuned.package}) · ${scores.finetuned.captures.toLocaleString()} captures · fast ${scores.finetuned.rt.toFixed(2)} · path-traced ${scores.finetuned.pt.toFixed(2)} · ${scores.finetuned.date}`,
      tail: <span className="delta ref">{scores.finetuned.unseenRt != null ? `unseen views ${Math.min(scores.finetuned.unseenRt, scores.finetuned.unseenPt ?? 1).toFixed(2)}` : "trained on our views"}</span> }] : []),
  ];
  return (
    <section id="score">
      <SectionHead n="01">The score we want to move <span className={`live ${readAt && !error ? "ok" : ""}`} title={readAt ? `scores.json read ${readAt.toLocaleTimeString()}` : "waiting for scores.json"}>live</span></SectionHead>
      <div className="board">
        {cards.map((c) => (
          <div className={`scard ${c.key} tier-${tierFor(c.val)}`} key={c.key}>
            <div className="slabel"><span className="smodel">{c.model}</span><span className="spics">{c.pictures}</span> <span className="tiername">{TIER_LABEL[tierFor(c.val)]}</span> <InfoButton label={`About: ${noteTitle[c.key]}`} onClick={() => setNote(c.key)} /></div>
            <div className="snum"><CountUp value={c.val} /></div>
            <div className="smeter"><span style={{ width: `${Math.round(c.val * 100)}%` }} /></div>
            <div className="smean">{c.meaning}</div>
            <div className="ssub">{c.sub}</div>{c.tail}
          </div>
        ))}
      </div>
      <Fold summary={`About the score, its tiers, and every reading so far (${scores.readings.length + (scores.finetuned ? 1 : 0)})`}>
        <div className="qas about">
          <div className="qa"><div className="q">What it measures</div><div className="a">How well a segmentation model recognises mirror, sunshield and bus, as mean intersection-over-union from 0 to 1. The first three tiles score Group 2's recommended checkpoint <code>{scores.checkpoint}</code>, release <code>{scores.release}</code>.{scores.finetuned && <> The fourth scores our own fine-tuned {scores.finetuned.model} from the <code>{scores.finetuned.package}</code> package on main.</>}</div></div>
          <div className="qa"><div className="q">Where the numbers come from</div><div className="a">First tile: Group 2's own 1,480-frame test split. Second and third: the same checkpoint on {latest.captures.toLocaleString()} pairs of fast-render and path-traced frames flown with our CLI. 95 % intervals {fmt(latest.rtCi[0])}–{fmt(latest.rtCi[1])} and {fmt(latest.ptCi[0])}–{fmt(latest.ptCi[1])}.{scores.finetuned && <> Fourth: our fine-tuned {scores.finetuned.model} on the same {scores.finetuned.captures.toLocaleString()} pairs, scored by our benchmark package on {scores.finetuned.date} (fast {fmt(scores.finetuned.rt)}, path-traced {fmt(scores.finetuned.pt)}{scores.finetuned.unseenRt != null && scores.finetuned.unseenCaptures ? <>; {fmt(Math.min(scores.finetuned.unseenRt, scores.finetuned.unseenPt ?? 1))} on the {scores.finetuned.unseenCaptures} views at least 2 m or 10° away from every training view</> : null}).</>}</div></div>
          <div className="qa"><div className="q">What we want</div><div className="a">The second and third numbers climbing toward the first: either Group 2 retrains on our flight pictures, or our own fine-tuned copy takes over the scoring, which the fourth tile already shows. The gap between the fast render and the path-traced render shrinking as well.</div></div>
          <div className="qa"><div className="q">How it updates</div><div className="a">The page re-reads <code>data/scores.json</code> every five minutes. Drop Group 2's newest <code>summary.json</code> into <code>data/</code> and push. The fourth tile reads <code>data/g3_finetune_comparison_20261024.csv</code>; replace it with a newer comparison and push.</div></div>
        </div>
        <div className="tierlegend">{TIER_BOUNDS.map((b) => <span key={b.tier} className={`tier-${b.tier}`}><i />{TIER_NAME[b.tier]} from {b.from.toFixed(2)}</span>)}</div>
        <div className="tablewrap"><table>
          <thead><tr><th>Date</th><th>Model</th><th>Record</th><th>Resize</th><th>Fast-render core</th><th>Path-traced core</th></tr></thead>
          <tbody>{scores.finetuned && (<tr><td>{scores.finetuned.date}</td><td>Our fine-tuned {scores.finetuned.model}</td><td><PathChip kind="box" full={scores.finetuned.source} url="" /></td><td>native</td><td>{fmt(scores.finetuned.rt)}</td><td>{fmt(scores.finetuned.pt)}</td></tr>)}
            {[...scores.readings].reverse().map((r) => (<tr key={r.record}><td>{r.date}</td><td>Group 2's DeepLabV3, {scores.checkpoint}</td><td><PathChip kind="box" full={`/data/groups/benchmark/records/${r.record}/`} url="" /></td><td>{r.resize}</td><td>{fmt(r.rt)}</td><td>{fmt(r.pt)}</td></tr>))}</tbody>
        </table></div>
      </Fold>
      <NoteDialog title={note ? noteTitle[note] : ""} items={note ? noteFor(notes, noteTitle[note] + ":") ?? noteFor(notes, noteTitle[note]) : null} open={note !== null} onClose={() => setNote(null)} />
    </section>
  );
}
