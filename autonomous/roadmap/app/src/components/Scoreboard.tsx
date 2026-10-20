import { useEffect, useRef, useState } from "react";
import type { Scores } from "../types";
import { PathChip } from "./PathChip";
import { Fold } from "./Fold";
import { reducedMotion } from "../data";
import { tierFor, TIER_LABEL, TIER_BOUNDS } from "../tiers";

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

export function Scoreboard({ scores, readAt, error }: { scores: Scores; readAt: Date | null; error: boolean }) {
  const latest = scores.latest; const prev = scores.previous;
  if (!latest) return <p className="small">No scoring record yet.</p>;
  const delta = (cur: number, key: "rt" | "pt") => {
    if (!prev) return <span className="delta first">first reading</span>;
    const dv = cur - prev[key];
    if (prev.date === latest.date) return <span className="delta flat">{Math.abs(dv).toFixed(2)} from the same frames scored at {prev.resize}</span>;
    const cls = dv > 0.0005 ? "up" : dv < -0.0005 ? "down" : "flat"; const arrow = cls === "up" ? "▲" : cls === "down" ? "▼" : "=";
    return <span className={`delta ${cls}`}>{arrow} {Math.abs(dv).toFixed(2)} since {prev.date}</span>;
  };
  const cards: { key: string; label: string; val: number; sub: string; tail: JSX.Element }[] = [
    { key: "test", label: "Their own test images", val: scores.testCore, sub: `release ${scores.release}`, tail: <span className="delta ref">the bar to reach</span> },
    { key: "rt", label: "Our flight views · real-time", val: latest.rt, sub: `${latest.captures.toLocaleString()} captures · ${latest.resize} · ${latest.date}`, tail: delta(latest.rt, "rt") },
    { key: "pt", label: "Our flight views · path-traced", val: latest.pt, sub: `${latest.captures.toLocaleString()} captures · ${latest.resize} · ${latest.date}`, tail: delta(latest.pt, "pt") },
  ];
  return (
    <section id="score">
      <h2>The score we want to move <span className={`live ${readAt && !error ? "ok" : ""}`} title={readAt ? `scores.json read ${readAt.toLocaleTimeString()}` : "waiting for scores.json"}>live</span></h2>
      <div className="board">
        {cards.map((c) => (
          <div className={`scard ${c.key} tier-${tierFor(c.val)}`} key={c.key}>
            <div className="slabel">{c.label} <span className="tiername">{TIER_LABEL[tierFor(c.val)]}</span></div>
            <div className="snum"><CountUp value={c.val} /></div>
            <div className="smeter"><span style={{ width: `${Math.round(c.val * 100)}%` }} /></div>
            <div className="ssub">{c.sub}</div>{c.tail}
          </div>
        ))}
      </div>
      <Fold summary={`What the score is, every reading so far (${scores.readings.length}), and how it updates`}>
        <p className="small">Mean intersection-over-union over the three core components (mirror, sunshield, bus), 0 to 1, for Group 2's recommended checkpoint (<code>{scores.checkpoint}</code> of release <code>{scores.release}</code>). The left card is their own test split; the other two are the same checkpoint on RT/PT capture pairs from flights flown with our CLI. 95 % intervals: {fmt(latest.rtCi[0])}–{fmt(latest.rtCi[1])} and {fmt(latest.ptCi[0])}–{fmt(latest.ptCi[1])}. The goal is for the two right-hand numbers to climb toward the left one as Group 2 trains on our frames. The page re-reads <code>data/scores.json</code> every five minutes; refreshing that file moves the numbers for everyone.</p>
        <div className="tierlegend">{TIER_BOUNDS.map((b) => <span key={b.tier} className={`tier-${b.tier}`}><i />{b.tier === "orange" ? "mythic" : b.tier} from {b.from.toFixed(2)}</span>)}</div>
        <div className="tablewrap"><table>
          <thead><tr><th>Date</th><th>Record</th><th>Resize</th><th>RT core</th><th>PT core</th></tr></thead>
          <tbody>{[...scores.readings].reverse().map((r) => (<tr key={r.record}><td>{r.date}</td><td><PathChip kind="box" full={`/data/groups/benchmark/records/${r.record}/`} url="" /></td><td>{r.resize}</td><td>{fmt(r.rt)}</td><td>{fmt(r.pt)}</td></tr>))}</tbody>
        </table></div>
      </Fold>
    </section>
  );
}
