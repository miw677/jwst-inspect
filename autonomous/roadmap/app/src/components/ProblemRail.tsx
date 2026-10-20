import { useState } from "react";
import type { Roadmap } from "../types";
import { Inline } from "./Inline";
import { Blocks } from "./Blocks";
import { SectionHead } from "./SectionHead";

/** The problem as an argument: five labelled pieces. Desktop: a horizontal rail with one panel below.
 *  Phone: a column of tappable cards whose evidence opens in place. One piece open at a time. */
export function ProblemRail({ problem }: { problem: Roadmap["problem"] }) {
  const [open, setOpen] = useState<number | null>(null);
  const step = problem.steps.find((s) => s.n === open);
  const body = (s: NonNullable<typeof step>) => (
    <div className="stepbody"><div><strong><Inline tokens={s.headFull} /></strong> <Inline tokens={s.body} />
      <div className="stepnav">{s.n < problem.steps.length ? <button type="button" className="clicky" onClick={() => setOpen(s.n + 1)}>Next →</button> : <button type="button" className="clicky" onClick={() => setOpen(null)}>Close</button>}</div></div></div>);
  return (
    <section id="problem">
      <SectionHead n="02">The problem we need to solve together</SectionHead>
      <ol className="rail">
        {problem.steps.map((s) => (
          <li key={s.n} className={`step ${open !== null && s.n <= open ? "lit" : ""} ${open === s.n ? "open" : ""}`}>
            <button type="button" className="stepbtn" aria-expanded={open === s.n} onClick={() => setOpen(open === s.n ? null : s.n)}>
              <span className="n" aria-hidden="true" />
              <span className="role">{s.role ?? `Piece ${s.n}`}</span>
              <span className="t"><Inline tokens={s.head} /></span>
              <span className="chev" aria-hidden="true">›</span>
            </button>
            {open === s.n && <div className="inplace">{body(s)}</div>}
          </li>
        ))}
      </ol>
      <div className="progress" aria-hidden="true"><span style={{ width: `${((open ?? 0) / problem.steps.length) * 100}%` }} /></div>
      <div className="stepout">
        {step ? body(step) : (<p className="hint">Open a piece to see the evidence behind it, or <button type="button" className="linkbtn" onClick={() => setOpen(1)}>start with today</button>.</p>)}
      </div>
      {problem.rest.map((b, i) => b.kind === "para" && b.label
        ? (<div className="callout" key={i}><span className="clabel">{b.label}</span><div className="ctext"><Inline tokens={b.tokens} /></div></div>)
        : <Blocks key={i} blocks={[b]} />)}
    </section>
  );
}
