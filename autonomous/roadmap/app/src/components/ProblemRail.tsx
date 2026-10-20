import { useState } from "react";
import type { Roadmap } from "../types";
import { Inline } from "./Inline";
import { Blocks } from "./Blocks";
import { SectionHead } from "./SectionHead";

/** The problem as a horizontal stepper; one step open at a time, the rail lights up to it. */
export function ProblemRail({ problem }: { problem: Roadmap["problem"] }) {
  const [open, setOpen] = useState<number | null>(null);
  const step = problem.steps.find((s) => s.n === open);
  return (
    <section id="problem">
      <SectionHead n="02">The problem we need to solve together</SectionHead>
      <ol className="rail">
        {problem.steps.map((s) => (
          <li key={s.n} className={`step ${open !== null && s.n <= open ? "lit" : ""} ${open === s.n ? "open" : ""}`}>
            <button type="button" className="stepbtn" aria-expanded={open === s.n} onClick={() => setOpen(open === s.n ? null : s.n)}>
              <span className="n">{s.n}</span><span className="t"><Inline tokens={s.head} /></span>
            </button>
          </li>
        ))}
      </ol>
      <div className="progress" aria-hidden="true"><span style={{ width: `${((open ?? 0) / problem.steps.length) * 100}%` }} /></div>
      <div className="stepout">
        {step ? (<div className="stepbody"><span className="n">{step.n}</span><div><strong><Inline tokens={step.headFull} /></strong> <Inline tokens={step.body} />
            <div className="stepnav">{step.n < problem.steps.length ? <button type="button" className="clicky" onClick={() => setOpen(step.n + 1)}>Next step →</button> : <button type="button" className="clicky" onClick={() => setOpen(null)}>Close</button>}</div></div></div>)
              : (<p className="hint">Open a step to see the evidence behind it, or <button type="button" className="linkbtn" onClick={() => setOpen(1)}>start at step 1</button>.</p>)}
      </div>
      {problem.rest.map((b, i) => b.kind === "para" && b.label
        ? (<div className="callout" key={i}><span className="clabel">{b.label}</span><div className="ctext"><Inline tokens={b.tokens} /></div></div>)
        : <Blocks key={i} blocks={[b]} />)}
    </section>
  );
}
