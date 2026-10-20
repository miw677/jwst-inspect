import { useState } from "react";
import type { Roadmap } from "../types";
import { Inline } from "./Inline";
import { Blocks } from "./Blocks";

/** The problem as a horizontal stepper; one step open at a time, the rail lights up to it. */
export function ProblemRail({ problem }: { problem: Roadmap["problem"] }) {
  const [open, setOpen] = useState<number | null>(null);
  const step = problem.steps.find((s) => s.n === open);
  return (
    <section id="problem">
      <h2>The problem we need to solve together</h2>
      <ol className="rail">
        {problem.steps.map((s) => (
          <li key={s.n} className={`step ${open !== null && s.n <= open ? "lit" : ""} ${open === s.n ? "open" : ""}`}>
            <button type="button" className="stepbtn" aria-expanded={open === s.n} onClick={() => setOpen(open === s.n ? null : s.n)}>
              <span className="n">{s.n}</span><span className="t"><Inline tokens={s.head} /></span>
            </button>
          </li>
        ))}
      </ol>
      <div className="stepout">
        {step ? (<div className="stepbody"><span className="n">{step.n}</span><div><strong><Inline tokens={step.headFull} /></strong> <Inline tokens={step.body} /></div></div>)
              : (<p className="hint">Open a step to see the evidence behind it.</p>)}
      </div>
      <Blocks blocks={problem.rest} />
    </section>
  );
}
