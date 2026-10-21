import { useState } from "react";
import { load, store, copyText } from "../storage";
import type { Roadmap } from "../types";
import { Inline } from "./Inline";
import { Blocks } from "./Blocks";
import { SectionHead } from "./SectionHead";
import { InfoButton, NoteDialog, noteFor } from "./NoteDialog";
import type { Token, Block } from "../types";

/** The problem as an argument: five labelled pieces. Desktop: a horizontal rail with one panel below.
 *  Phone: a column of tappable cards whose evidence opens in place. One piece open at a time. */
export function ProblemRail({ problem, notes }: { problem: Roadmap["problem"]; notes: Block[] }) {
  const [open, setOpen] = useState<number | null>(null);
  const [exact, setExact] = useState(false);
  type Ans = "yes" | "no" | "a" | "masks" | "b" | "g2" | "ppo" | "none";
  const [answers, setAnswers] = useState<Record<number, Ans>>(() => load("g3-roadmap-answers", {}));
  const [copied, setCopied] = useState(false);
  const answer = (k: number, v: Ans) => { const next = { ...answers }; if (next[k] === v) delete next[k]; else next[k] = v; setAnswers(next); store("g3-roadmap-answers", next); };
  const choices = (q: string): [Ans, string][] =>
    /route do we wire first/i.test(q) ? [["masks", "Masks in the loop"], ["a", "Position from the camera"], ["none", "Neither yet"]]
    : /who builds/i.test(q) ? [["g2", "Yes, Group 2 trains it"], ["ppo", "Yes, our PPO work"], ["no", "No"]]
    : [["yes", "Yes"], ["no", "No"]];
  const step = problem.steps.find((s) => s.n === open);
  // Blocks that a labelled paragraph swallows: the unlabelled paragraphs after it and the first list.
  const consumed = new Set<number>();
  problem.rest.forEach((b, i) => { if (b.kind === "para" && b.label) { let j = i + 1; while (j < problem.rest.length && problem.rest[j].kind === "para" && !(problem.rest[j] as { label: string | null }).label) consumed.add(j++); if (j < problem.rest.length && problem.rest[j].kind === "list") consumed.add(j); } });
  const body = (s: NonNullable<typeof step>) => (
    <div className="stepbody"><div><strong><Inline tokens={s.headFull} /></strong> <Inline tokens={s.body} />
      <div className="stepnav">{s.n < problem.steps.length ? <button type="button" className="clicky" onClick={() => setOpen(s.n + 1)}>Next →</button> : <button type="button" className="clicky" onClick={() => setOpen(null)}>Close</button>}</div></div></div>);
  return (
    <section id="problem">
      <SectionHead n="02">The problem we need to solve together <InfoButton label="The problem, exactly: files, numbers, what each piece built" onClick={() => setExact(true)} /></SectionHead>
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
      {problem.rest.map((b, i) => {
        if (consumed.has(i)) return null;
        if (b.kind === "para" && b.label) {
          // Unlabelled paragraphs between the label and its list are commitments, shown inside the box above the questions.
          let j = i + 1; const between: Token[][] = [];
          while (j < problem.rest.length) { const x = problem.rest[j]; if (x.kind === "para" && !x.label) { between.push(x.tokens); j++; } else break; }
          const next = problem.rest[j]; const qs = next && next.kind === "list" ? next.items : null;
          const plainQ = (k: number) => qs ? qs[k].tokens.map((x) => ("v" in x ? x.v : "")).join("") : "";
          const answered = qs ? qs.filter((_, k) => answers[k]).length : 0;
          return (<div className="callout decide" key={i}><span className="clabel">{b.label}</span><div className="ctext"><Inline tokens={b.tokens} />
            {between.map((tk, k) => <p className="commit" key={k}><Inline tokens={tk} /></p>)}
            {qs && <ol className="cq">{qs.map((q, k) => (
              <li key={k}><div className="qtext"><Inline tokens={q.tokens} /></div>
                <div className={`yn${choices(plainQ(k)).length > 2 ? " wide" : ""}`} role="group" aria-label={`Your answer to question ${k + 1}`}>
                  {choices(plainQ(k)).map(([v, label]) => (
                    <button type="button" key={v} aria-pressed={answers[k] === v} onClick={() => answer(k, v)}>{label}</button>))}
                </div></li>))}</ol>}
            {qs && answered > 0 && (<div className="ynfoot"><span className="small">Your answers stay on this device.</span>
              <button type="button" className="clicky" onClick={() => copyText(qs.map((_, k) => { const a = answers[k]; const label = choices(plainQ(k)).find(([v]) => v === a)?.[1]; return `Q${k + 1} (${plainQ(k).slice(0, 60).trim()}…): ${label ? label.toLowerCase() : "no answer"}`; }).join("\n")).then(() => { setCopied(true); window.setTimeout(() => setCopied(false), 1500); })}>{copied ? "Copied" : "Copy my answers for the group chat"}</button></div>)}
          </div></div>);
        }
        return <Blocks key={i} blocks={[b]} />; })}
      <NoteDialog title="The problem, exactly" items={noteFor(notes, "The problem, exactly") ?? noteFor(notes, "The problem, exactly:")} open={exact} onClose={() => setExact(false)} />
    </section>
  );
}
