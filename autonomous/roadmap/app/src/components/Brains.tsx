import { useState } from "react";
import type { Block, Token } from "../types";
import { Inline } from "./Inline";

const plain = (t: Token[]) => t.map((x) => ("v" in x ? x.v : x.t === "card" ? `card ${x.id}` : "")).join("");

/** Splits a brain's tokens into the body and the trailing "State: …" sentence. */
function splitState(tokens: Token[]): { body: Token[]; state: string | null } {
  const i = tokens.findIndex((t) => t.t === "text" && /State:/.test(t.v));
  if (i < 0) return { body: tokens, state: null };
  const t = tokens[i] as { t: "text"; v: string }; const at = t.v.indexOf("State:");
  const body = [...tokens.slice(0, i), { t: "text" as const, v: t.v.slice(0, at).replace(/\s+$/, "") }];
  const state = (t.v.slice(at + 6) + plain(tokens.slice(i + 1))).trim().replace(/\.$/, "");
  return { body, state };
}
const stateClass = (s: string | null) => !s ? "note" : /working/i.test(s) ? "go" : /not yet|stalls|not on main/i.test(s) ? "wait" : "note";
/** The short name on the front of the card: "BC, behaviour cloning" shows as BC with the long form underneath. */
const shortName = (label: string) => { const [a, b] = label.split(",").map((x) => x.trim()); return { big: a, small: b ?? "" }; };

/** "Which brain flies the missions": three flip cards. Front: the name and its state. Back: the full description. */
export function Brains({ blocks }: { blocks: Block[] }) {
  const paras = blocks.filter((b) => b.kind === "para") as { kind: "para"; label: string | null; tokens: Token[] }[];
  const intro = paras.filter((b) => !b.label); const brains = paras.filter((b) => b.label && !/^Why/.test(b.label)); const why = paras.find((b) => b.label && /^Why/.test(b.label));
  const [flipped, setFlipped] = useState<number[]>([]);
  const toggle = (i: number) => setFlipped((f) => (f.includes(i) ? f.filter((x) => x !== i) : [...f, i]));
  if (!brains.length) return null;
  return (
    <div className="brains">
      <h3 className="sub">Which brain flies the missions</h3>
      {intro.map((b, i) => <p key={i} className="bintro"><Inline tokens={b.tokens} /></p>)}
      <div className="braingrid">
        {brains.map((b, i) => { const { body, state } = splitState(b.tokens); const { big, small } = shortName(b.label!); const on = flipped.includes(i); return (
          <div className={`flip ${on ? "flipped" : ""}`} key={i}>
            <div className="flipinner">
              <button type="button" className="face front" aria-expanded={on} onClick={() => toggle(i)}>
                <span className="bbig">{big}</span>
                {small && <span className="bsmall">{small}</span>}
                {state && <span className={`badge ${stateClass(state)}`}>{state}</span>}
                <span className="flipcue">Flip for details ›</span>
              </button>
              <div className="face back" aria-hidden={!on}>
                <div className="bhead"><span className="bname">{b.label}</span>
                  <button type="button" className="flipback" onClick={() => toggle(i)} aria-label={`Flip ${big} back`}>‹ Back</button></div>
                <div className="bbody"><Inline tokens={body} /></div>
              </div>
            </div>
          </div>); })}
      </div>
      {why && <p className="bwhy"><span className="k">{why.label}</span> <Inline tokens={why.tokens} /></p>}
    </div>);
}
