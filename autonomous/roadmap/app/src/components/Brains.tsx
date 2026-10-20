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

/** "Which brain flies the missions": the policy as a dial on the loop, three brains and their state. */
export function Brains({ blocks }: { blocks: Block[] }) {
  const paras = blocks.filter((b) => b.kind === "para") as { kind: "para"; label: string | null; tokens: Token[] }[];
  const intro = paras.filter((b) => !b.label); const brains = paras.filter((b) => b.label && !/^Why/.test(b.label)); const why = paras.find((b) => b.label && /^Why/.test(b.label));
  if (!brains.length) return null;
  return (
    <div className="brains">
      <h3 className="sub">Which brain flies the missions</h3>
      {intro.map((b, i) => <p key={i} className="bintro"><Inline tokens={b.tokens} /></p>)}
      <div className="braingrid">
        {brains.map((b, i) => { const { body, state } = splitState(b.tokens); return (
          <div className="brain" key={i}>
            <div className="bhead"><span className="bname">{b.label}</span>{state && <span className={`badge ${stateClass(state)}`}>{state}</span>}</div>
            <div className="bbody"><Inline tokens={body} /></div>
          </div>); })}
      </div>
      {why && <p className="bwhy"><span className="k">{why.label}</span> <Inline tokens={why.tokens} /></p>}
    </div>);
}
