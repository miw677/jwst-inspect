import type { Block, Item, Token } from "../types";
import { Inline } from "./Inline";

const plain = (t: Token[]) => t.map((x) => ("v" in x ? x.v : "")).join("");

/** The loop as numbered steps with arrows; the step whose text says "missing" is marked as the missing joint. */
export function LoopSteps({ blocks }: { blocks: Block[] }) {
  const list = blocks.find((b) => b.kind === "list");
  if (!list || list.kind !== "list") return null;
  const items: Item[] = list.items;
  return (
    <ol className="loopring">
      {items.map((it, i) => {
        const lead = it.tokens.find((t) => t.t === "strong"); const rest = it.tokens.filter((t) => t !== lead);
        const gap = /missing/i.test(plain(it.tokens));
        return (
          <li key={i} className={`loopstep s${i + 1} ${gap ? "gap" : ""}`}>
            <span className="ln">{i + 1}</span>
            <div className="lbody">
              <div className="llead">{lead && "v" in lead ? lead.v : <Inline tokens={it.tokens} />}</div>
              <div className="ldetail"><Inline tokens={rest} /></div>
              {gap && <span className="lgap">missing joint today</span>}
            </div>
            <span className="larrow" aria-hidden="true">{[1, 2].includes(i + 1) ? "→" : i + 1 === 3 ? "↓" : [4, 5].includes(i + 1) ? "←" : "↑"}</span>
          </li>);
      })}
    </ol>);
}
