import type { Block, Token } from "../types";
import { Inline } from "./Inline";

const text = (t: Token[]) => t.map((x) => ("v" in x ? x.v : x.t === "card" ? `card ${x.id}` : "")).join("");

/** The give-and-receive table as two lanes beside Group 3, with arrows for direction. */
export function ExchangeLanes({ blocks }: { blocks: Block[] }) {
  const table = blocks.find((b) => b.kind === "table");
  if (!table || table.kind !== "table") return null;
  const rows = table.rows.map((r) => { const dir = text(r[0]); const from3 = dir.startsWith("Group 3");
    return { dir, from3, lane: /^Group 1/.test(dir) || /→ Group 1/.test(dir) ? "g1" : "g2", what: r[1], where: r[2], state: r[3] }; });
  const lane = (key: "g1" | "g2", title: string) => (
    <div className={`lane ${key}`}>
      <h3>{title}</h3>
      {rows.filter((r) => r.lane === key).map((r, i) => (
        <div className={`xitem ${r.from3 ? "out" : "in"}`} key={i}>
          <span className="arrow" aria-label={r.from3 ? "we give" : "we receive"}>{key === "g1" ? (r.from3 ? "←" : "→") : (r.from3 ? "→" : "←")}</span>
          <div className="xbody"><div className="xwhat"><Inline tokens={r.what} /></div><div className="xwhere"><Inline tokens={r.where} /></div><span className="xstate"><Inline tokens={r.state} /></span></div>
        </div>))}
    </div>);
  return (
    <div className="lanes">
      {lane("g1", "Group 1 · scenes and lighting")}
      <div className="lane us"><h3>Group 3 · us</h3><div className="lanekey"><span className="give"><i>←&nbsp;→</i>pointing away from this column: we give it</span><span className="need"><i>→&nbsp;←</i>pointing at this column: we need it</span></div></div>
      {lane("g2", "Group 2 · perception")}
    </div>);
}
