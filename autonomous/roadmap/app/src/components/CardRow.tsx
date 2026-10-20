import type { Card } from "../types";
import { Inline } from "./Inline";
import { useActions } from "../actions";

/** A collapsed card: one row that opens the reading view. */
export function CardRow({ card, lit, read }: { card: Card; lit: boolean; read: boolean }) {
  const { openCard } = useActions();
  return (
    <div className={`card ${lit ? "lit" : ""} ${read ? "read" : ""}`} id={`card-${card.id}`} data-state={card.state}>
      <div className="crow" role="button" tabIndex={0} onClick={() => openCard(card.id)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openCard(card.id); } }}>
        <span className="cid">{card.id}</span>
        <span className="ctitle"><Inline tokens={card.title} /></span>
        <span className="badges">{card.states.map((s, i) => <span key={i} className={`badge ${badgeClass(s.map((t) => ("v" in t ? t.v : "")).join(" "))}`}><Inline tokens={s} /></span>)}</span>
        <span className="gist">{card.gist}{card.changed && <span className="changed"> · changed {card.changed}</span>}</span>
        <span className="opencue" aria-hidden="true">Open ›</span>
      </div>
    </div>
  );
}

export function badgeClass(text: string): string {
  const s = text.toLowerCase();
  if (s.includes("pickable")) return "go";
  if (s.includes("done") || s.includes("delivered") || s.includes("in progress")) return "done";
  if (s.includes("blocked") || s.includes("needs")) return "wait";
  return "note";
}
