import { useEffect, useState } from "react";
import type { Card } from "../types";
import { Inline } from "./Inline";
import { useActions } from "../actions";
import { load, store } from "../storage";
import { reducedMotion } from "../data";

/** A collapsed card: one row that opens the reading view. */
export function CardRow({ card, lit, read }: { card: Card; lit: boolean; read: boolean }) {
  const { openCard, claimCard } = useActions();
  // A cleared card stamps itself once per device the first time this viewer sees it cleared; after that it rests.
  const [fresh, setFresh] = useState(false);
  useEffect(() => {
    if (!card.done) return;
    const seen = load<string[]>("g3-roadmap-cleared-seen", []);
    if (seen.includes(card.id)) return;
    if (!reducedMotion()) setFresh(true);
    store("g3-roadmap-cleared-seen", [...seen, card.id]);
  }, [card.id, card.done]);
  const doneState = card.done ? card.states.find((s) => /^done\s+\d{4}-\d{2}-\d{2}/i.test(s.map((t) => ("v" in t ? t.v : "")).join(""))) : undefined;
  const claimLabel = card.who.length ? `Join card ${card.id}` : `Claim card ${card.id}`;
  return (
    <div className={`card ${lit ? "lit" : ""} ${read ? "read" : ""} ${card.done ? "cleared" : ""} ${fresh ? "fresh" : ""}`} id={`card-${card.id}`} data-state={card.state}>
      <div className="crow" role="button" tabIndex={0} onClick={() => openCard(card.id)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openCard(card.id); } }}>
        <span className="cid">{card.id}</span>
        <span className="ctitle"><Inline tokens={card.title} />{card.done && <span className="stamp" aria-label="cleared">cleared</span>}</span>
        {card.done ? (
          <span className="gist cleared"><Inline tokens={doneState ?? []} />{card.evidence && <> · <Inline tokens={[card.evidence]} /></>}</span>
        ) : (<>
          <span className="badges">
            {card.states.map((s, i) => <span key={i} className={`badge ${badgeClass(s.map((t) => ("v" in t ? t.v : "")).join(" "))}`}><Inline tokens={s} /></span>)}
            {card.who.length > 0 && <span className="who" title={card.whoSince ? `on it since ${card.whoSince}` : "on it"}>{card.who.join(", ")}{card.whoSince && <span className="since"> · since {card.whoSince}</span>}</span>}
          </span>
          <span className="gist">{card.gist}{card.changed && <span className="changed"> · changed {card.changed}</span>}</span>
        </>)}
        <span className="ocol">
          {!card.done && <button type="button" className="claim" aria-label={claimLabel} title={claimLabel} onClick={(e) => { e.stopPropagation(); claimCard(card.id); }} onKeyDown={(e) => e.stopPropagation()}>+</button>}
          <span className="opencue" aria-hidden="true">Open ›</span>
        </span>
      </div>
    </div>
  );
}

export function badgeClass(text: string): string {
  const s = text.toLowerCase().trim();
  if (s === "next up") return "next";
  if (s.includes("pickable")) return "go";
  if (s.includes("done") || s.includes("delivered") || s.includes("in progress")) return "done";
  if (s.includes("blocked") || s.includes("needs")) return "wait";
  return "note";
}
