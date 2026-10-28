import { useMemo, useState } from "react";
import type { Card } from "../types";
import { useActions } from "../actions";
import { load, store } from "../storage";

/** A floating panel, collapsed to a pill, that lists who is on which cards (from the cards' Who lines). */
export function WhoPanel({ cards }: { cards: Card[] }) {
  const { openCard, litCard } = useActions();
  const [open, setOpen] = useState<boolean>(() => load("g3-roadmap-whopanel", false));
  const people = useMemo(() => {
    const byKey = new Map<string, { name: string; cards: Card[] }>();
    for (const c of cards) for (const w of c.who) {
      const k = w.toLowerCase();
      const e = byKey.get(k) ?? { name: w, cards: [] };
      e.cards.push(c); byKey.set(k, e);
    }
    return [...byKey.values()].sort((a, b) => a.name.localeCompare(b.name));
  }, [cards]);
  const claimed = cards.filter((c) => c.who.length > 0 && !c.done).length;
  const free = cards.filter((c) => c.who.length === 0 && !c.done && c.state === "go").length;
  const toggle = () => { setOpen(!open); store("g3-roadmap-whopanel", !open); };
  const title = (c: Card) => (c.titleText.length > 52 ? c.titleText.slice(0, 50).replace(/\s+\S*$/, "") + "…" : c.titleText);
  return (
    <aside className={`whopanel ${open ? "open" : "closed"}`} aria-label="Who is on what">
      <button type="button" className="wpbtn" aria-expanded={open} onClick={toggle}>
        Who is on what <span className="wpcount">· {people.length} {people.length === 1 ? "person" : "people"}, {claimed} {claimed === 1 ? "card" : "cards"}</span>
        <span className="wpcaret" aria-hidden="true">{open ? "▾" : "▴"}</span>
      </button>
      {open && (
        <div className="wpbody">
          {people.length === 0 && <p className="wpnone">No one has claimed a card yet. Press + on a card to be the first.</p>}
          {people.map((p) => (
            <div key={p.name}>
              <div className="wpperson">{p.name}</div>
              {p.cards.map((c) => (
                <button key={c.id} type="button" className="wpcard" onClick={() => openCard(c.id)} onMouseEnter={() => litCard(c.id)} onMouseLeave={() => litCard(null)}>
                  <span className="cid">{c.id}</span>{title(c)}{c.whoSince && <span className="small"> · since {c.whoSince}</span>}
                </button>))}
            </div>))}
          <p className="wpnone">{free} pickable {free === 1 ? "card has" : "cards have"} no one yet.</p>
        </div>)}
    </aside>
  );
}
