import { useEffect, useRef, useState } from "react";
import type { Card } from "../types";
import { Inline } from "./Inline";
import { Blocks } from "./Blocks";
import { badgeClass } from "./CardRow";
import { useActions } from "../actions";
import { copyText } from "../storage";

/** The reading view: one card over the dimmed page, with previous and next through the visible cards. */
export function FocusDialog({ card, list, onClose }: { card: Card | null; list: Card[]; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const { openCard, litCard } = useActions();
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    const d = ref.current; if (!d) return;
    if (card && !d.open) { if (d.showModal) d.showModal(); else d.setAttribute("open", ""); }
    if (!card && d.open) d.close();
  }, [card]);
  useEffect(() => { const d = ref.current; if (!d) return; const h = () => onClose(); d.addEventListener("close", h); return () => d.removeEventListener("close", h); }, [onClose]);
  useEffect(() => { const b = ref.current?.querySelector<HTMLElement>(".fbody"); if (b) b.scrollTop = 0; }, [card?.id]);
  const i = card ? list.findIndex((c) => c.id === card.id) : -1;
  const prev = i > 0 ? list[i - 1] : null; const next = i >= 0 && i < list.length - 1 ? list[i + 1] : null;
  return (
    <dialog id="focus" ref={ref} aria-labelledby="ftitle" onClick={(e) => { if (e.target === ref.current) ref.current?.close(); }}>
      {card && (<>
        <div className="fhead"><span className="fstage">Stage {card.stage} · card {card.id}</span><button type="button" className="fclose" aria-label="Close" onClick={() => ref.current?.close()}>×</button></div>
        <h3 id="ftitle"><Inline tokens={card.title} /></h3>
        <div className="badges">{card.states.map((s, k) => <span key={k} className={`badge ${badgeClass(s.map((t) => ("v" in t ? t.v : "")).join(" "))}`}><Inline tokens={s} /></span>)}</div>
        <div className="fbody">
          <div className="chips">
            {card.deps.map((d) => <a key={d} className="dep chip" href={`#card-${d}`} onClick={(e) => { e.preventDefault(); openCard(d); }} onMouseEnter={() => litCard(d)} onMouseLeave={() => litCard(null)}>blocked by {d}</a>)}
            {card.unblocks.map((d) => <a key={"u" + d} className="dep chip blk" href={`#card-${d}`} onClick={(e) => { e.preventDefault(); openCard(d); }} onMouseEnter={() => litCard(d)} onMouseLeave={() => litCard(null)}>unblocks {d}</a>)}
            {card.unblocksStage.map((n) => <span key={"s" + n} className="chip blk">unblocks Stage {n}</span>)}
          </div>
          <Blocks blocks={card.body} />
        </div>
        <div className="ffoot">
          <button type="button" disabled={!prev} onClick={() => prev && openCard(prev.id)}>← Previous</button>
          <button type="button" onClick={() => copyText(`${location.href.split("#")[0]}#card-${card.id}`).then(() => { setCopied(true); window.setTimeout(() => setCopied(false), 1500); })}>{copied ? "Link copied" : "Copy link to this card"}</button>
          <button type="button" disabled={!next} onClick={() => next && openCard(next.id)}>Next →</button>
        </div>
      </>)}
    </dialog>
  );
}
