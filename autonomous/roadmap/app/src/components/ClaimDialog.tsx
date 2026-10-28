import { useEffect, useRef, useState } from "react";
import type { Card, Roadmap } from "../types";
import { copyText, load, store } from "../storage";

/** The + on a card: a claim is one line in the words file, committed on the roadmap branch, which rebuilds the page. */
export function ClaimDialog({ card, edit, onClose }: { card: Card | null; edit: Roadmap["edit"]; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const [name, setName] = useState<string>(() => load("g3-roadmap-name", ""));
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    const d = ref.current; if (!d) return;
    if (card && !d.open) { if (d.showModal) d.showModal(); else d.setAttribute("open", ""); }
    if (!card && d.open) d.close();
  }, [card]);
  useEffect(() => { const d = ref.current; if (!d) return; const h = () => onClose(); d.addEventListener("close", h); return () => d.removeEventListener("close", h); }, [onClose]);
  const trimmed = name.trim();
  const names = card ? [...card.who.filter((w) => w.toLowerCase() !== trimmed.toLowerCase()), ...(trimmed ? [trimmed] : [])] : [];
  const line = `- *Who:* ${names.join(", ")}`;
  const already = !!card && !!trimmed && card.who.some((w) => w.toLowerCase() === trimmed.toLowerCase());
  const blob = card ? `${edit.blobUrl}#L${card.whoLine ?? ""}` : edit.blobUrl;
  return (
    <dialog className="note" id="claim" ref={ref} aria-labelledby="claim-title" onClick={(e) => { if (e.target === ref.current) ref.current?.close(); }}>
      {card && (<>
        <div className="fhead"><span className="fstage">Stage {card.stage} · card {card.id}</span><button type="button" className="fclose" aria-label="Close" onClick={() => ref.current?.close()}>×</button></div>
        <h3 id="claim-title">{card.who.length ? "Join this card" : "Claim this card"}: {card.titleText}</h3>
        <div className="fbody">
          <p>This page has no server, so a claim is one line in the words file. Your commit on the <code>roadmap</code> branch rebuilds the page within a few minutes.</p>
          <label htmlFor="claim-name">Your name, as it should appear on the card</label>
          <input id="claim-name" type="text" value={name} placeholder="First name" autoComplete="off"
            onChange={(e) => { setName(e.target.value); store("g3-roadmap-name", e.target.value); }} />
          {card.who.length > 0 && <p className="small">Already on it: {card.who.join(", ")}{already ? ", including you" : ""}.</p>}
          <ol>
            <li>Copy the Who line for this card:<code className="line">{line}</code></li>
            <li>Open the words file in GitLab's editor, find <strong>Card {card.id}</strong> (search for <code>### Card {card.id}</code>), and {card.who.length ? "replace its Who line with the copied one" : "paste the line under its Iterate line"}.</li>
            <li>Commit to <code>roadmap</code>. The board issue stays the formal assignment; say so in the group chat as before.</li>
          </ol>
          <div className="actions">
            <button type="button" disabled={!trimmed} onClick={() => copyText(line).then(() => { setCopied(true); window.setTimeout(() => setCopied(false), 1500); })}>{copied ? "Line copied" : "Copy the line"}</button>
            <a className="primary" href={edit.editUrl} target="_blank" rel="noopener noreferrer">Open the words file in GitLab's editor ↗</a>
            <a href={blob} target="_blank" rel="noopener noreferrer">See this card's lines ↗</a>
          </div>
        </div>
      </>)}
    </dialog>
  );
}
