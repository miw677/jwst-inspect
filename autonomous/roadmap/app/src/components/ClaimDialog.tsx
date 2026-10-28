import { useEffect, useRef, useState } from "react";
import type { Card, Roadmap } from "../types";
import { copyText, load, store } from "../storage";

/** The + on a card: copy the Who line with your name on it, then open the words file in GitLab's editor on that card's Who line. */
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
  // GitLab's editor centres and highlights the line named in the hash, so the button lands on this card's Who line.
  const editHere = card?.whoLine ? `${edit.editUrl}#L${card.whoLine}` : edit.editUrl;
  return (
    <dialog className="note" id="claim" ref={ref} aria-labelledby="claim-title" onClick={(e) => { if (e.target === ref.current) ref.current?.close(); }}>
      {card && (<>
        <div className="fhead"><span className="fstage">Stage {card.stage} · card {card.id}</span><button type="button" className="fclose" aria-label="Close" onClick={() => ref.current?.close()}>×</button></div>
        <h3 id="claim-title">{card.who.length ? "Join this card" : "Claim this card"}: {card.titleText}</h3>
        <div className="fbody">
          <label htmlFor="claim-name">Your name, as it should appear on the card</label>
          <input id="claim-name" type="text" value={name} placeholder="First name" autoComplete="off"
            onChange={(e) => { setName(e.target.value); store("g3-roadmap-name", e.target.value); }} />
          {card.who.length > 0 && <p className="small">Already on it: {card.who.join(", ")}{already ? ", including you" : ""}.</p>}
          <code className="line">{line}</code>
          <div className="actions">
            <button type="button" disabled={!trimmed} onClick={() => copyText(line).then(() => { setCopied(true); window.setTimeout(() => setCopied(false), 1500); })}>{copied ? "Line copied" : "Copy the line"}</button>
            <a className="primary" href={editHere} target="_blank" rel="noopener noreferrer">Open the editor on this card's Who line ↗</a>
          </div>
          <p className="small">GitLab opens the words file{card.whoLine ? ` with line ${card.whoLine} highlighted` : ""}. Paste over that line, commit to <code>roadmap</code>, and the page rebuilds within a few minutes.</p>
        </div>
      </>)}
    </dialog>
  );
}
