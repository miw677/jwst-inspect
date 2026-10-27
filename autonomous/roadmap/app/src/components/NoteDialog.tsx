import { useEffect, useRef, type ReactNode } from "react";
import type { Block, Item, Token } from "../types";
import { Inline } from "./Inline";

/** Finds the numbered list that follows the labelled line `label` in a notes section. */
export function noteFor(blocks: Block[], label: string): Item[] | null {
  const i = blocks.findIndex((b) => b.kind === "para" && b.label === label);
  if (i < 0) return null;
  const next = blocks[i + 1];
  return next && next.kind === "list" ? next.items : null;
}

/** A small round ⓘ that opens a plain-English note. */
export function InfoButton({ onClick, label }: { onClick: () => void; label: string }) {
  return <button type="button" className="info" aria-label={label} title={label} onClick={(e) => { e.stopPropagation(); onClick(); }}>i</button>;
}

/** The note itself: a title and numbered pieces, each a bold lead and one or two lines, over the dimmed page. */
export function NoteDialog({ title, items, open, onClose, children }: { title: string; items: Item[] | null; open: boolean; onClose: () => void; children?: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { const d = ref.current; if (!d) return; if (open && !d.open) { if (d.showModal) d.showModal(); else d.setAttribute("open", ""); } if (!open && d.open) d.close(); }, [open]);
  useEffect(() => { const d = ref.current; if (!d) return; const h = () => onClose(); d.addEventListener("close", h); return () => d.removeEventListener("close", h); }, [onClose]);
  const lead = (tk: Token[]) => tk.find((x) => x.t === "strong");
  return (
    <dialog className="note" ref={ref} aria-labelledby="note-title" onClick={(e) => { if (e.target === ref.current) ref.current?.close(); }}>
      <div className="fhead"><span className="fstage">In plain words</span><button type="button" className="fclose" aria-label="Close" onClick={() => ref.current?.close()}>×</button></div>
      <h3 id="note-title">{title}</h3>
      <div className="fbody">
        {items ? (<ol className="notelist">{items.map((it, i) => { const l = lead(it.tokens); const rest = it.tokens.filter((x) => x !== l); return (
          <li key={i}><span className="nn">{i + 1}</span><div><div className="nlead">{l && "v" in l ? l.v : ""}</div><div className="ndetail"><Inline tokens={rest} /></div></div></li>); })}</ol>)
          : children ? <div className="notepara">{children}</div> : <p className="small">No note written yet.</p>}
      </div>
    </dialog>);
}
