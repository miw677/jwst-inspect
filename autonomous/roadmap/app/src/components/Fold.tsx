import { useState, type ReactNode } from "react";

/** A labelled fold whose body slides open instead of snapping; the body stays mounted so the layout is stable. */
export function Fold({ summary, children }: { summary: string; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <div className={`fold ${open ? "open" : ""}`}>
      <button type="button" className="summary" aria-expanded={open} onClick={() => setOpen(!open)}>{summary}</button>
      <div className={`reveal${open ? " open" : ""}`} aria-hidden={!open} {...({ inert: open ? undefined : "" } as object)}><div className="revealinner">{children}</div></div>
    </div>);
}
