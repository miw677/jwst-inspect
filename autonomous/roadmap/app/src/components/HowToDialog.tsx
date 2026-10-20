import { useEffect, useRef } from "react";
import type { Roadmap } from "../types";
import { Inline } from "./Inline";
import { Blocks } from "./Blocks";

export function HowToDialog({ roadmap, open, onClose }: { roadmap: Roadmap; open: boolean; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { const d = ref.current; if (!d) return; if (open && !d.open) { if (d.showModal) d.showModal(); else d.setAttribute("open", ""); } if (!open && d.open) d.close(); }, [open]);
  useEffect(() => { const d = ref.current; if (!d) return; const h = () => onClose(); d.addEventListener("close", h); return () => d.removeEventListener("close", h); }, [onClose]);
  return (
    <dialog id="howto" ref={ref} aria-labelledby="howto-title" onClick={(e) => { if (e.target === ref.current) ref.current?.close(); }}>
      <div className="fhead"><span className="fstage">Guide</span><button type="button" className="fclose" aria-label="Close" onClick={() => ref.current?.close()}>×</button></div>
      <h3 id="howto-title">How to read this page</h3>
      <div className="fbody"><p><Inline tokens={roadmap.purpose} fullPaths /></p><Blocks blocks={roadmap.rules} fullPaths /></div>
    </dialog>
  );
}
