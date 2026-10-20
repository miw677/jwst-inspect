import type { ReactNode } from "react";
/** Numbered section title, so the page reads as a sequence. */
export function SectionHead({ n, children, kicker }: { n: string; children: ReactNode; kicker?: string }) {
  return (<div className="sechead">{kicker && <div className="kicker">{kicker}</div>}<h2><span className="secnum">{n}</span>{children}</h2></div>);
}
