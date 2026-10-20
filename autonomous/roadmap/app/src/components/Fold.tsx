import type { ReactNode } from "react";
/** A one-line summary that opens inline; used only for secondary material. */
export function Fold({ summary, children }: { summary: string; children: ReactNode }) {
  return (<details className="fold"><summary>{summary}</summary>{children}</details>);
}
