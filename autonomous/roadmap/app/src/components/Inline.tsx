import type { Token } from "../types";
import { PathChip } from "./PathChip";
import { useActions } from "../actions";

/** Renders a token list. No raw HTML ever reaches the page. */
export function Inline({ tokens, fullPaths = false }: { tokens: Token[]; fullPaths?: boolean }) {
  const actions = useActions();
  return (
    <>
      {tokens.map((tk, i) => {
        switch (tk.t) {
          case "text": return <span key={i}>{tk.v}</span>;
          case "strong": return <strong key={i}>{tk.v}</strong>;
          case "em": return <em key={i}>{tk.v}</em>;
          case "code": return <code key={i}>{tk.v}</code>;
          case "path": return <PathChip key={i} kind={tk.kind} full={tk.full} url={tk.url} branch={tk.branch} missing={tk.missing} fullLabel={fullPaths} />;
          case "issue": return <a key={i} className="issue" href={tk.url} target="_blank" rel="noopener">#{tk.n}</a>;
          case "card": return (
            <a key={i} className="dep" href={`#card-${tk.id}`} data-dep={tk.id}
              onClick={(e) => { e.preventDefault(); e.stopPropagation(); actions.openCard(tk.id); }}
              onMouseEnter={() => actions.litCard(tk.id)} onMouseLeave={() => actions.litCard(null)}>card {tk.id}</a>);
        }
      })}
    </>
  );
}
