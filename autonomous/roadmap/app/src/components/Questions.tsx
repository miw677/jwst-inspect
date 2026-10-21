import { useState } from "react";
import type { Block, Item, Token } from "../types";
import { Inline } from "./Inline";
import { copyText } from "../storage";

/** The exact wording of each ask, with a copy button. Groups are the labelled lines of the words file. */
const plain = (t: Token[]): string => t.map((x) => (x.t === "path" ? x.full : x.t === "issue" ? `#${x.n}` : x.t === "card" ? `card ${x.id}` : x.v)).join("");

function group(blocks: Block[], label: string): Item[] | null {
  const i = blocks.findIndex((b) => b.kind === "para" && b.label === label);
  const next = blocks[i + 1];
  return i >= 0 && next && next.kind === "list" ? next.items : null;
}

export function Questions({ blocks }: { blocks: Block[] }) {
  const [copied, setCopied] = useState<string | null>(null);
  const intro = blocks.find((b) => b.kind === "para" && !b.label);
  const groups: [string, string][] = [["Group 2", "For Group 2"], ["The sponsor", "For the sponsor"]];
  let n = 0;
  if (!groups.some(([label]) => group(blocks, label))) return null;
  return (
    <div className="asks">
      <h3 className="askhead">Questions to ask, word for word</h3>
      {intro && intro.kind === "para" && <p className="small"><Inline tokens={intro.tokens} /></p>}
      {groups.map(([label, title]) => { const items = group(blocks, label); if (!items) return null; return (
        <div className="askgroup" key={label}><h4>{title}</h4>
          {items.map((it, k) => { n += 1; const id = `${label}-${k}`; return (
            <div className="ask" key={id}><span className="n">{n}</span><div className="q"><Inline tokens={it.tokens} /></div>
              <button type="button" className={`clicky${copied === id ? " ok" : ""}`} onClick={() => copyText(plain(it.tokens)).then(() => { setCopied(id); window.setTimeout(() => setCopied(null), 1500); })}>{copied === id ? "Copied" : "Copy"}</button>
            </div>); })}
        </div>); })}
    </div>);
}
