import type { Block, Item } from "../types";
import { Inline } from "./Inline";

const plainText = (t: Item["tokens"]) => t.map((x) => ("v" in x ? x.v : "")).join("");

/** A list item labelled "Video" carries "path | caption": shown as a silent, looping clip with its caption. */
function VideoItem({ it }: { it: Item }) {
  const text = plainText(it.tokens); const bar = text.indexOf("|");
  const src = (bar >= 0 ? text.slice(0, bar) : text).trim(); const caption = bar >= 0 ? text.slice(bar + 1).trim() : "";
  return (
    <li className="vidli">
      <figure className="vid">
        <video src={src} controls muted loop playsInline preload="metadata" />
        {caption && <figcaption>{caption}</figcaption>}
      </figure>
    </li>);
}

function Items({ items, fullPaths }: { items: Item[]; fullPaths?: boolean }) {
  const Tag = items[0]?.ordered ? "ol" : "ul";
  return (
    <Tag>
      {items.map((it, i) => it.label === "Video" ? <VideoItem key={i} it={it} /> : (
        <li key={i}>
          {it.label && <span className="k">{it.label}</span>}{it.label ? " " : ""}<Inline tokens={it.tokens} fullPaths={fullPaths} />
          {it.items && <Items items={it.items} fullPaths={fullPaths} />}
        </li>
      ))}
    </Tag>
  );
}

/** Renders generic blocks: paragraphs (labelled or plain), lists, tables, code. */
export function Blocks({ blocks, fullPaths = false, askLines = false }: { blocks: Block[]; fullPaths?: boolean; askLines?: boolean }) {
  return (
    <>
      {blocks.map((b, i) => {
        if (b.kind === "para") {
          if (b.label && askLines) return (<div className="qa" key={i}><div className="q">{b.label}</div><div className="a"><Inline tokens={b.tokens} fullPaths={fullPaths} /></div></div>);
          return (<p key={i}>{b.label && <><span className="k">{b.label}</span> </>}<Inline tokens={b.tokens} fullPaths={fullPaths} /></p>);
        }
        if (b.kind === "list") return <Items key={i} items={b.items} fullPaths={fullPaths} />;
        if (b.kind === "code") return <pre className="diagram" key={i}>{b.text}</pre>;
        return (
          <div className="tablewrap" key={i}>
            <table>
              <thead><tr>{b.head.map((c, j) => <th key={j}><Inline tokens={c} /></th>)}</tr></thead>
              <tbody>{b.rows.map((r, j) => (<tr key={j}>{r.map((c, k) => <td key={k}><Inline tokens={c} /></td>)}</tr>))}</tbody>
            </table>
          </div>
        );
      })}
    </>
  );
}
