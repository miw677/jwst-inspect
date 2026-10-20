import type { Stage, Card } from "../types";
import { Inline } from "./Inline";
import { Blocks } from "./Blocks";
import { CardRow } from "./CardRow";

function qaKind(label: string): string {
  const l = label.toLowerCase();
  if (l.startsWith("what is missing") || l.startsWith("missing")) return "missing";
  if (l.startsWith("what we have") || l.startsWith("have")) return "have";
  return "";
}

export function StagePanel({ stage, visible, litCard, readIds }: { stage: Stage; visible: (c: Card) => boolean; litCard: string | null; readIds: string[] }) {
  const shown = stage.cards.filter(visible);
  return (
    <section className={`stage tier-${stage.tier}`} id={`stage-${stage.num}`} data-stage={stage.num}>
      <h2><span className="stagenum">Stage {stage.num}</span> <Inline tokens={stage.title} />{" "}
        {stage.cards.length > 0 && <span className="count">{shown.length === stage.cards.length ? `${stage.cards.length} cards` : `${shown.length} of ${stage.cards.length} cards`}</span>}</h2>
      {stage.qas.length > 0 && (<div className={`qas${stage.qas.some((q) => q.blocks) ? " split" : ""}`}>{stage.qas.map((q, i) => (
        <div className={`qa ${qaKind(q.q)}`} key={i}><div className="q">{q.q}</div>
          <div className="a">{q.blocks ? <Blocks blocks={q.blocks} /> : <Inline tokens={q.tokens} />}</div></div>))}</div>)}
      {stage.solid.length > 0 && <div className="solid"><Blocks blocks={stage.solid} /></div>}
      <div className="cards">{shown.map((c) => <CardRow key={c.id} card={c} lit={litCard === c.id} read={readIds.includes(c.id)} />)}</div>
    </section>
  );
}
