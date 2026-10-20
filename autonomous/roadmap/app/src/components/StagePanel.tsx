import type { Stage, Card } from "../types";
import { Inline } from "./Inline";
import { Blocks } from "./Blocks";
import { CardRow } from "./CardRow";

export function StagePanel({ stage, visible, litCard, readIds }: { stage: Stage; visible: (c: Card) => boolean; litCard: string | null; readIds: string[] }) {
  const shown = stage.cards.filter(visible);
  return (
    <section className="stage" id={`stage-${stage.num}`} data-stage={stage.num} style={{ ["--h" as string]: stage.hue }}>
      <h2><span className="stagenum">Stage {stage.num}</span> <Inline tokens={stage.title} />{" "}
        {stage.cards.length > 0 && <span className="count">{shown.length === stage.cards.length ? `${stage.cards.length} cards` : `${shown.length} of ${stage.cards.length} cards`}</span>}</h2>
      {stage.qas.length > 0 && (<div className="qas">{stage.qas.map((q, i) => (<div className="qa" key={i}><div className="q">{q.q}</div><div className="a"><Inline tokens={q.tokens} /></div></div>))}</div>)}
      {stage.solid.length > 0 && <div className="solid"><Blocks blocks={stage.solid} /></div>}
      <div className="cards">{shown.map((c) => <CardRow key={c.id} card={c} lit={litCard === c.id} read={readIds.includes(c.id)} />)}</div>
    </section>
  );
}
