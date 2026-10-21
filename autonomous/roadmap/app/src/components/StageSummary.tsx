import type { Stage, CardState } from "../types";

const LABEL: Record<CardState, string> = { go: "pickable today", done: "done or in progress", wait: "blocked", note: "not started" };

/** One line of counts over every card, so the section reads as a to-do list before anyone opens a stage. */
export function StageSummary({ stages }: { stages: Stage[] }) {
  const cards = stages.flatMap((s) => s.cards);
  const n = (k: CardState) => cards.filter((c) => c.state === k).length;
  return (
    <p className="stagesum"><span className="k">Right now, across {cards.length} cards:</span>
      {(["go", "done", "wait", "note"] as CardState[]).filter((k) => n(k) > 0).map((k) => <span className={`badge ${k}`} key={k}>{n(k)} {LABEL[k]}</span>)}
    </p>);
}
