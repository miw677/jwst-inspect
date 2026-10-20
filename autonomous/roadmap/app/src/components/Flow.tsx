import type { Stage } from "../types";

export function Flow({ stages, current, selected, showAll, onSelect }: { stages: Stage[]; current: number; selected: number; showAll: boolean; onSelect: (n: number) => void }) {
  return (
    <div className="flowwrap">
      <div className="flow" role="tablist" aria-label="Stages">
        {stages.map((s) => (
          <button type="button" key={s.num} className={`node ${s.num < current ? "done" : s.num === current ? "now" : "next"}`}
            style={{ ["--h" as string]: s.hue }} aria-pressed={!showAll && s.num === selected} onClick={() => onSelect(s.num)}>
            <span className="nn">Stage {s.num}</span><span className="nt">{s.short}</span>
            <span className="nc">{s.cards.length ? `${s.cards.length} cards` : "what is already solid"}</span>
          </button>
        ))}
      </div>
    </div>
  );
}
