import type { Roadmap } from "../types";
import { Inline } from "./Inline";
import { useActions } from "../actions";

export function Header({ roadmap, theme, onTheme, onHowTo, scoresDate }: { roadmap: Roadmap; theme: "dark" | "light"; onTheme: () => void; onHowTo: () => void; scoresDate: string | null }) {
  const { showStage, openCard } = useActions();
  const current = roadmap.where.current;
  const cur = roadmap.stages.find((s) => s.num === current);
  const changedCards = roadmap.stages.flatMap((s) => s.cards).filter((c) => c.changed).sort((a, b) => (b.changed! > a.changed! ? 1 : -1));
  const byDate = new Map<string, typeof changedCards>(); changedCards.forEach((c) => { const l = byDate.get(c.changed!) ?? []; l.push(c); byDate.set(c.changed!, l); });
  const recentDates = [...byDate.keys()].slice(0, 2);
  return (
    <header className="top">
      <div className="tleft">
        <div className="eyebrow">{roadmap.eyebrow}</div>
        <h1>{roadmap.title}</h1>
        <p className="tag">{roadmap.tagline}</p>
      </div>
      <div className="tright">
        <div className={`where tier-${cur?.tier ?? "green"}`}>
          <div className="wlabel">Where we are</div>
          <ol className="dots">
            {roadmap.stages.map((s) => (
              <li key={s.num} className={`dot tier-${s.tier} ${s.num < current ? "done" : s.num === current ? "now" : "next"}`}>
                <button type="button" title={`Stage ${s.num}: ${s.short}`} aria-label={`Stage ${s.num}: ${s.short}`} onClick={() => showStage(s.num)}>
                  <span className="d" /><span className="dl">{s.num}</span>
                </button>
              </li>
            ))}
          </ol>
          <div className="wtext"><strong>Stage {current}</strong> · {cur?.short}</div>
        </div>
        <p className="small">
          <button type="button" className="howto" onClick={onHowTo}>How to read this page</button>{" "}
          <button type="button" className="theme" onClick={onTheme} aria-label="Switch theme">{theme === "light" ? "Dark theme" : "Light theme"}</button>
        </p>
        <p className="small">{roadmap.wordsChanged ? `Words last changed ${roadmap.wordsChanged} · ` : ""}<Inline tokens={roadmap.where.note} /></p>
      </div>
      {(recentDates.length > 0 || scoresDate) && (
        <div className="whatchanged"><span className="wclabel">What changed</span>
          {scoresDate && <span className="wcitem">score reading {scoresDate}</span>}
          {recentDates.map((d) => { const l = byDate.get(d)!; return l.length > 3
            ? <span key={d} className="wcitem">{l.length} cards · {d}</span>
            : l.map((c) => <button type="button" key={c.id} className="wcitem clicky" onClick={() => openCard(c.id)}>card {c.id} · {d}</button>); })}
        </div>)}
    </header>
  );
}
