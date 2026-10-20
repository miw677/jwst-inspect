import type { Roadmap } from "../types";
import { useActions } from "../actions";

export function Header({ roadmap, theme, onTheme, onHowTo }: { roadmap: Roadmap; theme: "dark" | "light"; onTheme: () => void; onHowTo: () => void }) {
  const { showStage } = useActions();
  const current = roadmap.where.current;
  const cur = roadmap.stages.find((s) => s.num === current);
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
      </div>
    </header>
  );
}
