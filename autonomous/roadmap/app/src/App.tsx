import { useCallback, useEffect, useMemo, useState } from "react";
import type { Card, Live, Roadmap, Scores } from "./types";
import { useJson, reducedMotion } from "./data";
import { load, store } from "./storage";
import { ActionsContext } from "./actions";
import { Header } from "./components/Header";
import { Scoreboard } from "./components/Scoreboard";
import { ProblemRail } from "./components/ProblemRail";
import { Flow } from "./components/Flow";
import { Toolbar, type Filters } from "./components/Toolbar";
import { StagePanel } from "./components/StagePanel";
import { FocusDialog } from "./components/FocusDialog";
import { Sky } from "./components/Sky";
import { HowToDialog } from "./components/HowToDialog";
import { GapCharts } from "./components/GapCharts";
import { LiveStrip } from "./components/LiveStrip";
import { Blocks } from "./components/Blocks";
import { Fold } from "./components/Fold";
import { ExchangeLanes } from "./components/ExchangeLanes";
import { Questions } from "./components/Questions";
import { StageSummary } from "./components/StageSummary";
import { StagesHint } from "./components/StagesHint";
import { LoopSteps } from "./components/LoopSteps";
import { SectionHead } from "./components/SectionHead";
import { Brains } from "./components/Brains";
import { Cast } from "./components/Cast";
import { ClaimDialog } from "./components/ClaimDialog";
import { WhoPanel } from "./components/WhoPanel";

const MIN = 60 * 1000;

export default function App() {
  const roadmap = useJson<Roadmap>("data/roadmap.json", 0);
  const scores = useJson<Scores>("data/scores.json", 5 * MIN);
  const live = useJson<Live>("data/live.json", 2 * MIN);
  const [theme, setTheme] = useState<"dark" | "light">(() => load("g3-roadmap-theme", "dark"));
  const [selected, setSelected] = useState<number | null>(() => { const raw = load<unknown>("g3-roadmap-stage", null); if (raw === null || raw === undefined || raw === "") return null; const v = Number(raw); return Number.isInteger(v) && v >= 0 && v <= 9 ? v : null; });
  const [showAll, setShowAll] = useState(false);
  const [filters, setFilters] = useState<Filters>({ query: "", state: null, groups: [] });
  const [focusId, setFocusId] = useState<string | null>(null);
  const [lit, setLit] = useState<string | null>(null);
  const [howto, setHowto] = useState(false);
  const [claimId, setClaimId] = useState<string | null>(null);
  const [readIds, setReadIds] = useState<string[]>(() => load("g3-roadmap-read", []));

  useEffect(() => { document.documentElement.toggleAttribute("data-theme", theme === "light"); if (theme === "light") document.documentElement.setAttribute("data-theme", "light"); store("g3-roadmap-theme", theme); }, [theme]);

  const rm = roadmap.data;
  const current = rm?.where.current ?? 2;
  const stageShown = selected !== null && rm?.stages.some((s) => s.num === selected) ? selected : current;
  const allCards = useMemo(() => (rm ? rm.stages.flatMap((s) => s.cards) : []), [rm]);
  const byId = useMemo(() => new Map(allCards.map((c) => [c.id, c])), [allCards]);

  const searching = filters.query.trim() !== "";
  const matches = useCallback((c: Card) => {
    if (filters.state && c.state !== filters.state) return false;
    if (filters.groups.some((g) => !c.groups.includes(g))) return false;
    if (searching) { const q = filters.query.trim().toLowerCase(); if (!c.searchText.includes(q) && !c.body.some((b) => JSON.stringify(b).toLowerCase().includes(q))) return false; }
    return true;
  }, [filters, searching]);
  const stageVisible = (n: number) => showAll || searching || n === stageShown;
  const visibleList = useMemo(() => allCards.filter((c) => stageVisible(c.stage) && matches(c)), [allCards, showAll, searching, stageShown, matches]);

  const showStage = useCallback((n: number) => { setSelected(n); setShowAll(false); store("g3-roadmap-stage", n);
    window.setTimeout(() => { document.getElementById(`stage-${n}`)?.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" }); }, 30); }, []);
  const openCard = useCallback((id: string) => { const c = byId.get(id); if (!c) return; if (!showAll && c.stage !== stageShown) { setSelected(c.stage); store("g3-roadmap-stage", c.stage); }
    setFocusId(id); setReadIds((r) => { if (r.includes(id)) return r; const nr = [...r, id]; store("g3-roadmap-read", nr); return nr; }); history.replaceState(null, "", `#card-${id}`); }, [byId, showAll, stageShown]);
  const closeCard = useCallback(() => { setFocusId(null); history.replaceState(null, "", " "); }, []);
  const claimCard = useCallback((id: string) => setClaimId(id), []);

  useEffect(() => { if (!rm) return; const m = /^#card-(\d\.\d)$/.exec(location.hash); if (m && byId.has(m[1])) openCard(m[1]); }, [rm]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!rm) return <main><p className="small">{roadmap.error ? "Could not read data/roadmap.json." : "Loading the roadmap…"}</p></main>;
  const focusCard = focusId ? byId.get(focusId) ?? null : null;
  return (
    <ActionsContext.Provider value={{ openCard, litCard: setLit, showStage, claimCard }}>
      <Sky />
      <main>
        <Header roadmap={rm} theme={theme} onTheme={() => setTheme(theme === "light" ? "dark" : "light")} onHowTo={() => setHowto(true)} />
        {scores.data && <Scoreboard scores={scores.data} readAt={scores.readAt} error={scores.error} notes={rm.notes} />}
        <LiveStrip live={live.data} readAt={live.readAt} />
        <ProblemRail problem={rm.problem} notes={rm.notes} />
        <section id="loop" className="band">
          <SectionHead n="03" kicker="The big picture">The loop, and where we are in it</SectionHead>
          <Cast notes={rm.notes} />
          <LoopSteps blocks={rm.loop} />
          <Blocks blocks={rm.loop.filter((b) => b.kind !== "list")} />
          <Brains blocks={rm.brains} />
        </section>
        <section id="stages">
        <SectionHead n="04">What is done, what is left, what you can pick up</SectionHead>
        <StagesHint />
        <StageSummary stages={rm.stages} />
        <Flow stages={rm.stages} current={current} selected={stageShown} showAll={showAll} onSelect={showStage} />
        <Toolbar filters={filters} onChange={setFilters} showAll={showAll} onShowAll={() => setShowAll(!showAll)} shown={visibleList.length} total={allCards.length} />
        {rm.stages.filter((s) => stageVisible(s.num) && !(searching && (s.cards.length === 0 || !s.cards.some(matches)))).map((s) => (
          <StagePanel key={s.num} stage={s} visible={matches} litCard={lit} readIds={readIds} />))}
        </section>
        {scores.data && <GapCharts scores={scores.data} text={rm.gap} />}
        <section id="exchange"><SectionHead n="06">What we exchange with the other groups</SectionHead><ExchangeLanes blocks={rm.exchange} /><Questions blocks={rm.questions} /><Fold summary="The same eleven items as a table"><Blocks blocks={rm.exchange} /></Fold></section>
        <section id="board"><SectionHead n="07">Keeping the board honest</SectionHead><Fold summary="Three fixes for the GitLab board"><Blocks blocks={rm.board} /></Fold></section>
        <footer><p>Cards open in a reading view; previous and next walk the visible cards. "Blocked by" chips light up the card they point at and jump to it. Dashed paths unpack into clickable pieces. The + on a card claims it in the words file, and the panel at the bottom right lists who is on what. What you opened and which stage you were on are remembered on this device only. The page renders itself from <code>data/roadmap.json</code> (the words, exported from the cards Markdown), <code>data/scores.json</code> (Group 2's records) and <code>data/live.json</code> (the workstation publisher), re-reading the last two on a timer.</p></footer>
        <FocusDialog card={focusCard} list={visibleList} onClose={closeCard} />
        <HowToDialog roadmap={rm} open={howto} onClose={() => setHowto(false)} />
        <ClaimDialog card={claimId ? byId.get(claimId) ?? null : null} edit={rm.edit} onClose={() => setClaimId(null)} />
        <WhoPanel cards={allCards} />
      </main>
    </ActionsContext.Provider>
  );
}
