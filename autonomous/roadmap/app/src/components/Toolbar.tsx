export interface Filters { query: string; state: string | null; groups: string[] }

export function Toolbar({ filters, onChange, showAll, onShowAll, shown, total }: { filters: Filters; onChange: (f: Filters) => void; showAll: boolean; onShowAll: () => void; shown: number; total: number }) {
  const chip = (label: string, kind: "state" | "group", value: string) => {
    const on = kind === "state" ? filters.state === value : filters.groups.includes(value);
    const toggle = () => kind === "state" ? onChange({ ...filters, state: on ? null : value })
      : onChange({ ...filters, groups: on ? filters.groups.filter((g) => g !== value) : [...filters.groups, value] });
    return <button type="button" className="chip f" aria-pressed={on} onClick={toggle}>{label}</button>;
  };
  const filtering = filters.query.trim() !== "" || filters.state !== null || filters.groups.length > 0;
  return (
    <div className="toolbar" id="toolbar">
      <input type="search" value={filters.query} placeholder="Search every stage: titles, text, paths" aria-label="Search cards" onChange={(e) => onChange({ ...filters, query: e.target.value })} />
      <div className="chips" role="group" aria-label="Filter cards">
        {chip("Pickable today", "state", "go")}{chip("Blocked", "state", "wait")}{chip("Done or in progress", "state", "done")}
        {chip("Involves Group 2", "group", "g2")}{chip("Involves Group 1", "group", "g1")}
      </div>
      <div className="tools">
        <button type="button" id="allstages" aria-pressed={showAll} onClick={onShowAll}>Show every stage</button>
        <span className="shown">{filtering ? `${shown} of ${total} cards match` : ""}</span>
      </div>
    </div>
  );
}
