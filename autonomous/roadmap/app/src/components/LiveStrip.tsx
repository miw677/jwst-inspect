import type { Live } from "../types";

/** What the workstation publisher last reported. Hidden until the first live.json with a timestamp arrives. */
export function LiveStrip({ live, readAt }: { live: Live | null; readAt: Date | null }) {
  if (!live || !live.generated) return null;
  const claims = Object.entries(live.claims || {});
  return (
    <section id="live-strip" className="livestrip">
      <h2>On the workstation right now <span className="live ok" title={readAt ? `live.json read ${readAt.toLocaleTimeString()}` : ""}>live</span></h2>
      <p className="small">Published {live.generated.replace("T", " ").replace("Z", " UTC")}.</p>
      <div className="livegrid">
        <div className="qa"><div className="q">Queue</div><div className="a">{live.queue.length ? live.queue.map((j) => `${j.name} (${j.state})`).join(", ") : "nothing running"}</div></div>
        <div className="qa"><div className="q">Latest verdicts</div><div className="a">{live.verdicts.length ? live.verdicts.map((v) => `${v.head}: ${v.verdict}`).join(" · ") : "none yet"}</div></div>
        <div className="qa"><div className="q">Claimed cards</div><div className="a">{claims.length ? claims.map(([k, v]) => `${k}: ${v.join(", ")}`).join(" · ") : "no one has claimed a card yet"}</div></div>
      </div>
    </section>
  );
}
