import { useState } from "react";
import type { Block, Token } from "../types";
import { Inline } from "./Inline";
import { InfoButton, NoteDialog, noteFor } from "./NoteDialog";

const TITLE = "Who does what, in plain words";

/** The three groups as a cast (track, car and drivers, eyes), drawn from the first three pieces of the "Who does what" note; the full lap sits behind the info button. */
export function Cast({ notes }: { notes: Block[] }) {
  const [open, setOpen] = useState(false);
  const items = noteFor(notes, "Who does what");
  if (!items || items.length < 3) return null;
  const who = (lead: string) => (lead.startsWith("We ") ? "Group 3 · us" : lead.split(" ").slice(0, 2).join(" "));
  const split = (tokens: Token[]) => { const lead = tokens.find((t) => t.t === "strong"); return { lead: lead && "v" in lead ? lead.v : "", rest: tokens.filter((t) => t !== lead) }; };
  return (
    <>
      <div className="castrow">
        <div className="cast">
          {items.slice(0, 3).map((it, i) => { const { lead, rest } = split(it.tokens); return (
            <div className="castcard" key={i}><div className="who">{who(lead)}</div><div className="lead">{lead}</div><div className="detail"><Inline tokens={rest} /></div></div>); })}
        </div>
        <p className="castline">Pictures flow from us to them; eyes come back. The full lap, in plain words: <InfoButton onClick={() => setOpen(true)} label={TITLE} /></p>
      </div>
      <NoteDialog title={TITLE} items={items} open={open} onClose={() => setOpen(false)} />
    </>);
}
