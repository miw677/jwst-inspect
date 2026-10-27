import { useState } from "react";
import { InfoButton, NoteDialog } from "./NoteDialog";

/** One line on how to read section 04; the full guide, with every mark explained, sits behind the ⓘ. */
export function StagesHint() {
  const [open, setOpen] = useState(false);
  return (<>
    <p className="flowhint">Five stages; the lit one is where we are. Open a card marked <span className="badge go">pickable today</span> and claim it on the board. <InfoButton label="How to read the stages, in full" onClick={() => setOpen(true)} /></p>
    <NoteDialog title="How to read the stages" items={null} open={open} onClose={() => setOpen(false)}>
      <p>Five stages from solid ground to closing; the lit one is where we are. Each stage opens with what we have and what is missing, then its cards.</p>
      <p>A card marked <span className="badge go">pickable today</span> is work nobody owns yet: open it, read the evidence, and claim it by assigning yourself to its issue on the board. <span className="badge next">next up</span> marks the cards that serve the agreed order, Option B first: pick these before anything else. <span className="badge wait">blocked</span> names what must land first.</p>
      <p>A card whose heading says "done" with a date is cleared: it carries a stamp in its stage's colour, keeps its evidence path, and steps to the end of its stage; the bar under each stage title counts them. A card is done when the repository or a published artifact covers what it asks for, and the card cites it.</p>
      <p>Use the chips to see only what is pickable, blocked, done, or involves another group; "Show every stage" lays all five out at once.</p>
    </NoteDialog>
  </>);
}
