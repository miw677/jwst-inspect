import type { Tier } from "./types";

/** Loot tiers for a score from 0 to 1. Blue starts at 0.60, Group 2's own perception floor; purple at 0.90; mythic at 0.95. */
export function tierFor(v: number): Tier {
  if (v >= 0.95) return "orange"; if (v >= 0.9) return "purple"; if (v >= 0.6) return "blue";
  if (v >= 0.4) return "green"; if (v >= 0.2) return "white"; return "gray";
}
/** Rarity names, as in loot tiers: gray, common (white), uncommon (green), rare (blue), epic (purple), mythic (orange). */
export const TIER_NAME: Record<Tier, string> = { gray: "gray", white: "common", green: "uncommon", blue: "rare", purple: "epic", orange: "mythic" };
export const TIER_LABEL: Record<Tier, string> = { gray: "gray tier", white: "common tier", green: "uncommon tier", blue: "rare tier · floor cleared", purple: "epic tier", orange: "mythic tier" };
export const TIER_BOUNDS: { tier: Tier; from: number }[] = [
  { tier: "gray", from: 0 }, { tier: "white", from: 0.2 }, { tier: "green", from: 0.4 }, { tier: "blue", from: 0.6 }, { tier: "purple", from: 0.9 }, { tier: "orange", from: 0.95 },
];
