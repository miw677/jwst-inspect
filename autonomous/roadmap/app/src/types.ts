export type Token =
  | { t: "text"; v: string }
  | { t: "strong"; v: string }
  | { t: "em"; v: string }
  | { t: "code"; v: string }
  | { t: "path"; kind: "repo" | "box" | "branch" | "fork"; full: string; url: string; branch?: string; missing?: boolean }
  | { t: "issue"; n: number; url: string }
  | { t: "card"; id: string };

export interface Item { label: string | null; tokens: Token[]; ordered: boolean; items?: Item[] }
export type Block =
  | { kind: "para"; label: string | null; tokens: Token[] }
  | { kind: "list"; items: Item[] }
  | { kind: "table"; head: Token[][]; rows: Token[][][] }
  | { kind: "code"; text: string };

export type CardState = "go" | "wait" | "done" | "note";
export interface Card {
  id: string; title: Token[]; titleText: string; states: Token[][]; state: CardState; gist: string;
  deps: string[]; unblocks: string[]; unblocksStage: number[]; groups: string[]; stage: number; body: Block[]; searchText: string;
  changed: string | null; added: string | null;
  done: string | null; next: boolean; evidence: Token | null;
  who: string[]; whoSince: string | null; whoLine: number | null;
}
export type Tier = "gray" | "white" | "green" | "blue" | "purple" | "orange";
export interface Stage { num: number; title: Token[]; short: string; hue: number; tier: Tier; qas: { q: string; tokens: Token[]; blocks?: Block[] }[]; solid: Block[]; cards: Card[] }
export interface Roadmap {
  wordsChanged: string | null; generated: string; draft: string; title: string; eyebrow: string; tagline: string; purpose: Token[]; rules: Block[];
  where: { current: number; note: Token[] }; problem: { steps: { n: number; role: string | null; head: Token[]; headFull: Token[]; body: Token[] }[]; rest: Block[] };
  loop: Block[]; brains: Block[]; gap: Block[]; notes: Block[]; exchange: Block[]; questions: Block[]; board: Block[]; stages: Stage[];
  edit: { file: string; editUrl: string; blobUrl: string };
}

export interface Reading {
  record: string; date: string; resize: string; captures: number; rt: number; pt: number; rtCi: [number, number]; ptCi: [number, number];
  perClass: Record<string, { rt: number | null; pt: number | null }>; dark: Record<string, { rt: number | null; pt: number | null }>;
  models: { name: string; rt: number; pt: number }[];
}
export interface Scores {
  generated: string; release: string; checkpoint: string; classes: string[]; core: string[]; testCore: number;
  testPerClass: Record<string, number | null>; latest: Reading | null; previous: Reading | null; readings: Reading[];
  finetuned?: FineTuned | null;
}
export interface FineTuned {
  model: string; package: string; date: string; source: string; captures: number; unseenCaptures: number | null;
  rt: number; pt: number; eightRt: number | null; eightPt: number | null; unseenRt: number | null; unseenPt: number | null; test: number | null;
  originalRt: number | null; originalPt: number | null; perClass: Record<string, { rt: number | null; pt: number | null }>;
}
export interface Live {
  generated: string | null; note?: string; phase4?: unknown; queue: { id: string; name: string; state: string; time?: string }[];
  verdicts: { head: string; verdict: string; when: string; kind?: string }[]; claims: Record<string, string[]>;
}
