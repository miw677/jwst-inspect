#!/usr/bin/env python3
"""Export the roadmap as JSON for the self-rendering page.

Reads the cards Markdown (the single source of the words) and Group 2's scoring files, writes
  <out>/roadmap.json   the words: header, problem steps, loop, stages, cards, exchange table, board notes
  <out>/scores.json    the numbers: scoreboard, per-class scores, dark-pixel shares, per-model gaps, history
  <out>/live.json      a placeholder the publisher job overwrites (jobs, verdicts, who claimed which issue)
Inline text is exported as tokens (text, strong, em, code, path, issue, card) so the page never renders raw HTML.
Standard library only.  Usage: python3 export_roadmap.py <cards.md> <data dir> <out dir>
"""
import json, re, sys, datetime, subprocess
from pathlib import Path

GWEN = "https://gitlab.com/gwen-sarapata/jwst_inspect-autonomous"
FORK = "https://gitlab.com/nvidia-harvard/jwst_inspect-autonomous"
FORK_PREFIXES = ("ccoffrant/", "apmc5/")
BRANCH_PREFIXES = ("ccoffrant/", "hzhang/", "gwen-sarapata/", "jwei/", "jcirone/", "apmc5/", "integrate/")
PATH_EXT = (".md", ".py", ".sh", ".json", ".html", ".js", ".csv", ".sbatch", ".txt", ".npz", ".png", ".usda")
ROOT_PREFIXES = ("autonomous/", "benchmark/", "digital_twin/", "docs/")
TOP_LEVEL = ("AGENTS.md", "HOW_TO_USE.md", "SEGMENT_NBV.md")
CLASSES = ("mirror", "structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli")
CORE = ("mirror", "sunshield", "bus")
RECOMMENDED = "tier2_seed1"
STAGE_HUES = {0: 205, 1: 170, 2: 82, 3: 45, 4: 300}
STAGE_TIERS = {0: "gray", 1: "white", 2: "green", 3: "blue", 4: "purple"}   # loot tiers; orange is the finished loop

# Paths that exist only on a fork branch (not merged anywhere): key = folder name, value = branch
FORK_BRANCH_DIRS = {"ppo_unet_campaign": "ccoffrant/ppo-unet-source-wrapup-20261018"}
JWST = "autonomous/src/jwst_code/"
MISSING_PATHS = []

# Where a teammate edits the words in the browser: the + on a card opens EDIT_URL#L<line of that card's Who line>; GitLab CI rebuilds the page on commit.
EDIT_URL = "https://gitlab.com/gwen-sarapata/jwst_inspect-autonomous/-/edit/roadmap/autonomous/roadmap/ROADMAP.md"
BLOB_URL = "https://gitlab.com/gwen-sarapata/jwst_inspect-autonomous/-/blob/roadmap/autonomous/roadmap/ROADMAP.md"


def _git_tree():
    """File and folder listing of the repository (origin/main when fetched, else HEAD), or None without git."""
    here = Path(__file__).resolve().parent
    try:
        root = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=here, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None
    for ref in ("origin/main", "HEAD"):
        r = subprocess.run(["git", "ls-tree", "-r", "--name-only", "--full-tree", ref], cwd=root, capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            files = set(r.stdout.split("\n")); files.discard("")
            dirs = set()
            for f in files:
                parts = f.split("/")
                for i in range(1, len(parts)): dirs.add("/".join(parts[:i]))
            return {"ref": ref, "files": files, "dirs": dirs}
    return None

TREE = _git_tree()

def resolve_repo(text):
    """A repository path as written in the words -> (full path, kind, url, branch), checked against the real tree.
    Tries the path as written, then under the jwst_code package (which has its own autonomous/ folder)."""
    isdir = text.endswith("/"); t = text.rstrip("/")
    for key, branch in FORK_BRANCH_DIRS.items():
        if key in t:
            return t + ("/" if isdir else ""), "fork", f"{FORK}/-/{'tree' if isdir else 'blob'}/{branch}/{t}", branch
    cands = [JWST + t, t] if t in TOP_LEVEL else [t, JWST + t]
    if TREE:
        for c in cands:
            if c in TREE["files"] or c in TREE["dirs"]:
                d = c in TREE["dirs"]
                return c + ("/" if d else ""), "repo", f"{GWEN}/-/{'tree' if d else 'blob'}/main/{c}", None
        MISSING_PATHS.append(text)
        return None
    rel = t if t.startswith(ROOT_PREFIXES) else JWST + t
    return rel + ("/" if isdir else ""), "repo", f"{GWEN}/-/{'tree' if isdir else 'blob'}/main/{rel}", None

# ------------------------------------------------------------------ inline tokens

def code_token(text):
    if text.startswith("/data/") or text.startswith("/home/"):
        return {"t": "path", "kind": "box", "full": text, "url": ""}
    if " " in text or text.startswith("--") or "=" in text or "(" in text:
        return {"t": "code", "v": text}
    if text.startswith(BRANCH_PREFIXES) and not text.endswith(PATH_EXT):
        base = FORK if text.startswith(FORK_PREFIXES) else GWEN
        return {"t": "path", "kind": "branch", "full": text, "url": f"{base}/-/tree/{text}"}
    if "/" not in text and text not in TOP_LEVEL:
        return {"t": "code", "v": text}
    if ("/" in text or text.endswith(PATH_EXT)) and not text.startswith("#"):
        r = resolve_repo(text)
        if r is None:
            return {"t": "path", "kind": "repo", "full": text, "url": "", "missing": True}
        full, kind, url, branch = r
        tok = {"t": "path", "kind": kind, "full": full, "url": url}
        if branch: tok["branch"] = branch
        return tok
    return {"t": "code", "v": text}

TEXT_RE = re.compile(r"(\*\*.+?\*\*|(?<![\w*])\*(?!\s)[^*]+?(?<!\s)\*(?!\w)|(?<![\w/])#\d{1,4}\b|\bcard \d\.\d\b)")

def text_tokens(s):
    out = []
    for part in TEXT_RE.split(s):
        if not part: continue
        if part.startswith("**") and part.endswith("**"): out.append({"t": "strong", "v": part[2:-2]})
        elif part.startswith("*") and part.endswith("*") and len(part) > 2: out.append({"t": "em", "v": part[1:-1]})
        elif re.fullmatch(r"#\d{1,4}", part): out.append({"t": "issue", "n": int(part[1:]), "url": f"{GWEN}/-/issues/{part[1:]}"})
        elif re.fullmatch(r"card \d\.\d", part): out.append({"t": "card", "id": part.split()[1]})
        else: out.append({"t": "text", "v": part})
    return out

def tokens(md):
    out = []
    for part in re.split(r"(`[^`]+`)", md):
        if part.startswith("`") and part.endswith("`") and len(part) > 1: out.append(code_token(part[1:-1]))
        elif part: out.extend(text_tokens(part))
    return out

def plain(md):
    s = re.sub(r"`([^`]*)`", r"\1", md); s = re.sub(r"\*", "", s)
    return re.sub(r"\s+", " ", s).strip()

LABEL_RE = re.compile(r"^\*([^*]+?)[.:]\*\s*(.*)$", re.S)

def labelled(text):
    m = LABEL_RE.match(text)
    return ({"label": m.group(1).strip(), "tokens": tokens(m.group(2))} if m else {"label": None, "tokens": tokens(text)})

# ------------------------------------------------------------------ blocks

def list_items(lines, i):
    """Collect a (possibly nested one level) list starting at lines[i]; returns (items, next index)."""
    items = []; j = i
    while j < len(lines):
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", lines[j])
        if not m: break
        items.append((len(m.group(1)), m.group(2), m.group(3))); j += 1
    nested, k = [], 0
    while k < len(items):
        ind, mk, text = items[k]; subs = []; n = k + 1
        while n < len(items) and items[n][0] > ind: subs.append(items[n]); n += 1
        item = labelled(text); item["ordered"] = mk[0].isdigit()
        if subs: item["items"] = [dict(labelled(t), ordered=m2[0].isdigit()) for _, m2, t in subs]
        nested.append(item); k = n
    return nested, j

def blocks(lines):
    """Generic blocks: paragraphs (labelled or not), lists, tables, code."""
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        if not line.strip(): i += 1; continue
        if line.startswith("```"):
            j = i + 1; buf = []
            while j < len(lines) and not lines[j].startswith("```"): buf.append(lines[j]); j += 1
            out.append({"kind": "code", "text": "\n".join(buf)}); i = j + 1; continue
        if re.match(r"^-{3,}\s*$", line): i += 1; continue
        if line.lstrip().startswith("|"):
            j = i; rows = []
            while j < len(lines) and lines[j].lstrip().startswith("|"): rows.append(lines[j]); j += 1
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows if not re.match(r"^\s*\|?\s*-{3,}", r)]
            out.append({"kind": "table", "head": [tokens(c) for c in cells[0]], "rows": [[tokens(c) for c in r] for r in cells[1:]]}); i = j; continue
        if re.match(r"^(\s*)([-*]|\d+\.)\s+", line):
            items, j = list_items(lines, i); out.append({"kind": "list", "items": items}); i = j; continue
        j = i; buf = []
        while j < len(lines) and lines[j].strip() and not re.match(r"^(```|\s*[-*]\s|\s*\d+\.\s|\s*\|)", lines[j]):
            if buf and re.match(r"^\*[^*]+?[.:]\*\s", lines[j]): break
            buf.append(lines[j].strip()); j += 1
        para = labelled(" ".join(buf)); para["kind"] = "para"; out.append(para); i = j
    return out

# ------------------------------------------------------------------ document

def parse(md):
    lines = md.splitlines()
    title = next((l[2:].strip() for l in lines if l.startswith("# ")), "Roadmap")
    sections, cur, intro = [], None, []
    for line in lines:
        if line.startswith("# "): continue
        m = re.match(r"^##\s+(.*)$", line)
        if m: cur = {"title": m.group(1).strip(), "intro": [], "cards": []}; sections.append(cur); continue
        m = re.match(r"^###\s+(.*)$", line)
        if m and cur is not None: cur["cards"].append({"head": m.group(1).strip(), "lines": []}); continue
        if cur is None: intro.append(line)
        elif cur["cards"]: cur["cards"][-1]["lines"].append(line)
        else: cur["intro"].append(line)
    return title, intro, sections

def state_class(states):
    s = " ".join(states).lower()
    if "pickable" in s: return "go"
    if "done" in s or "delivered" in s or "in progress" in s: return "done"
    if "blocked" in s or "needs" in s: return "wait"
    return "note"

def card_model(card, stage_num):
    head, *states = [s.strip() for s in card["head"].split(" · ")]
    cm = re.match(r"^Card\s+(\d\.\d)\s+—\s+(.*)$", head)
    cid, title = (cm.group(1), cm.group(2)) if cm else ("", head)
    raw = "\n".join(card["lines"])
    gm = (re.search(r"^- \*Missing:\*\s*(.*)$", raw, re.M) or re.search(r"^- \*(?:Have|What we have):\*\s*(.*)$", raw, re.M) or re.search(r"^- (.*)$", raw, re.M))
    gist = plain(gm.group(1)) if gm else ""
    if gist:
        sent = re.split(r"(?<=[.;])\s", gist); gist = sent[0]
        if len(gist) < 40 and len(sent) > 1: gist += " " + sent[1]
        if len(gist) > 160: gist = gist[:157].rsplit(" ", 1)[0] + "…"
    blocking_words = " ".join(s for s in states if re.search(r"blocked|after|once", s, re.I))
    deps = sorted(set(re.findall(r"\b(\d\.\d)\b", blocking_words)))
    unblocks = sorted(set(re.findall(r"\b(\d\.\d)\b", " ".join(s for s in states if s.lower().startswith("blocks")))))
    unblocks_stage = [int(n) for n in re.findall(r"blocks every Stage (\d)", " ".join(states))]
    groups = [g for g, pat in (("g1", "Group 1"), ("g2", "Group 2")) if pat in raw or pat in title]
    # "done <date>" at the start of a state clears the card; "next up" is the priority mark; the evidence is the card's first path.
    done = next((m.group(1) for s in states for m in [re.match(r"^done\s+(\d{4}-\d{2}-\d{2})", s, re.I)] if m), None)
    nxt = any(s.strip().lower() == "next up" for s in states)
    # Every card carries "- *Who:*"; names on it (A, B) are who is working on the card, an empty line renders nothing. The page stamps the date the line last changed (git blame).
    wm = re.search(r"^- \*Who:\*[ \t]*(.*)$", raw, re.M)  # not \s*: an empty Who line must not swallow the next line
    who = [w.strip() for w in re.split(r"\s*(?:,|;|\band\b)\s*", plain(wm.group(1))) if w.strip()] if wm else []
    body = blocks(card["lines"])
    return {"id": cid, "title": tokens(title), "titleText": plain(title), "states": [tokens(s) for s in states], "state": state_class(states),
            "gist": gist, "deps": deps, "unblocks": unblocks, "unblocksStage": unblocks_stage, "groups": groups, "stage": stage_num,
            "body": body, "searchText": plain(title + " " + raw).lower(), "done": done, "next": nxt, "evidence": first_path(body),
            "who": who, "whoSince": None, "whoLine": None}

def first_path(node):
    """The first path token inside a block tree, or None."""
    if isinstance(node, dict):
        if node.get("t") == "path": return node
        for v in node.values():
            hit = first_path(v)
            if hit: return hit
    elif isinstance(node, list):
        for v in node:
            hit = first_path(v)
            if hit: return hit
    return None

def blame_dates(md_path):
    """Per line: the author date of the commit that last touched it, from git blame. None when not in a repository."""
    try:
        p = Path(md_path).resolve()
        out = subprocess.run(["git", "blame", "--line-porcelain", "--", p.name], capture_output=True, text=True, check=True, cwd=str(p.parent)).stdout
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None
    dates, cur = [], None
    for line in out.splitlines():
        if line.startswith("author-time "): cur = int(line.split()[1])
        elif line.startswith("\t"): dates.append(cur)
    return dates

def card_spans(md):
    """Line spans (1-based, inclusive) of every card in the Markdown, keyed by card id."""
    lines = md.splitlines(); spans = {}; cur = None; start = 0
    for i, l in enumerate(lines, 1):
        m = re.match(r"^###\s+Card\s+(\d\.\d)\b", l)
        if m or l.startswith("## "):
            if cur: spans[cur] = (start, i - 1)
            cur, start = (m.group(1), i) if m else (None, 0)
    if cur: spans[cur] = (start, len(lines))
    return spans

def export_roadmap(md, md_path=None):
    title, intro, sections = parse(md)
    dates = blame_dates(md_path) if md_path else None
    spans = card_spans(md)
    def changed(cid):
        if not dates or cid not in spans: return None
        a, b = spans[cid]
        # The Who line has its own date (whoSince); it must not make a card look changed when someone claims it.
        ts = [t for i, t in enumerate(dates[a - 1:b], start=a - 1) if t and not re.match(r"^- \*Who:\*", md_lines[i])]
        if not ts: return None
        f = lambda t: datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%d")
        return {"changed": f(max(ts)), "added": f(min(ts))}
    md_lines = md.splitlines()
    def who_line(cid):
        """The card's *Who:* line: its 1-based line number and the date it last changed, for the claim dialog and the chip."""
        if cid not in spans: return {}
        a, b = spans[cid]
        for i in range(a - 1, b):
            if re.match(r"^- \*Who:\*", md_lines[i]):
                since = (datetime.datetime.fromtimestamp(dates[i], datetime.timezone.utc).strftime("%Y-%m-%d")
                         if dates and i < len(dates) and dates[i] else None)
                return {"whoLine": i + 1, "whoSince": since}
        print(f"note: card {cid} has no Who line; the + will open the editor at the card heading", file=sys.stderr)
        return {"whoLine": a, "whoSince": None}
    by = {s["title"]: s for s in sections}
    purpose = next((l for l in intro if l.startswith("**Purpose.**")), "")
    rules = [l for l in intro if l.startswith("- ")]
    loop = by.get("The loop in one paragraph", {"intro": []})
    where = next((l for l in loop["intro"] if l.startswith("**Where we are:**")), "")
    cur_m = re.search(r"Stage (\d)", where); current = int(cur_m.group(1)) if cur_m else 2
    where_note = re.sub(r"^\*\*Where we are:\*\*\s*Stage \d\.\s*", "", where)
    loop_lines = [l for l in loop["intro"] if not l.startswith("**Where we are:**")]
    stages = []
    for s in sections:
        m = re.match(r"^Stage (\d) — (.*)$", s["title"])
        if not m: continue
        num, rest = int(m.group(1)), m.group(2)
        intro_blocks = blocks(s["intro"])
        qas, solid, skip = [], [], set()
        for i, b in enumerate(intro_blocks):
            if i in skip: continue
            if b["kind"] == "para" and b.get("label"):
                qa = {"q": b["label"], "tokens": b["tokens"]}
                nxt = intro_blocks[i + 1] if i + 1 < len(intro_blocks) else None
                if not b["tokens"] and nxt and nxt["kind"] != "para":
                    qa["blocks"] = [nxt]; skip.add(i + 1)
                qas.append(qa)
            else:
                solid.append(b)
        cards = [card_model(c, num) for c in s["cards"]]
        for c in cards:
            c.update(changed(c["id"]) or {"changed": None, "added": None})
            c.update(who_line(c["id"]))
        stages.append({"num": num, "title": tokens(rest), "short": re.split(r"[:(]", rest)[0].strip(), "hue": STAGE_HUES.get(num, 200),
                       "tier": STAGE_TIERS.get(num, "gray"), "qas": qas, "solid": solid, "cards": cards})
    problem = by.get("The problem we need to solve together", {"intro": []})
    steps, rest = [], []
    for l in problem["intro"]:
        if re.match(r"^\d+\.\s", l):
            text = re.sub(r"^\d+\.\s+", "", l)
            rm_ = re.match(r"^\*([^*]+?):\*\s*(.*)$", text); role = rm_.group(1).strip() if rm_ else None
            if rm_: text = rm_.group(2)
            m = re.match(r"^\*\*(.+?)\*\*\s*(.*)$", text)
            head, body = (m.group(1), m.group(2)) if m else (text, "")
            steps.append({"n": len(steps) + 1, "role": role, "head": tokens(head.rstrip(":,")), "headFull": tokens(head), "body": tokens(body)})
        else: rest.append(l)
    draft = re.search(r"\((draft \d+)", title)
    all_dates = [t for t in (dates or []) if t]
    words_changed = datetime.datetime.fromtimestamp(max(all_dates), datetime.timezone.utc).strftime("%Y-%m-%d") if all_dates else None
    return {"wordsChanged": words_changed, "generated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "draft": draft.group(1) if draft else "",
            "title": "Project Roadmap", "eyebrow": "Group 3 · autonomous inspection",
            "tagline": "What we have, what is missing, what we exchange with Groups 1 and 2, and how we get there.",
            "purpose": tokens(re.sub(r"^\*\*Purpose\.\*\*\s*", "", purpose)), "rules": blocks(rules),
            "where": {"current": current, "note": tokens(where_note)},
            "problem": {"steps": steps, "rest": blocks(rest)},
            "loop": [b for b in blocks(loop_lines) if b["kind"] != "code"],
            "brains": blocks(by.get("Which brain flies the missions", {"intro": []})["intro"]),
            "gap": blocks(by.get("Seeing the gap", {"intro": []})["intro"]),
            "notes": blocks(by.get("Notes behind the numbers", {"intro": []})["intro"]),
            "exchange": blocks(by.get("Give and receive, on one table", {"intro": []})["intro"]),
            "questions": blocks(by.get("Questions to ask, word for word", {"intro": []})["intro"]),
            "board": blocks(by.get("Board hygiene", {"intro": []})["intro"]),
            "edit": {"file": "autonomous/roadmap/ROADMAP.md", "editUrl": EDIT_URL, "blobUrl": BLOB_URL},
            "stages": stages}

# ------------------------------------------------------------------ scores

def export_scores(data_dir):
    data_dir = Path(data_dir)
    release = json.loads((data_dir / "g2_v2_deeplab_release_excerpt.json").read_text())
    seed = str(release["recommended_model_seed"]); test = release["seed_summary"][seed]
    readings = []
    for f in sorted(data_dir.glob("g2_flight_captures_*_summary.json")):
        s = json.loads(f.read_text())
        rt, pt = s["results"][RECOMMENDED + "_rt"], s["results"][RECOMMENDED + "_pt"]
        readings.append({"record": f.name.replace("_summary.json", ""), "date": s["created_utc"][:10], "resize": s["img"], "captures": s["n_captures"],
                         "rt": round(rt["mIoU_core"], 4), "pt": round(pt["mIoU_core"], 4),
                         "rtCi": [round(rt["ci_core"]["lo"], 4), round(rt["ci_core"]["hi"], 4)], "ptCi": [round(pt["ci_core"]["lo"], 4), round(pt["ci_core"]["hi"], 4)],
                         "perClass": {c: {"rt": rt["per_class_IoU"].get(c), "pt": pt["per_class_IoU"].get(c)} for c in CLASSES},
                         "dark": {c: {"rt": (s.get("dark_pixel_share", {}).get("rt", {}) or {}).get(c), "pt": (s.get("dark_pixel_share", {}).get("pt", {}) or {}).get(c)} for c in CLASSES},
                         "models": [{"name": m, "rt": round(s["results"][m + "_rt"]["mIoU_core"], 4), "pt": round(s["results"][m + "_pt"]["mIoU_core"], 4)} for m in s["models"]]})
    readings.sort(key=lambda r: (r["date"], r["record"]))
    return {"generated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "release": release["release_id"], "checkpoint": RECOMMENDED,
            "classes": list(CLASSES), "core": list(CORE), "testCore": round(test["mIoU_core"], 4), "testPerClass": {c: test["per_class_IoU"].get(c) for c in CLASSES},
            "latest": readings[-1] if readings else None, "previous": readings[-2] if len(readings) > 1 else None, "readings": readings,
            "finetuned": export_finetuned(data_dir)}

FINETUNE_CSV = "g3_finetune_comparison_20261024.csv"   # copy of /data/scratch/hzhang/jwst_output/G2_model_output/eval/comparison.csv (G2_benchmark, 2026-10-24)
FINETUNE_MODEL = "deeplabv3plus"

def export_finetuned(data_dir):
    """The team's fine-tuned model scored on Group 2's 1,100 Option B pairs: core and 8-class mIoU per renderer, the unseen-view subset, and per-class IoU."""
    import csv
    path = Path(data_dir) / FINETUNE_CSV
    if not path.exists(): return None
    rows = list(csv.DictReader(path.open()))
    def pick(model, variant, mode, eval_set, renderer, subset):
        for r in rows:
            if (r["model"], r["variant"], r["input_mode"], r["eval_set"], r["renderer"], r["subset"], r["mask_scope"]) == (model, variant, mode, eval_set, renderer, subset, "own"):
                return r
        return None
    ft = {k: pick(FINETUNE_MODEL, "best", "native", "optionb", k, "all") for k in ("rt", "pt")}
    un = {k: pick(FINETUNE_MODEL, "best", "native", "optionb", k, "unseen") for k in ("rt", "pt")}
    orig = {k: pick("a0_original", "deeplabv3_r50_s1", "g2_squash", "optionb", k, "all") for k in ("rt", "pt")}
    test = pick(FINETUNE_MODEL, "best", "native", "test", "all", "all")
    if not all(ft.values()): return None
    f = lambda r, k: round(float(r[k]), 4) if r and r.get(k) else None
    return {"model": "DeepLabV3+", "package": "G2_benchmark", "date": "2026-10-24",
            "source": "/data/scratch/hzhang/jwst_output/G2_model_output/eval/comparison.csv",
            "captures": int(ft["rt"]["n_frames"]), "unseenCaptures": int(un["rt"]["n_frames"]) if un["rt"] else None,
            "rt": f(ft["rt"], "mIoU_core"), "pt": f(ft["pt"], "mIoU_core"), "eightRt": f(ft["rt"], "mIoU_8class"), "eightPt": f(ft["pt"], "mIoU_8class"),
            "unseenRt": f(un["rt"], "mIoU_core"), "unseenPt": f(un["pt"], "mIoU_core"), "test": f(test, "mIoU_core"),
            "originalRt": f(orig["rt"], "mIoU_core"), "originalPt": f(orig["pt"], "mIoU_core"),
            "perClass": {c: {"rt": f(ft["rt"], f"IoU_{c}"), "pt": f(ft["pt"], f"IoU_{c}")} for c in CLASSES}}

def export_live():
    return {"generated": None, "note": "Written by the publisher job on the workstation; until then the page shows nothing live.",
            "phase4": None, "queue": [], "verdicts": [], "claims": {}}

if __name__ == "__main__":
    md, data, out = sys.argv[1:4]
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    roadmap = export_roadmap(Path(md).read_text(), md_path=Path(md)); scores = export_scores(data)
    (out / "roadmap.json").write_text(json.dumps(roadmap, indent=1)); (out / "scores.json").write_text(json.dumps(scores, indent=1))
    live = out / "live.json"
    if not live.exists(): live.write_text(json.dumps(export_live(), indent=1))
    ncards = sum(len(s["cards"]) for s in roadmap["stages"])
    if MISSING_PATHS:
        print("WARNING: %d path(s) not found in the repository tree (%s): %s" % (len(set(MISSING_PATHS)), TREE["ref"] if TREE else "no git", ", ".join(sorted(set(MISSING_PATHS)))), file=sys.stderr)
    print(f"wrote {out}/roadmap.json ({len(roadmap['stages'])} stages, {ncards} cards), scores.json ({len(scores['readings'])} readings), live.json")
