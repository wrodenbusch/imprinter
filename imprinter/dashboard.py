"""One HTML page showing what every campaign has found and what is running now.

**It never scores anything.** Scoring a family reads every run's log and takes minutes; a page
that re-scored on each view would be unusable and would hammer the disk the training jobs are
writing to. Everything here comes from what the harness already wrote down:

    families/<fid>.json   the family as proposed: hypothesis, predicate, arms, contrasts, seeds
    scored/<fid>.json     the verdict and the headline contrast, cached at first scoring
    ledger.jsonl          every status change, with the agent that caused it and its refusals
    runs/<arm>/s<seed>/train.jsonl    the live step count, for progress only

**Test-blindness.** A search campaign never evaluates the test split, and this page must not
become the hole in that: it refuses to run at all when ``IMPRINTER_AGENT`` is set, exactly as
``imprint lookup --test`` does. A page that aggregates every campaign is also the one thing that
would let a running agent read its sibling's results, and two agents converging because they
could see each other is a confound this project has already paid for once. This is a view for
the human who owns the machine.

Standard library only, by choice: imprinter's dependency set is pinned and an export's code pin
is checked against it, so a dashboard is not worth a new dependency. No templating, no
JavaScript framework; the only script on the page is a meta refresh.
"""
from __future__ import annotations

import glob
import html
import re
import json
import os
import time
from typing import Any

#: Heuristic used only for colouring, and stated on the page so nobody mistakes it for the
#: harness's own judgement. The real test of "too small to see" is the family's resolution
#: floor and MDE, which live in the scored report rather than the cached summary.
UNCLEAR_Q = 0.05


def _read_json(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _tail_step(run_dir: str) -> tuple[int, float | None]:
    """(last step, last validation loss) from a run's log, reading only its end."""
    p = os.path.join(run_dir, "train.jsonl")
    try:
        size = os.path.getsize(p)
        with open(p, "rb") as f:
            f.seek(max(0, size - 4096))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return 0, None
    step, val = 0, None
    for line in lines:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        step = max(step, int(d.get("step", 0)))
        if "val_nats_tok" in d:
            val = d["val_nats_tok"]
    return step, val


#: Where campaigns put their results. Discovery starts here and not from a repository checkout,
#: because a campaign is launched from whichever worktree its agent lives in -- globbing one
#: checkout's `campaigns/` silently misses every campaign running in another, which is exactly
#: the kind of quiet incompleteness a dashboard must not have.
RUN_ROOTS = os.environ.get("IMPRINTER_RUN_ROOTS", "/mnt/ai/imprinter/runs")
#: Where to look for the campaign FILE, to enrich a run root with its budget and schedule. A
#: run root identifies itself (every ledger line carries its campaign name), so this is
#: enrichment: when no file is found the campaign still appears, with its metadata marked
#: unknown rather than being dropped.
SEARCH_DIRS = os.environ.get(
    "IMPRINTER_CAMPAIGN_DIRS",
    "/home/will/imprinter-m1:/home/will/wt-*:/home/will/imprinter-m1-*")


def discover() -> list[str]:
    """Every run root that has a ledger, newest first. No arguments, no configuration."""
    out = []
    for base in RUN_ROOTS.split(":"):
        for led in glob.glob(os.path.join(base, "*", "ledger.jsonl")):
            out.append(os.path.dirname(led))
    return sorted(set(out), key=lambda d: -os.path.getmtime(os.path.join(d, "ledger.jsonl")))


def _campaign_file(name: str) -> str:
    for pat in SEARCH_DIRS.split(":"):
        for d in glob.glob(pat):
            p = os.path.join(d, "campaigns", name, "campaign.json")
            if os.path.exists(p):
                return p
    return ""


def collect(roots: list[str] | None = None, want_design: bool = False) -> list[dict]:
    """One record per campaign, from files only. Never calls the scorer.

    ``want_design`` renders each family's arm-by-arm design, which is large: ninety-five
    families produced half a megabyte of markup for the four tables anyone was looking at. The
    main page asks for it only where something is training; the rest is a link."""
    from imprinter.campaign import Campaign
    out = []
    for root in (roots if roots is not None else discover()):
        name = os.path.basename(root)
        # The ledger is authoritative for the name; the directory is only a hint.
        for first in _iter_lines(os.path.join(root, "ledger.jsonl")):
            if first.get("campaign"):
                name = first["campaign"]
            break
        path, c = _campaign_file(name), None
        if path:
            try:
                c = Campaign.load(path)
            except Exception:                       # a half-written campaign file
                c = None
        budget = c.budget_gpu_hours if c else 0.0
        evaluates_test = bool(c.schedule.eval_test_records) if c else False
        max_iters = c.schedule.max_iters if c else 0
        entries: dict[str, dict] = {}
        agents: set[str] = set()
        for line in _iter_lines(os.path.join(root, "ledger.jsonl")):
            fid = line.get("family_id")
            if not fid:
                continue
            e = entries.setdefault(fid, {"family_id": fid, "runs": 0})
            st = line.get("status")
            if st == "run_finished":
                e["runs"] += 1
            elif st:
                e["status"] = st
                e["at"] = line.get("at") or line.get("t") or e.get("at")
            if line.get("refusals"):
                e["refusals"] = line["refusals"]
            if line.get("agent"):
                agents.add(json.dumps(line["agent"], sort_keys=True))
            if line.get("hypothesis"):
                e["hypothesis"] = line["hypothesis"]
        fams = []
        for fid, e in entries.items():
            fam = _read_json(os.path.join(root, "families", f"{fid}.json")).get("family", {})
            scored = _read_json(os.path.join(root, "scored", f"{fid}.json"))
            hyp = (fam.get("hypothesis") or {})
            rec = {**e,
                   "text": hyp.get("text") or e.get("hypothesis") or "",
                   "predicate": hyp.get("predicate", ""),
                   "seeds": fam.get("seeds") or [],
                   "arms": list((fam.get("arms") or {}).keys()),
                   "verdict": scored.get("verdict"),
                   "mean": scored.get("mean"), "q": scored.get("q"),
                   "design": _design(fam) if want_design else ""}
            if rec.get("status") in ("accepted", "running"):
                rec["live"] = _live(root, fam, max_iters)
                rec["design"] = _design(fam)                  # always, for what is training
            fams.append(rec)
        fams.sort(key=lambda r: (r.get("at") or 0))
        cdir = os.path.dirname(path) if path else ""
        out.append({"name": name, "root": root, "dir": cdir, "docs": _docs(cdir),
                    "conclusion": _conclusion(cdir), "ideas": _ideas_summary(cdir),
                    "changed_terms": _changed_terms(root, path),
                    "budget": budget, "evaluates_test": evaluates_test,
                    "known": bool(c), "single_family": bool(c and c.single_family),
                    "agents": [json.loads(a) for a in sorted(agents)], "families": fams})
    return out


def _iter_lines(path: str):
    try:
        with open(path) as f:
            for line in f:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue
    except OSError:
        return


def _live(root: str, fam: dict, max_iters: int) -> list[dict]:
    """Per-run progress for a family still going. Reads the tail of each log, nothing else."""
    out = []
    arms = fam.get("arms") or {}
    total = max_iters
    for name, spec in arms.items():
        for s in fam.get("seeds") or []:
            d = os.path.join(root, "runs", str(spec.get("arm_id") or ""), f"s{s}")
            if not os.path.isdir(d):
                # arm_id is not stored in the family file for every version; fall back to a scan
                cand = glob.glob(os.path.join(root, "runs", "*", f"s{s}"))
                d = next((x for x in cand if os.path.exists(os.path.join(x, "train.jsonl"))), "")
            if not d:
                continue
            step, val = _tail_step(d)
            out.append({"arm": name, "seed": s, "step": step, "of": total, "val": val})
    return out


#: The documents a campaign produces, in the order a reader wants them. Only these names are
#: served: the page takes a campaign name and a filename from a URL, so an open-ended path
#: would be a traversal waiting to happen.
DOCS = ("notes.md", "IDEAS.md", "REPORT.md", "CALIBRATION.md", "CALIBRATION-VAL.md",
        "RESULT.md", "program.md", "results.tsv")


def _ideas_summary(campaign_dir: str) -> dict:
    """The operator's idea inbox and how much of it the agent has answered. Files only."""
    if not campaign_dir:
        return {}
    try:
        from imprinter import ideas
        return ideas.summary(campaign_dir)
    except Exception:
        return {}


def _changed_terms(root: str, campaign_path: str) -> list[str]:
    """Whether the campaign file still matches the terms pinned in its run root.

    Worth a place on the page because it has already happened twice unnoticed: two round-3
    agents edited their own campaign.json mid-campaign, one cutting its GPU-hour budget by
    three quarters. The harness refuses new work on a changed campaign; this is how a reader
    learns that a campaign they are looking at was altered."""
    if not campaign_path:
        return []
    try:
        from imprinter import campaign as cm
        return cm.changed_terms(cm.Campaign.load(campaign_path))
    except Exception:
        return []


def _conclusion(campaign_dir: str) -> str:
    """The agent's own closing section, if it has written one. This is the thing a reader
    actually wants: the numbers are on the page already, the reasoning is only here."""
    p = os.path.join(campaign_dir, "notes.md") if campaign_dir else ""
    if not p or not os.path.exists(p):
        return ""
    try:
        text = open(p, encoding="utf-8", errors="replace").read()
    except OSError:
        return ""
    for h in ("## Conclusion", "## Conclusions", "# Conclusion"):
        got = _section(text, h)
        if got:
            return got
    return ""


def _docs(campaign_dir: str) -> list[str]:
    if not campaign_dir:
        return []
    return [d for d in DOCS if os.path.exists(os.path.join(campaign_dir, d))]


def _section(text: str, heading: str) -> str:
    """One markdown section by heading, up to the next heading of the same level."""
    lines, out, level = text.splitlines(), [], 0
    for i, l in enumerate(lines):
        if l.lower().startswith(heading.lower()):
            level = len(l) - len(l.lstrip("#"))
            for j in range(i + 1, len(lines)):
                if lines[j].startswith("#" * level + " "):
                    return "\n".join(out).strip()
                out.append(lines[j])
            return "\n".join(out).strip()
    return ""


def md(text: str) -> str:
    """Just enough markdown for the documents this project writes: headings, tables, fenced
    code, lists, bold, inline code, and links. Not a markdown implementation -- a renderer for
    our own files, which is why it is thirty lines and has no dependency."""
    e = html.escape
    out, in_code, in_table, in_list = [], False, False, False

    def inline(t: str) -> str:
        t = e(t)
        for pat, tag in ((r"\*\*(.+?)\*\*", "strong"), (r"`(.+?)`", "code"),
                         (r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", "em")):
            t = re.sub(pat, lambda m: f"<{tag}>{m.group(1)}</{tag}>", t)
        return re.sub(r"\[(.+?)\]\((https?://[^)\s]+)\)",
                      lambda m: f'<a href="{m.group(2)}">{m.group(1)}</a>', t)

    def close():
        nonlocal in_table, in_list
        if in_table:
            out.append("</table>")
            in_table = False
        if in_list:
            out.append("</ul>")
            in_list = False

    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("```") or line.startswith("~~~"):
            close()
            out.append("</pre>" if in_code else "<pre class=doc>")
            in_code = not in_code
            continue
        if in_code:
            out.append(e(raw))
            continue
        if line.startswith("#"):
            close()
            n = min(6, len(line) - len(line.lstrip("#")))
            out.append(f"<h{min(n + 1, 6)}>{inline(line.lstrip('# '))}</h{min(n + 1, 6)}>")
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):      # the separator row
                continue
            if not in_table:
                out.append("<table>")
                in_table = True
            tag = "th" if len(out) and out[-1] == "<table>" else "td"
            out.append("<tr>" + "".join(f"<{tag}>{inline(c)}</{tag}>" for c in cells) + "</tr>")
        elif line.lstrip().startswith(("- ", "* ")):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(line.lstrip()[2:])}</li>")
        elif not line:
            close()
            out.append("")
        else:
            if in_table or in_list:
                close()
            out.append(f"<p>{inline(line)}</p>")
    close()
    if in_code:
        out.append("</pre>")
    return "\n".join(out)


CSS = """
:root{--ink:#1a1a1a;--dim:#6b6b6b;--line:#e3e3e3;--ok:#1d7a3d;--no:#8a8a8a;--maybe:#9a6a00;
--bg:#fcfcfa}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:28px 22px 80px}
h1{font-size:23px;margin:0 0 4px;font-weight:650;letter-spacing:-.01em}
h2{font-size:17px;margin:34px 0 10px;font-weight:620;letter-spacing:-.01em}
.sub{color:var(--dim);font-size:13px;margin:0 0 22px}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th{text-align:left;font-weight:600;color:var(--dim);border-bottom:1px solid var(--line);
padding:6px 9px 6px 0;font-size:12px;text-transform:uppercase;letter-spacing:.04em}
td{padding:8px 9px 8px 0;border-bottom:1px solid var(--line);vertical-align:top}
td.n{font-variant-numeric:tabular-nums;white-space:nowrap}
.card{background:#fff;border:1px solid var(--line);border-radius:7px;padding:15px 17px;
margin:0 0 15px}
.pill{display:inline-block;font-size:11px;padding:1px 7px;border-radius:9px;
border:1px solid var(--line);color:var(--dim);white-space:nowrap}
.true{color:var(--ok);font-weight:650}.false{color:var(--no)}.un{color:var(--maybe);font-weight:600}
.hyp{color:var(--ink);max-width:620px}
.pred{color:var(--dim);font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11.5px;
max-width:620px;word-break:break-word}
.bar{display:inline-block;width:90px;height:7px;background:var(--line);border-radius:4px;
overflow:hidden;vertical-align:middle}
.bar i{display:block;height:100%;background:#6b8cc4}
.note{color:var(--dim);font-size:12.5px;margin:6px 0 0}
table.design{margin:6px 0 2px;font-size:12.5px}
table.design th{font-size:11px}
table.design td{padding:5px 10px 5px 0;vertical-align:top}
.coord{display:inline-block;margin:0 10px 3px 0;white-space:nowrap}
.dimtext{color:var(--dim);font-size:11.5px}
.chip{display:inline-block;font-size:11px;padding:0 6px;border-radius:4px;background:#eef0ee;
color:#555;margin-right:4px;white-space:nowrap}
.chip.add{background:#e4f0e6;color:#1d6b35}.chip.gone{background:#f3e6e6;color:#8a3d3d}
.concl{border-left:3px solid #cfd8e8;padding:2px 0 2px 14px;margin:8px 0 2px;font-size:13.5px}
.concl p{margin:7px 0}.concl h3,.concl h4{font-size:14px;margin:12px 0 4px}
pre.doc{background:#f6f6f3;border:1px solid var(--line);border-radius:6px;padding:11px 13px;
overflow-x:auto;font-size:12px;line-height:1.45}
a{color:#2b5aa8}a.pill{text-decoration:none}
.round{background:#fff;border:1px solid var(--line);border-left:4px solid var(--line);
border-radius:7px;padding:14px 17px;margin:0 0 13px}
.round.yes{border-left-color:var(--ok)}.round.no{border-left-color:#b9b9b9}
.round.open{border-left-color:#6b8cc4}
.round h3{font-size:16px;margin:0 0 3px;font-weight:620;letter-spacing:-.01em}
.round h3 a{text-decoration:none}
.verd{font-size:12px;font-weight:650;text-transform:uppercase;letter-spacing:.05em}
.verd.yes{color:var(--ok)}.verd.no{color:#7a7a7a}.verd.open{color:#2b5aa8}
.qn{color:var(--ink);font-size:13.5px;margin:6px 0 0;max-width:780px}
.meta{color:var(--dim);font-size:12px;margin:8px 0 0}
.meta b{color:var(--ink);font-weight:600}
.kv{display:grid;grid-template-columns:168px 1fr;gap:3px 14px;font-size:13px;margin:8px 0 0}
.kv dt{color:var(--dim)}.kv dd{margin:0}
.bad{color:#9a2b2b;font-weight:600}
.nov{border-left:3px solid #d8cfa8;background:#fdfcf6;padding:7px 11px;margin:9px 0 0;
font-size:12.5px;color:#4a4436;border-radius:0 4px 4px 0}
.nov b{color:#6b5d2e;font-weight:650;text-transform:uppercase;letter-spacing:.05em;font-size:11px}
.nov.none{border-left-color:#dcdcdc;background:#fafafa;color:#777}
summary{cursor:pointer;list-style:none}summary::-webkit-details-marker{display:none}
summary::before{content:"\25B8  ";color:var(--dim)}
details[open]>summary::before{content:"\25BE  "}
details.card>summary{margin:-2px 0 0}
details.card[open]>summary{border-bottom:1px solid var(--line);padding-bottom:9px;
margin-bottom:9px}
.warn{background:#fff8e6;border:1px solid #f0dca8;border-radius:7px;padding:11px 14px;
font-size:13px;margin:0 0 20px}
footer{color:var(--dim);font-size:12px;margin-top:40px;border-top:1px solid var(--line);
padding-top:14px}
"""


def _alloc(a: dict) -> str:
    """An allocation in a few characters: the route and the shape it was given."""
    t = (a or {}).get("_type", "")
    if t == "EmbedAllocation":
        if a.get("bins") and a.get("lo") is not None and a.get("factored"):
            return f"embed {a['bins']} bins x{a.get('width', '')} factored".strip()
        if a.get("bins") and a.get("lo") is not None and a.get("hi") is not None:
            return f"embed {a['bins']} bins [{a['lo']:g},{a['hi']:g}]"
        return f"embed {a.get('rows', '?')} rows"
    if t == "RotaryAllocation":
        bits = [f"{a.get('planes', '?')} planes"]
        if a.get("spectrum"):
            bits.append(str(a["spectrum"]))
        if a.get("learned"):
            bits.append("learned")
        return "rotary " + ", ".join(bits)
    if t == "LogitBiasAllocation":
        bits = [str(a.get("form", "?")), f"{a.get('buckets', '?')} buckets"]
        if a.get("bucket_width") not in (None, 1.0):
            bits.append(f"width {a['bucket_width']:g}")
        if a.get("key_offset"):
            bits.append(f"key-{a['key_offset']}")
        if not a.get("shared_across_layers", True):
            bits.append("per-layer")
        return "bias " + ", ".join(bits)
    if t == "ComponentAllocation":
        args = ", ".join(f"{k}={v}" for k, v in sorted((a.get("args") or {}).items()))
        return f"component {args}"[:70]
    return t.replace("Allocation", "").lower() or "-"


def _extract(c: dict) -> str:
    x = c.get("extract") or {}
    if x.get("fn"):
        return str(x["fn"]).split("#")[0]
    ps = x.get("params") or {}
    inner = ps.get("name")
    base = x.get("name", "?")
    out = f"{base}:{inner}" if inner and inner != base else str(base)
    if ps.get("shift"):
        out += f" shift={ps['shift']}"
    if ps.get("of"):
        out += f" of={ps['of']}"
    return out


def _coord_line(c: dict) -> str:
    e = html.escape
    why = (c.get("why") or "").strip()
    return (f'<span class=coord title="{e(why[:300])}"><b>{e(c.get("name", "?"))}</b> '
            f'<span class=dimtext>{e(_alloc(c.get("allocation") or {}))} '
            f'&middot; {e(_extract(c))}</span></span>')


def _design(fam: dict) -> str:
    """What the family actually is: each arm's coordinates, and what each arm changes relative
    to the one the contrasts compare against. An arm called `vb_step64` says nothing; "the
    baseline plus a relative step-distance bias over 64 buckets" says the whole experiment."""
    e = html.escape
    arms = fam.get("arms") or {}
    if not arms:
        return ""
    cons = fam.get("contrasts") or []
    # the baseline is whatever the contrasts measure against most often
    counts: dict[str, int] = {}
    for c in cons:
        if c.get("b"):
            counts[c["b"]] = counts.get(c["b"], 0) + 1
    base = max(counts, key=lambda k: counts[k]) if counts else None
    names = {a: [c.get("name") for c in (sp.get("coordinates") or [])]
             for a, sp in arms.items()}
    out = ["<table class=design><tr><th>arm</th><th>vs baseline</th>"
           "<th>coordinates (allocation &middot; extractor)</th></tr>"]
    for a, sp in arms.items():
        coords = sp.get("coordinates") or []
        if base and a != base:
            added = [n for n in names[a] if n not in names.get(base, [])]
            gone = [n for n in names.get(base, []) if n not in names[a]]
            diff = " ".join([f'<span class="chip add">+{e(str(n))}</span>' for n in added]
                            + [f'<span class="chip gone">&minus;{e(str(n))}</span>' for n in gone])
            diff = diff or "<span class=dimtext>same coordinates</span>"
        else:
            diff = "<span class=chip>baseline</span>" if base == a else \
                   "<span class=dimtext>&mdash;</span>"
        out.append(f"<tr><td><b>{e(a)}</b></td><td>{diff}</td><td>"
                   + (" ".join(_coord_line(c) for c in coords)
                      or "<span class=dimtext>nothing injected</span>") + "</td></tr>")
    out.append("</table>")
    if cons:
        out.append("<p class=note>contrasts: " + "; ".join(
            f"<b>{e(c.get('label') or (str(c.get('a')) + ' vs ' + str(c.get('b'))))}</b> "
            f"<span class=dimtext>{e(str(c.get('a')))} vs {e(str(c.get('b')))}, "
            f"{e(str(c.get('metric')))}/{e(str(c.get('split')))}/{e(str(c.get('at')))}"
            f"</span>" for c in cons[:8]) + "</p>")
    return "".join(out)


def _last_at(c: dict) -> float:
    """When this campaign last changed, for ordering. Dormant campaigns sink."""
    out = 0.0
    for f in c.get("families", []):
        try:
            out = max(out, float(f.get("at") or 0))
        except (TypeError, ValueError):
            pass
    return out


def _tally(c: dict) -> str:
    """held / unclear / no, so a collapsed campaign can still be judged."""
    held = unclear = no = 0
    for f in c.get("families", []):
        if f.get("verdict") is True:
            held += 1
        elif f.get("verdict") is False:
            try:
                unclear += float(f.get("q")) >= UNCLEAR_Q
                no += float(f.get("q")) < UNCLEAR_Q
            except (TypeError, ValueError):
                no += 1
    bits = []
    if held:
        bits.append(f'<span class="pill true">{held} held</span>')
    if unclear:
        bits.append(f'<span class="pill un">{unclear} unclear</span>')
    if no:
        bits.append(f'<span class="pill false">{no} no</span>')
    return " ".join(bits)


def _verdict_cell(f: dict) -> str:
    v, q = f.get("verdict"), f.get("q")
    if f.get("status") == "refused":
        return '<span class="pill">refused</span>'
    if v is True:
        return '<span class="true">held</span>'
    if v is False:
        try:
            if float(q) >= UNCLEAR_Q:
                return '<span class="un">unclear</span>'
        except (TypeError, ValueError):
            pass
        return '<span class="false">no</span>'
    return '<span class="pill">%s</span>' % html.escape(str(f.get("status") or "?"))


def render(data: list[dict], root_note: str = "") -> str:
    e = html.escape
    now = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    live_rows, confirmed, searches = [], [], []
    for c in data:
        for f in c["families"]:
            if f.get("live"):
                live_rows.append((c, f))
            if c["evaluates_test"] and f.get("verdict") is True:
                confirmed.append((c, f))
        searches.append(c)

    p = [f"<!doctype html><meta charset=utf-8><title>imprinter</title>"
         f"<meta http-equiv=refresh content=60><style>{CSS}</style>",
         "<div class=wrap><h1>imprinter</h1>",
         f"<p class=sub>Every number below was read from what the harness wrote down; this page "
         f"never scores a family. Generated {e(now)}, refreshing every 60s. {e(root_note)}</p>"]

    p.append(rounds_section())

    # --- what is running
    # A family whose runs have all finished but whose ledger still says accepted is NOT
    # training: it is waiting for its agent to score it, which is a failure mode worth seeing
    # on its own rather than buried among the live ones.
    def finished(f):
        # Needs at least one run whose target is known. Without a campaign file max_iters is 0,
        # and "all of no comparisons" is vacuously true -- which would file every campaign
        # lacking a campaign file under "finished and never scored".
        known = [r for r in f["live"] if r["of"]]
        return bool(known) and all(r["step"] >= r["of"] for r in known)
    training = [(c, f) for c, f in live_rows if not finished(f)]
    stalled = [(c, f) for c, f in live_rows if finished(f)]
    p.append("<h2>Running now</h2>")
    if not training:
        p.append("<p class=note>Nothing training.</p>")
    if stalled:
        p.append(f"<div class=warn><b>{len(stalled)} famil"
                 f"{'y' if len(stalled) == 1 else 'ies'} finished every run and "
                 f"{'has' if len(stalled) == 1 else 'have'} not been scored.</b> Either an agent "
                 "proposed and never came back for the result, or it is between its wait and its "
                 "read. If this persists, the result is sitting on disk unclaimed: "
                 + ", ".join(f"{e(c['name'])}/{e(f['family_id'][:12])}" for c, f in stalled[:8])
                 + "</div>")
    for c, f in training:
        done = sum(1 for r in f["live"] if r["step"] >= r["of"])
        steps = sum(r["step"] for r in f["live"])
        of = sum(r["of"] for r in f["live"]) or 1
        pct = min(100, int(100 * steps / of))
        p.append(f"<div class=card><b>{e(c['name'])}</b> &middot; "
                 f"<span class=pill>{e(f['family_id'][:12])}</span> "
                 f"<span class=pill>{done}/{len(f['live'])} runs complete</span> "
                 f"<span class=bar><i style='width:{pct}%'></i></span> "
                 f"<span class=pill>{pct}% of all steps</span>"
                 f"<div class=hyp style='margin:7px 0'>{e(f['text'][:300])}</div>"
                 + (f["design"] or "")
                 + f"<details><summary class=note>{len(f['live'])} runs, step by step</summary>"
                 "<table><tr><th>arm</th><th>seed</th><th>step</th><th>progress</th>"
                 "<th>val nats/token</th></tr>")
        for r in sorted(f["live"], key=lambda r: (r["arm"], r["seed"])):
            pct = min(100, int(100 * r["step"] / max(1, r["of"])))
            val = "" if r["val"] is None else f"{r['val']:.4f}"
            p.append(f"<tr><td>{e(r['arm'])}</td><td class=n>{r['seed']}</td>"
                     f"<td class=n>{r['step']:,} / {r['of']:,}</td>"
                     f"<td><span class=bar><i style='width:{pct}%'></i></span></td>"
                     f"<td class=n>{val}</td></tr>")
        p.append("</table></details></div>")

    # --- the claims
    p.append("<h2>Confirmed findings</h2><p class=note>Families from campaigns that evaluate the "
             "held-out test split, on seeds the search never used, against a predicate fixed "
             "before the runs. These are the only rows here that carry a claim.</p>")
    if not confirmed:
        p.append("<p class=note>None yet.</p>")
    else:
        p.append("<table><tr><th>campaign</th><th>family</th><th>headline contrast</th>"
                 "<th>q</th><th>hypothesis</th></tr>")
        for c, f in confirmed:
            p.append(f"<tr><td>{e(c['name'])}</td><td class=n>{e(f['family_id'][:12])}</td>"
                     f"<td class='n true'>{e(str(f['mean']))}</td><td class=n>{e(str(f['q']))}</td>"
                     f"<td class=hyp>{e(f['text'][:260])}</td></tr>")
        p.append("</table>")

    # --- everything, by campaign
    p.append("<h2>Every family, by campaign</h2>"
             f"<p class=note>A search campaign never evaluates the test split, so its verdicts "
             f"carry no claim &mdash; they decide what to test next. <b>unclear</b> means the "
             f"predicate failed with q &ge; {UNCLEAR_Q}: an effect the seeds could not resolve "
             f"rather than an absent one. That colouring is this page's heuristic, not the "
             f"harness's judgement; the family's resolution floor and minimum detectable effect "
             f"are in its scored report.</p>")
    # Nineteen campaigns of full family tables is a page nobody reads. Each one collapses, with
    # a tally in the summary so it can be judged shut; the ones with something training are
    # open, because those are why you looked.
    live_names = {c["name"] for c, _ in live_rows}
    searches = sorted(searches, key=lambda c: (c["name"] not in live_names,
                                               -_last_at(c), c["name"]))
    for c in searches:
        if c.get("error"):
            p.append(f"<div class=card><b>{e(c['name'])}</b><p class=note>could not read: "
                     f"{e(c['error'])}</p></div>")
            continue
        split = ("evaluates TEST" if c["evaluates_test"]
                 else "validation only" if c.get("known") else "split unknown")
        who = ", ".join(f"{a.get('name','?')} {a.get('model','')}".strip() for a in c["agents"])
        n_done = sum(1 for f in c["families"] if f.get("verdict") is not None)
        tally = _tally(c)
        openit = " open" if c["name"] in live_names else ""
        p.append(f"<details class=card{openit}><summary><b>{e(c['name'])}</b> "
                 f"<span class=pill>{e(split)}</span> "
                 f"<span class=pill>{len(c['families'])} families, {n_done} scored</span> "
                 + tally
                 + f" <span class=pill>budget {c['budget']:.0f} h</span>"
                 + (f" <span class=pill>{e(who)}</span>" if who else "")
                 + ("<span class=pill>one family only</span>" if c["single_family"] else "")
                 + "</summary>")
        p.append("<p class=note>"
                 + " ".join(f'<a class=pill href="/doc?c={e(c["name"])}&f={e(d)}">{e(d)}</a>'
                            for d in c.get("docs", [])) + "</p>")
        if c.get("changed_terms"):
            p.append("<p class=warn><b>campaign.json has been edited since its run root was "
                     "pinned</b>, so the terms below are not the ones these results were "
                     "measured under. The harness refuses new work until it is resolved.<br>"
                     + "<br>".join(e(t) for t in c["changed_terms"][:6]) + "</p>")
        ix = c.get("ideas") or {}
        if ix:
            opn = ix["unaddressed"]
            p.append(f"<p class={'warn' if opn else 'note'}>"
                     f"<b>ideas from the operator: {ix['addressed']} of {ix['total']} "
                     f"answered</b>"
                     + ("" if not opn else ". No verdict yet on "
                        + ", ".join(f"{e(i)} ({e(ix['titles'].get(i, ''))})" for i in opn))
                     + "</p>")
        if c.get("conclusion"):
            p.append("<details><summary class=note>the researcher's own conclusion</summary>"
                     "<div class=concl>" + md(c["conclusion"][:6000]) + "</div></details>")
        if not c["families"]:
            p.append("<p class=note>No family proposed yet.</p></details>")
            continue
        p.append("<table><tr><th>#</th><th>family</th><th>outcome</th><th>headline</th>"
                 "<th>q</th><th>runs</th><th>hypothesis / why refused</th></tr>")
        for i, f in enumerate(c["families"], 1):
            why = f["text"][:240]
            if f.get("refusals"):
                why = "refused: " + "; ".join(str(x) for x in f["refusals"])[:240]
            p.append(f"<tr><td class=n>{i}</td><td class=n>{e(f['family_id'][:12])}</td>"
                     f"<td>{_verdict_cell(f)}</td>"
                     f"<td class=n>{e(str(f.get('mean') or ''))}</td>"
                     f"<td class=n>{e(str(f.get('q') or ''))}</td>"
                     f"<td class=n>{f.get('runs', 0)}</td>"
                     f"<td class=hyp>{e(why)}</td></tr>")
            if f.get("arms"):
                p.append(f"<tr><td></td><td colspan=6 class=note>"
                         f'<a href="/family?c={e(c["name"])}&f={e(f["family_id"])}">'
                         f'what this experiment is &mdash; {len(f["arms"])} arms</a></td></tr>')
        p.append("</table></details>")

    try:
        from imprinter import rounds as _R
        owned = _R.campaign_to_round()
    except Exception:                                      # noqa: BLE001
        owned = {}
    if owned:
        orphan = sorted(c["name"] for c in data if c["name"] not in owned)
        if orphan:
            p.append(f"<p class=note><b>{len(orphan)}</b> of {len(data)} campaigns belong to no "
                     f"opened round, so they have no recorded question and no close-out. They "
                     f"predate these records: {e(', '.join(orphan[:10]))}"
                     + ("&hellip;" if len(orphan) > 10 else "") + "</p>")
    p.append("<footer>Read from ledgers and cached scored reports; no family was re-scored to "
             "build this page. Test figures appear only for campaigns whose schedule evaluates "
             "the test split. This view is for the machine's owner: it refuses to run inside an "
             "agent session, because a page aggregating every campaign is exactly what would let "
             "one running agent read another's results.</footer></div>")
    return "\n".join(p)


def _round_verdict(r: dict) -> tuple[str, str]:
    """(css class, words). Three states, and the middle one is the honest default: a round with
    no close-out has not concluded anything, which is different from concluding nothing."""
    cl = r.get("close")
    if cl is None:
        return "open", "still open"
    return ("yes", "improved the model") if cl.get("improved") else ("no", "no improvement")


def _round_card(r: dict) -> str:
    """One card per round: the question, and whether anything improved the model.

    The verdict is the first thing on the card because it is the first thing anyone wants, and it
    is read from ``close.json`` rather than inferred from any family's verdict -- a search family
    separating on validation is not an improvement, and only the close-out says which standard
    was applied.
    """
    e = html.escape
    op, cl = r.get("open") or {}, r.get("close")
    kls, words = _round_verdict(r)
    rid = r["round"]
    p = [f"<div class='round {kls}'>",
         f"<h3><a href='/round?r={e(rid)}'>{e(op.get('label') or rid)}</a></h3>",
         f"<span class='verd {kls}'>{e(words)}</span>"]
    if cl and cl.get("headline", {}).get("nats") is not None:
        h = cl["headline"]
        pct = h.get("perplexity_pct")
        p.append(f" <span class=pill>{h['nats']:+.4f} nats"
                 + (f" &middot; {pct:+.2f}% perplexity reduction" if pct is not None else "")
                 + "</span>")
        if h.get("contrast"):
            p.append(f" <span class=pill>{e(str(h['contrast']))}</span>")
    if cl and cl.get("multi_commit"):
        p.append(" <span class=pill>multi-commit</span>")
    if op.get("question"):
        p.append(f"<p class=qn>{e(op['question'][:420])}"
                 + ("&hellip;" if len(op["question"]) > 420 else "") + "</p>")
    ds = []
    for c in op.get("campaigns", []):
        d = c.get("dataset") or {}
        if d.get("name") and d["name"] not in [x[0] for x in ds]:
            ds.append((d["name"], d.get("link") or "", d.get("licence") or "",
                       d.get("bytes_verified")))
    bits = []
    for name, link, lic, ver in ds:
        t = f"<a href='{e(link)}'>{e(name)}</a>" if link else e(name)
        if lic:
            t += f" <span class=dimtext>({e(lic)})</span>"
        if ver is False:
            t += " <span class=bad>bytes do not verify</span>"
        bits.append(t)
    models = {(c.get("model") or {}).get("backbone", "") for c in op.get("campaigns", [])}
    regime = sorted({(c.get("model") or {}).get("trained", "") for c in op.get("campaigns", [])
                     if c.get("model")})
    n_arms = sum(c.get("n_arms", 0) for c in op.get("campaigns", []))
    p.append(f"<p class=meta><b>{len(op.get('campaigns', []))}</b> campaigns &middot; "
             f"<b>{n_arms}</b> arms &middot; data: "
             + (", ".join(bits) or "none recorded")
             + (f" &middot; model: {e(', '.join(regime))}" if regime else "")
             + (f" &middot; opened {e((op.get('opened') or '')[:10])}" if op.get("opened") else "")
             + "</p>")
    del models
    # The card's novelty is about the IMPROVEMENT, so it comes from the close-out. Before a round
    # closes there is no measured improvement to be novel about, and the advance claim is shown as
    # what it is -- a claim.
    nov_c = (cl or {}).get("novelty") or ""
    nov_o = op.get("novelty") or ""
    def _kinds(v):
        """Each finding's leading **KIND** becomes a tag; the prose follows, asterisks stripped.

        The card is a summary, so it shows every finding's KIND and only the first one's text:
        a reader scanning eight cards wants to see at a glance that round seven found a negative
        result and a method result and no improvement. The full text is on the round's page.
        """
        items = v if isinstance(v, list) else [v]
        tags, first = [], ""
        for x in items:
            t = str(x)
            k = re.match(r"\s*\*\*(.+?)\*\*", t)
            if k:
                tags.append(k.group(1).rstrip(".").split(",")[0].strip())
                body = t[k.end():].lstrip(" .")
            else:
                body = t
            if not first:
                first = body.replace("**", "")
        return tags, first
    if nov_c:
        tags, first = _kinds(nov_c)
        chips = "".join(f"<span class=chip>{e(k)}</span>" for k in tags)
        p.append(f"<div class=nov><b>What is new</b> {chips}<br>{e(first[:430])}"
                 + ("&hellip;" if len(first) > 430 else "") + "</div>")
    elif cl:
        p.append("<div class='nov none'><b>What is new</b> &middot; not stated in the close-out. "
                 "<code>imprint close</code> takes a `novelty` field: what the round found that "
                 "has not been reported before -- an improvement, or a finding that is not one."
                 "</div>")
    elif nov_o:
        if isinstance(nov_o, list):
            nov_o = " · ".join(str(x) for x in nov_o)
        nov_o = nov_o.replace("**", "")
        p.append(f"<div class='nov none'><b>Would be new if confirmed</b> &middot; {e(nov_o[:380])}"
                 + ("&hellip;" if len(nov_o) > 380 else "") + "</div>")
    if cl and cl.get("conclusion"):
        p.append(f"<p class=note>{e(cl['conclusion'][:300])}"
                 + ("&hellip;" if len(cl["conclusion"]) > 300 else "") + "</p>")
    p.append("</div>")
    return "".join(p)


def rounds_section(root: str | None = None) -> str:
    """The rounds, newest first, above everything else on the page.

    Degrades to nothing when no round has been opened, which is the state every campaign that
    predates these records is in: the per-campaign tables below are unchanged and still carry
    them, so adding this section took nothing away.
    """
    from imprinter import rounds as R
    try:
        rs = R.discover(root)
    except OSError:
        rs = []
    if not rs:
        return ("<h2>Rounds</h2><p class=note>No round has been opened yet. "
                "<code>imprint open</code> records a round's question and resolves its datasets, "
                "models and arm configurations; <code>imprint close</code> records whether "
                "anything improved the model. Campaigns that predate these records still appear "
                "in full below.</p>")
    done = sum(1 for r in rs if r.get("close"))
    won = sum(1 for r in rs if (r.get("close") or {}).get("improved"))
    p = [f"<h2>Rounds</h2>",
         f"<p class=note>{len(rs)} opened, {done} closed, <b>{won}</b> improved the model by the "
         f"confirmation standard. A round's verdict comes from its close-out record, never from a "
         f"family's verdict: separating on a search split is a reason to run a confirmation, not "
         f"a result.</p>"]
    p += [_round_card(r) for r in rs]
    return "".join(p)


def _dl(pairs: list[tuple[str, str]]) -> str:
    rows = "".join(f"<dt>{html.escape(k)}</dt><dd>{v}</dd>" for k, v in pairs if v)
    return f"<dl class=kv>{rows}</dl>" if rows else ""


def round_page(rid: str, roots: list[str] | None = None,
               root: str | None = None) -> tuple[int, str]:
    """One round in full: the question it opened with, what it concluded, the datasets with their
    links and licences, the models, every arm's configuration, and the guidance the researcher
    was given."""
    from imprinter import rounds as R
    e = html.escape
    r = R.load(rid, root)
    if not r.get("open"):
        return 404, "<p>no such round</p>"
    op, cl = r["open"], r.get("close")
    kls, words = _round_verdict(r)
    b = [f"<p class=sub><a href='/'>&larr; all rounds and campaigns</a></p>",
         f"<h1>{e(op.get('label') or rid)}</h1>",
         f"<p><span class='verd {kls}'>{e(words)}</span>"
         + (f" &nbsp;<span class=pill>opened {e((op.get('opened') or '')[:10])}</span>"
            if op.get("opened") else "")
         + (f" <span class=pill>closed {e((cl.get('closed') or '')[:10])}</span>" if cl else "")
         + "</p>",
         "<h2>The question, as written before the round ran</h2>",
         f"<div class=concl>{md(op.get('question') or '')}</div>"]
    nov_open, nov_close = op.get("novelty") or "", (cl or {}).get("novelty") or ""
    if nov_open or nov_close:
        b.append("<h2>Novelty</h2>")
        if nov_close:
            b.append("<div class=nov><b>What this round found that has not been reported "
                     "before</b></div>")
            if isinstance(nov_close, list):
                b.append("<ul>" + "".join(f"<li>{md(str(x))}</li>" for x in nov_close) + "</ul>")
            else:
                b.append(f"<div class=concl>{md(nov_close)}</div>")
        if nov_open:
            b.append("<div class='nov none'><b>What would have been new, claimed before the round "
                     "ran</b></div>"
                     f"<div class=concl>{md(nov_open if isinstance(nov_open, str) else chr(10).join('- ' + str(x) for x in nov_open))}</div>")
        if cl and not nov_close:
            b.append("<p class=note>The close-out records nothing as new. That is a legitimate "
                     "answer -- most rounds confirm or refute rather than discover -- but it "
                     "should be deliberate.</p>")
    if op.get("success_looks_like"):
        b.append("<h2>What would count as an answer</h2>"
                 f"<div class=concl>{md(op['success_looks_like'])}</div>")

    if cl:
        b.append("<h2>Close-out</h2>")
        h = cl.get("headline") or {}
        rows = [("Improved the model?", f"<b class='{kls}'>{e(words)}</b>"),
                ("Standard applied", e(cl.get("standard") or "not stated")),
                ("Headline", (f"{h['nats']:+.4f} nats"
                              + (f" &nbsp; <b>{h['perplexity_pct']:+.3f}%</b> perplexity "
                                 f"reduction (positive is better)"
                                 if h.get("perplexity_pct") is not None else "")
                              + (f" &nbsp; <span class=pill>{e(str(h['contrast']))}</span>"
                                 if h.get("contrast") else ""))
                             if h.get("nats") is not None else ""),
                ("Scored families", str(len(cl.get("families") or [])))]
        b.append(_dl(rows))
        pr = cl.get("predicate") or {}
        if pr.get("text"):
            v = pr.get("verdict")
            b.append(f"<p class=note>Pre-registered predicate, verbatim &mdash; "
                     f"<b class='{'true' if v else 'false'}'>"
                     f"{'held' if v else 'did not hold' if v is not None else 'no verdict'}</b>:"
                     f"</p><p class=pred>{e(pr['text'])}</p>")
        b.append("<h3>The researcher's conclusion</h3>"
                 f"<div class=concl>{md(cl.get('conclusion') or '')}</div>")
        if cl.get("refutations"):
            b.append("<h3>Withdrawn</h3><ul>"
                     + "".join(f"<li>{e(str(x))}</li>" for x in cl["refutations"]) + "</ul>"
                     + "<p class=note>A round that withdrew one of its own numbers is more "
                       "trustworthy than one that did not; the withdrawal is the record.</p>")
        if cl.get("lessons"):
            b.append("<h3>Lessons for the primer</h3><ul>"
                     + "".join(f"<li>{e(str(x))}</li>" for x in cl["lessons"]) + "</ul>")
        if cl.get("commits"):
            cm = ", ".join(f"{e(str(c.get('sha', ''))[:10])} ({e(str(c.get('when', '')))})"
                           for c in cl["commits"])
            b.append(f"<p class=note>Commits: {cm}."
                     + (" <b>More than one revision carried this round, so no single commit "
                        "reproduces every number.</b>" if cl.get("multi_commit") else ""))
    else:
        b.append("<h2>Close-out</h2><p class=note>Not closed yet. "
                 "<code>imprint close</code> records whether anything improved the model, the "
                 "headline in nats and perplexity, the pre-registered predicate verbatim, what "
                 "was withdrawn, and the researcher's own conclusion.</p>")

    if op.get("guidance"):
        b.append("<h2>The guidance the researcher was given</h2><ul>")
        for g in op["guidance"]:
            b.append(f"<li>{e(g.get('name') or '')} &mdash; <code>{e(g.get('path') or '')}</code>"
                     + ("" if g.get("exists") else " <span class=bad>missing</span>") + "</li>")
        b.append("</ul>")

    b.append("<h2>Datasets</h2>")
    seen = set()
    for c in op.get("campaigns", []):
        d = c.get("dataset") or {}
        if not d.get("name") or d["name"] in seen:
            continue
        seen.add(d["name"])
        sp = d.get("split") or {}
        ver = d.get("bytes_verified")
        state = ("verified against its fingerprints when the round opened" if ver
                 else "<b class=bad>did NOT verify when the round opened</b>" if ver is False
                 else "not content-addressed, so the bytes are not pinned")
        b.append(f"<h3>{e(d['name'])}</h3>")
        b.append(_dl([
            ("Dataset", e(d.get("dataset") or "")),
            ("Link", f"<a href='{e(d['link'])}'>{e(d['link'])}</a>" if d.get("link") else ""),
            ("Licence", e(d.get("licence") or "not recorded")
             + ("" if d.get("redistributable") is None
                else " &middot; redistributable" if d.get("redistributable")
                else " &middot; <b>not redistributable</b>")),
            ("Attribution", e(d.get("attribution") or "")),
            ("Size", (f"{d['n_records']:,} records" if d.get("n_records") else "")
             + (f", {d['n_tokens']:,} tokens" if d.get("n_tokens") else "")
             + (f" &middot; {sp.get('train'):,}/{sp.get('val'):,}/{sp.get('test'):,} "
                f"train/val/test" if sp.get("train") else "")),
            ("Record", f"{d.get('block_size')} positions, vocabulary {d.get('vocab_size')}"
             + (f", vectors of {d['continuous_dim']}" if d.get("continuous_dim") else "")
             + (f", {d['n_classes']} classes" if d.get("n_classes") else "")
             + (f", scored ids {d['scored_ids']}" if d.get("scored_ids") else "")),
            ("Fingerprints", f"{d.get('n_files_pinned', 0)} files pinned &middot; {state}"),
            ("Pack", f"<code>{e(d.get('pack') or '')}</code>"),
        ]))

    b.append("<h2>Model</h2>")
    seenm = set()
    for c in op.get("campaigns", []):
        m = c.get("model") or {}
        k = (m.get("backbone"), m.get("revision"))
        if not m or k in seenm:
            continue
        seenm.add(k)
        g = m.get("geometry") or {}
        b.append(_dl([
            ("Backbone", f"<code>{e(m.get('backbone') or '')}</code>"),
            ("Regime", e(m.get("trained") or "")
             + ("" if m.get("pretrained") else
                " &mdash; this project measures ~20% perplexity from a coordinate when a model "
                "is trained from scratch, ~7% fine-tuned and 0.04% frozen, so the regime is the "
                "first thing a number needs")),
            ("Repository", f"<a href='{e(m['link'])}'>{e(m.get('repo') or '')}</a>"
             if m.get("link") else e(m.get("repo") or "")),
            ("Revision", f"<code>{e(m.get('revision') or '')}</code>"),
            ("Licence", e(m.get("licence") or "")),
            ("Attribution", e(m.get("attribution") or "")),
            ("Geometry", f"{g.get('n_layer')} layers &times; {g.get('n_head')} heads "
                         f"&times; {g.get('n_embd')} wide" if g else ""),
        ]))

    b.append("<h2>Every experiment, as configured</h2>")
    for c in op.get("campaigns", []):
        sch = "search (test split never evaluated)" if not c.get("evaluates_test") else \
              "evaluates the test split"
        b.append(f"<h3>{e(c['name'])} <span class=pill>{e(sch)}</span> "
                 f"<span class=pill>seeds {e(str(c.get('seeds_available') or []))}</span> "
                 f"<span class=pill>{c.get('budget_gpu_hours', 0):g} GPU-h budget</span></h3>")
        if c.get("floors"):
            b.append(f"<p class=note>floors: {e(json.dumps(c['floors']))}</p>")
        if not c.get("arms"):
            b.append("<p class=note>No specs in this campaign's directory &mdash; it adopts "
                     "another campaign's arms.</p>")
            continue
        b.append("<table class=design><tr><th>arm</th><th>arm id</th><th>task</th>"
                 "<th>coordinates</th><th>schedule</th></tr>")
        for a in c["arms"]:
            co = "<br>".join(
                f"<b>{e(x['name'])}</b> <span class=chip>{e(x['site'])}</span>"
                f"<span class=chip>{e(x['kind'])}</span> "
                f"<span class=dimtext>{e(x['allocation'])} &middot; from {e(x['extractor'])}"
                f"</span>" + (f"<br><span class=dimtext>{e(x['why'])}</span>" if x.get("why")
                              else "")
                for x in a["coordinates"]) or "<span class=dimtext>none</span>"
            sc = a.get("schedule") or {}
            b.append(f"<tr><td><b>{e(a['name'])}</b>"
                     + (f"<br><span class=dimtext>{e(a['notes'])}</span>" if a.get("notes")
                        else "")
                     + f"</td><td class=n>{e(a['arm_id'][:12])}</td>"
                     f"<td class=n>{e(a.get('task') or '')}</td><td>{co}</td>"
                     f"<td class=n>{sc.get('max_iters')} steps<br>"
                     f"lr {sc.get('learning_rate')}<br>"
                     f"{sc.get('records_per_step')} rec/step</td></tr>")
        b.append("</table>")

    return 200, (f"<!doctype html><meta charset=utf-8><title>{e(op.get('label') or rid)}</title>"
                 f"<style>{CSS}</style><div class=wrap>" + "".join(b) + "</div>")


def doc_page(campaign: str, fname: str, roots: list[str] | None = None) -> tuple[int, str]:
    """One document from one campaign. The campaign name and filename both come from a URL, so
    the campaign must be one discovery found and the filename one of DOCS -- never a path
    joined from user input."""
    if fname not in DOCS:
        return 404, "<p>not a document this page serves</p>"
    for c in collect(roots):
        if c["name"] != campaign:
            continue
        path = os.path.join(c["dir"], fname) if c["dir"] else ""
        if not path or not os.path.exists(path):
            return 404, f"<p>{html.escape(campaign)} has no {html.escape(fname)}</p>"
        try:
            text = open(path, encoding="utf-8", errors="replace").read()
        except OSError as e:
            return 500, f"<p>{html.escape(str(e))}</p>"
        body = (f"<pre class=doc>{html.escape(text)}</pre>" if fname.endswith(".tsv")
                else md(text))
        return 200, (f"<!doctype html><meta charset=utf-8>"
                     f"<title>{html.escape(campaign)}/{html.escape(fname)}</title>"
                     f"<style>{CSS}</style><div class=wrap>"
                     f"<p class=sub><a href='/'>&larr; all campaigns</a> &middot; "
                     f"{html.escape(c['dir'])}/{html.escape(fname)}</p>{body}</div>")
    return 404, "<p>no such campaign</p>"


def family_page(campaign: str, fid: str, roots: list[str] | None = None) -> tuple[int, str]:
    """One family in full: what it asked, what each arm was, and what it compared."""
    e = html.escape
    for c in collect(roots, want_design=True):
        if c["name"] != campaign:
            continue
        for f in c["families"]:
            if f["family_id"] != fid:
                continue
            body = [f"<p class=sub><a href='/'>&larr; all campaigns</a> &middot; "
                    f"{e(campaign)} &middot; {e(fid[:12])}</p>",
                    f"<h2>{e(f['text'][:400])}</h2>",
                    f"<p class=note>{_verdict_cell(f)} &nbsp; headline "
                    f"{e(str(f.get('mean') or '-'))} &nbsp; q {e(str(f.get('q') or '-'))} "
                    f"&nbsp; seeds {e(str(f.get('seeds') or []))} &nbsp; "
                    f"{f.get('runs', 0)} runs finished</p>",
                    f["design"] or "<p class=note>no arm detail recorded</p>"]
            if f.get("predicate"):
                body.append(f"<p class=pred>predicate: {e(f['predicate'])}</p>")
            if f.get("refusals"):
                body.append("<div class=warn>refused: "
                            + e("; ".join(str(x) for x in f["refusals"])) + "</div>")
            return 200, (f"<!doctype html><meta charset=utf-8><title>{e(fid[:12])}</title>"
                         f"<style>{CSS}</style><div class=wrap>" + "".join(body) + "</div>")
    return 404, "<p>no such family</p>"


def build(roots: list[str] | None = None) -> str:
    roots = roots if roots is not None else discover()
    data = collect(roots)
    unknown = [d["name"] for d in data if not d.get("known")]
    note = f"{len(data)} campaigns under {RUN_ROOTS}."
    if unknown:
        note += (f" No campaign file found for {len(unknown)} of them "
                 f"({', '.join(unknown[:4])}), so their budgets and split are unknown.")
    return render(data, root_note=note)


def serve(roots: list[str] | None, port: int, host: str = "127.0.0.1") -> int:
    """Regenerate on each request, so the page is live rather than a snapshot."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def do_GET(self):                                  # noqa: N802
            from urllib.parse import parse_qs, urlparse
            u = urlparse(self.path)
            code = 200
            try:
                if u.path == "/family":
                    q = parse_qs(u.query)
                    code, page = family_page(q.get("c", [""])[0], q.get("f", [""])[0], roots)
                    body = page.encode()
                elif u.path == "/round":
                    q = parse_qs(u.query)
                    code, page = round_page(q.get("r", [""])[0], roots)
                    body = page.encode()
                elif u.path == "/doc":
                    q = parse_qs(u.query)
                    code, page = doc_page(q.get("c", [""])[0], q.get("f", [""])[0], roots)
                    body = page.encode()
                else:
                    body = build(roots).encode()
            except Exception as e:                         # never take the server down
                body = f"<pre>dashboard error: {html.escape(str(e))}</pre>".encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):                         # quiet
            return

    srv = ThreadingHTTPServer((host, port), H)
    print(f"dashboard on http://{host}:{port}  (ctrl-c to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
