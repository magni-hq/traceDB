"""tracedb ask: answer "where is / what is / how do we X" in one call, in seconds.

Runs the search runbook's first steps at once instead of one by one: the ontology (ops pages, memory, every node's
summary) and the full-text index are queried in parallel with the question's content words, the two rankings are
fused (reciprocal rank, curated ops/memory pages first), and the best page is printed inline, so most questions need
no second command. Every other hit carries its exact follow-up command.

    tracedb ask "where is the dashboard"        # text: best page inline + ranked hits
    tracedb ask "gpu boxes" --json --limit 5       # for scripts and bench/ask_eval.py

The ontology is optional (ontolagni importable and $ONTOLAGNI_DIR / $ONTOLOGY_DIR / ~/ontology present); without it
only the full-text index answers.
"""
from __future__ import annotations
import os, re, subprocess, threading, time
from concurrent.futures import ThreadPoolExecutor

# question words that only dilute an AND query ("where is the dashboard" -> "dashboard")
STOP = set("""a an the is are was were be been being am of to in on at for and or nor not no do does did done how what
which who whom whose where when why can could should would will shall may might must we i me my you your our ours it its
this that these those with from by about into onto as any there their them they he she his her have has had get got
use used using make made find show tell give need want let s t please one some all just only also than then so if
whats wheres hows does doesn dont don go goes much many
yet really actually exactly whatever able trying working happened look looking search tracedb ontology ontolagni
ve re ll aren isn wasn weren didn haven hasn won wouldn couldn shouldn e.g eg i.e ie etc nad teh adn thorugh thru""".split())
# rank boost for curated pages by top-level id; small: ontolagni find already ranks ops pages up (x1.6)
CURATED = {"ops": 1.3, "memory": 1.5, "policy": 1.3, "skills": 1.2, "projects": 1.3}
RRF_K = 10
PAGE_BUDGET = 6000
PAGE_READ = PAGE_BUDGET + 1024


def content_words(question: str) -> list[str]:
    ws = re.findall(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*", question)
    keep = [w for w in ws if w.lower().strip(".-") not in STOP]
    return keep or ws


TEXT_TERMS = 5


def text_terms(words: list[str], onto) -> list[str]:
    """The full-text index ANDs every term, then ORs them: a long question ANDs to nothing and its OR over common words
    scans every generation (7-12 s). Keep the TEXT_TERMS most selective words, rarest first by ontology frequency
    (a word the ontology does not know, a typo or a name, comes after the known rare ones), in question order."""
    if len(words) <= TEXT_TERMS:
        return words
    inv = getattr(onto, "_inv", None) or {}
    df = {w: len(inv.get(w.lower().strip("."), ())) for w in words}
    # rarest known words first; words the ontology never saw (typos, or names) after them
    keep = set(sorted(dict.fromkeys(words), key=lambda w: (df[w] == 0, df[w], -len(w)))[:TEXT_TERMS])
    return [w for w in dict.fromkeys(words) if w in keep]


def plain_query(text: str) -> str:
    """`tracedb search` input: a question of more than 3 words without FTS syntax loses its question words
    ("how do I get aws credentials without logging in" -> "aws credentials logging"); anything else is kept as typed."""
    if re.search(r'["*]|\b(AND|OR|NOT|NEAR)\b', text):
        return text
    ws = re.findall(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*", text)
    if len(ws) <= 3:
        return text
    keep = [w for w in ws if w.lower().strip(".-") not in STOP]
    return " ".join(keep[:TEXT_TERMS * 2]) if keep else text


# "what is running now", "is X stuck": answered from snapshots the ops host publishes (rsi-sync, stallwatch, the reapers),
# each shown with its age. Exact live state still needs the ops host itself (ops/stallwatch, ops/pb-team).
LIVE_WORDS = {"running", "now", "currently", "live", "stuck", "status", "alive", "idle", "active", "stopped", "dead",
              "busy", "hung", "stalled", "down", "up"}


def _setting(key: str) -> str:
    """A deployment setting: the process environment, else ~/.config/tracedb/env (the `tracedb` wrapper runs ask
    in-process without sourcing that file). Host names and paths live there, never in this public code."""
    v = os.environ.get(key)
    if v is None:
        f = os.environ.get("TRACEDB_ENV_FILE") or os.path.expanduser("~/.config/tracedb/env")
        try:
            with open(f, encoding="utf-8") as fh:
                lines = fh.read().splitlines()
        except (OSError, UnicodeDecodeError):
            lines = []
        for l in lines:   # the last KEY=value line wins, as when the file is sourced
            l = l.strip()
            l = l[7:].lstrip() if l.startswith("export ") else l
            k, eq, val = l.partition("=")
            if eq and k == key:
                val = val.strip()
                v = val[1:-1] if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"" else val
    return (v or "").strip()


# TRACEDB_OPS_HOST: the ssh alias of the ops host, which runs the lanes (also the name of its lane snapshot);
# TRACEDB_OPS_LANES_DIR: the lane code checkout on that host, e.g. ~/<repo> (it must hold lab/rsi-vis/lanes.py).
LIVE_HOST = _setting("TRACEDB_OPS_HOST")
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", LIVE_HOST):
    LIVE_HOST = ""   # unset, or not a plain host alias (a leading '-' would reach ssh as an option): no live fetch
LIVE_DIR = _setting("TRACEDB_OPS_LANES_DIR")
LIVE = {"registry": "rsi/registry/registry.json", "stallwatch": "rsi/stallwatch/status.json", "ec2": "rsi/reaper/ec2/status.json",
        **({"lanes": f"rsi/lanes/{LIVE_HOST}.json"} if LIVE_HOST else {})}


def _age(ts: str) -> str:
    import datetime as dt
    try:
        t = dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
        m = (dt.datetime.now(dt.timezone.utc) - t).total_seconds() / 60
        return f"{m:.0f} min old" if m < 120 else f"{m / 60:.1f} h old"
    except Exception:
        return "age unknown"


# run where the lanes live: the lane registry (0.06 s) and stallwatch's own status file, both read fresh
def _live_sh(host: str, d: str) -> str:
    import shlex
    return (f"set -e; cd {shlex.quote(d) if not d.startswith('~/') else '~/' + shlex.quote(d[2:])}; mkdir -p ~/.cache/ask-live; "
            f"python3 lab/rsi-vis/lanes.py --host {shlex.quote(host)} --out ~/.cache/ask-live/lanes.json >/dev/null; "
            "echo @@lanes; cat ~/.cache/ask-live/lanes.json; echo; echo @@stallwatch; cat ~/.local/state/stallwatch/status.json; "
            "echo; echo @@registry; cat ~/rsi-vis-data/registry.json 2>/dev/null || true")


# the governed lane registry (team, priority, status, seats, newest status line), built every 5 min next to the lanes.
# When present it replaces the raw lane-manifest list, which also holds every finished or parked manifest.
REGISTRY_ROWS = 40


def _live_fetch() -> tuple[dict, str]:
    """Current lanes + stallwatch status straight from the lane host: locally when this is that host, else one
    `ssh` (5 s connect timeout). ({}, why) when neither works; the caller falls back to the published snapshots."""
    import json as _j, subprocess
    if os.environ.get("TRACEDB_ASK_LIVE", "1") == "0":
        return {}, "off"
    if not (LIVE_HOST and LIVE_DIR):
        return {}, "no live host set (TRACEDB_OPS_HOST + TRACEDB_OPS_LANES_DIR)"
    here = os.path.exists(os.path.expanduser("~/.local/state/stallwatch/status.json")) and \
        os.path.exists(os.path.join(os.path.expanduser(LIVE_DIR), "lab/rsi-vis/lanes.py"))
    if here:
        # The registry takes precedence in live_summary. Avoid rebuilding the
        # discarded manifest, but retain the original fetch on incomplete input.
        try:
            with open(os.path.expanduser("~/rsi-vis-data/registry.json"), encoding="utf-8") as stream:
                registry = _j.load(stream)
            if isinstance(registry, dict) and isinstance(registry.get("rows"), list) and registry["rows"]:
                with open(os.path.expanduser("~/.local/state/stallwatch/status.json"), encoding="utf-8") as stream:
                    watch = _j.load(stream)
                if isinstance(watch, dict):
                    return {"registry": registry, "stallwatch": watch}, "local"
        except (OSError, ValueError, RecursionError):
            pass
    sh = _live_sh(LIVE_HOST, LIVE_DIR)
    cmd = ["bash", "-c", sh] if here else \
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", LIVE_HOST, sh]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except Exception as e:
        return {}, f"unreachable ({type(e).__name__})"
    out, key, buf = {}, None, []
    for line in r.stdout.splitlines() + ["@@end"]:
        if line.startswith("@@"):
            if key and buf:
                try:
                    out[key] = _j.loads("\n".join(buf))
                except ValueError:
                    pass
            key, buf = line[2:], []
        else:
            buf.append(line)
    return out, ("local" if here else f"ssh {LIVE_HOST}")


def live_summary(store, fetched=None) -> dict:
    import json as _j
    got, how = _live_fetch() if fetched is None else fetched
    src = {k: f"live via {how}" for k in got}
    for k, path in LIVE.items():
        if k == "lanes" and isinstance(got.get("registry"), dict) and got["registry"].get("rows"):
            continue
        if k not in got:
            try:
                got[k] = _j.loads(store.read(path, max_bytes=-1))
                src[k] = path
            except Exception:
                pass
    out = {}
    R = got.get("registry")
    if R and R.get("rows"):
        rows = [x for x in R["rows"] if x.get("status") == "active"]
        rows.sort(key=lambda x: (x.get("priority", float("inf")), x["lane"]))
        out["registry"] = {"source": src["registry"], "age": _age((R.get("meta") or {}).get("snapshot", "")),
                           "active": len(rows), "total": len(R["rows"]),
                           "lanes": [f"{x['lane']}: P{x.get('priority')} rsi={x.get('rsi')} {len(x.get('live') or [])}/"
                                     f"{x.get('max_seats', '?')} seats live"
                                     + (f", status {x['status_age_h']} h old{' STALE' if x.get('stale') else ''}"
                                        if x.get("status_age_h") is not None else ", no status line")
                                     + (f": {' '.join(str(x['status_head']).split())[:140]}" if x.get("status_head") else "")
                                     for x in rows[:REGISTRY_ROWS]]}
        # Bound the verbose status excerpts without dropping lower-priority active lanes.
        out["registry"]["lanes"].extend(
            f"{x['lane']}: P{x.get('priority', '?')} rsi={x.get('rsi', '?')}" for x in rows[REGISTRY_ROWS:])
    L = got.get("lanes")
    if L and "registry" not in out:
        out["lanes"] = {"source": src["lanes"], "age": _age(L.get("generated", "")),
                        "lanes": [f"{x['lane']}: {x.get('state')}, {len(x.get('live_seats') or [])}/{len(x.get('seats') or [])} seats live"
                                  + (f" ({', '.join(x['live_seats'][:8])})" if x.get("live_seats") else "") for x in L.get("lanes", [])]}
    W = got.get("stallwatch")
    if W:
        acts: dict = {}
        for x in W.get("seats", []):
            acts.setdefault(x.get("action", "?"), []).append(x.get("seat", "?"))
        # rows are systemd units ({unit}) or stale-output checks ({output}, since 2026-12): name either
        bad = [f"{u.get('unit') or u.get('output') or '?'}: {u.get('result')}" for u in W.get("units", [])
               if u.get("result") not in ("success", None)]
        out["stallwatch"] = {"source": src["stallwatch"], "age": _age(W.get("at", "")),
                             "seats_by_action": {a: (len(v), v[:10]) for a, v in sorted(acts.items(), key=lambda kv: -len(kv[1]))},
                             "failed_units": bad}
    E = got.get("ec2")
    if E:
        out["ec2"] = {"source": src["ec2"], "age": _age(E.get("at", "")),
                      "instances": [f"{x.get('name') or x.get('id')} {x.get('type')} {x.get('lifecycle')} {x.get('age_h')} h: {x.get('action')}"
                                    for x in E.get("instances", [])]}
    return out


SKIP_ROOTS = ("eval/",)               # search test sets quote the questions verbatim: never an answer
ANCHOR_DF = 12                       # a word in at most this many ontology nodes names a specific thing
ANCHOR_HIT, ANCHOR_MISS = 1.4, 0.6


def anchor_terms(question: str, words: list[str], onto) -> set[str]:
    """Words that pin the answer down, which a common word would otherwise outrank: a possessive name ("alice's
    report": alice), or the rare part of a compound token, the way ids and host names are written ("db-replicas":
    replicas in a handful of nodes). A plain English word is never an anchor: rare in the ontology ("codes", "synced") is not
    the same as specific. Every anchor must occur in at least one node."""
    inv = getattr(onto, "_inv", None) or {}
    df = lambda w: len(inv.get(w, ()))
    out = {w.lower() for w in re.findall(r"([A-Za-z][A-Za-z0-9_]*)'s\b", question)
           if w.lower() not in STOP and df(w.lower()) >= 1}
    for w in words:
        if re.search(r"[-.]|\d", w.strip(".")):
            for part in re.split(r"[-.]+", w.lower().strip(".")):
                if len(part) >= 4 and part not in STOP and 1 <= df(part) <= ANCHOR_DF:
                    out.add(part)
    return out


def _node_words(onto, c) -> str:
    n = (onto.nodes.get(c["id"]) if onto is not None else None) or {}
    return " ".join([c["id"], n.get("summary", ""), n.get("text", ""), c.get("snippet", ""), c.get("path", "")]).lower()


def _onto_dir() -> str | None:
    for d in (os.environ.get("ONTOLAGNI_DIR"), os.environ.get("ONTOLOGY_DIR"), os.path.expanduser("~/ontology")):
        if d and os.path.exists(os.path.join(d, "ontology.jsonl")):
            return d
    return None


_ONTO: dict = {}  # a long-lived process (tracedb ask-serve) keeps the loaded ontology: {"key": ..., "onto": ...}
_ONTO_LOCK = threading.Lock()
_ONTO_EXPECT = threading.local()  # AskServer pins .expected (canonical realpath or None) across ask()


class OntoDirDrift(RuntimeError):
    """The effective ontology directory changed between server admission and load."""


def _onto_key(d: str):
    """What a loaded ontology depends on: the files' size+mtime (ontology-sync rewrites them every ~5 min)."""
    try:
        return (os.path.realpath(d),) + tuple((s.st_size, s.st_mtime_ns) for s in
                                              (os.stat(os.path.join(d, f)) for f in ("ontology.jsonl", "meta.json")))
    except OSError:
        return None


def _load_onto():
    d = _onto_dir()
    real = os.path.realpath(d) if d else None
    if hasattr(_ONTO_EXPECT, "expected") and real != _ONTO_EXPECT.expected:
        raise OntoDirDrift(f"expected {_ONTO_EXPECT.expected!r}, got {real!r}")
    if not real:
        return None
    try:
        from ontolagni.query import Onto
    except ImportError:
        return None
    key = _onto_key(real)
    with _ONTO_LOCK:  # one load at a time; a repeat ask in the same process reuses it until the files change
        if key is not None and _ONTO.get("key") == key:
            return _ONTO["onto"]
        onto = Onto(real)
        if key is not None:
            _ONTO.update(key=key, onto=onto)
        return onto


def _owner(onto, path: str) -> str:
    """The ontology node a file belongs to (deepest one), else the file's directory."""
    if onto is not None:
        chain = onto.where(path)
        if chain:
            return chain[0]["id"]
    return path.rsplit("/", 1)[0] if "/" in path else path


QCUE = re.compile(r"\b(where|find|what|which|who|how|why|when|is there|are there|do we|did we|have we|status|show|tell me|"
                  r"open|list|can you|could you)\b|\?", re.I)


def split_parts(text: str) -> list[str]:
    """The asks inside one message. People write several at once ("two more things: 1. which weights ... 2. what is
    going on with X"), or a remark before the question ("approved the resize. what is X?"); one query over all of
    it lets the parts drown each other. Returns the asking parts (at most 3), or [text] when it is one question."""
    t = re.sub(r"\b(e\.g|i\.e|etc)\.", lambda m: m.group(1).replace(".", ""), text, flags=re.I)
    segs = [x.strip() for x in re.split(r"(?<=[?!.])\s+|\s+\d[.)]\s+|(?:^|\s)\d[.)]\s+|[;\n]+", t) if x and x.strip()]
    asks = [x for x in segs if QCUE.search(x) and sum(1 for w in re.findall(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*", x)
                                                     if w.lower().strip(".-") not in STOP) >= 1]
    return asks[:3] if len(segs) > 1 and asks else [text]


def _nodes(rows) -> list:
    """Real nodes only: on no match `find` returns a {"kind": "hint", "id": None} row with search advice."""
    return [r for r in rows if isinstance(r.get("id"), str) and r.get("kind") != "hint"]


def _rank(part: str, onto, ix, limit: int, timing: dict, pool=None) -> tuple[list, str]:
    """Ranked candidates for one ask: ontology + full text fused, anchors applied, curated pages first."""
    words = content_words(part)
    q = " ".join(words)

    def find():
        started = time.time()
        nodes = _nodes(onto.find(q, limit=limit * 2) if onto else [])
        return nodes, time.time() - started

    # The index only reads ontology term frequencies. Join before fusing either ranking.
    pending = pool.submit(find) if pool is not None and onto and ix else None
    t = time.time()
    try:
        depth = limit * 3
        # Search deeper for cited quantities without adding unrelated text votes.
        budget = depth * 2 if _quantities(part) else depth
        hits = ix.search(" ".join(text_terms(words, onto)), limit=budget, per_file=1, snippets=True) if ix else []
        extra = hits[depth:]
        if extra:
            hits = hits[:depth]
            if not measurement_excerpt(part, hits):
                for candidate in extra:
                    if measurement_excerpt(part, [candidate]):
                        hits.append(candidate)
                        break
    except Exception as e:  # the ontology alone still answers
        hits, timing["search_error"] = [], repr(e)[:200]
    timing["search"] = round(timing.get("search", 0) + time.time() - t, 2)

    found, elapsed = pending.result() if pending is not None else find()
    timing["find"] = round(timing.get("find", 0) + elapsed, 2)
    cand: dict[str, dict] = {}

    def slot(id_):
        return cand.setdefault(id_, {"id": id_, "score": 0.0, "via": []})

    found = [n for n in found if not n["id"].startswith(SKIP_ROOTS)]
    for r, n in enumerate(found):
        c = slot(n["id"])
        c["score"] += 1.0 / (RRF_K + r)
        c["via"].append("ontology")
        c.update({k: n[k] for k in ("kind", "summary", "readme") if n.get(k)})
    hits = [h for h in hits if not h["path"].startswith(SKIP_ROOTS)]
    for r, h in enumerate(hits):
        c = slot(_owner(onto, h["path"]))
        if "text" not in c["via"]:  # an owner counts its best text hit only: 500 matching files in one dir is one answer
            c["score"] += 1.0 / (RRF_K + r)
            c["via"].append("text")
            c.setdefault("snippet", h.get("snippet", ""))
            c.setdefault("path", h["path"])
            c.setdefault("cmd", h["cmd"])
    anchors = anchor_terms(part, words, onto)
    if anchors and onto is not None:
        for a in anchors:  # the nodes a distinctive word points at must be candidates
            for r, n in enumerate(_nodes(onto.find(a, limit=3))):
                c = slot(n["id"])
                c["score"] += 0.5 / (RRF_K + r)
                if "ontology" not in c["via"]:
                    c["via"].append("ontology")
    for c in cand.values():
        top = c["id"].split("/")
        page = CURATED.get(top[0], 1.0) if len(top) <= 2 else 1.0  # the curated pages themselves, not data under them
        # Treat a named multiword topic as one extra retrieval vote.
        if len(top) == 2 and top[0] in CURATED and "-" in top[1]:
            title = top[1].lower().split("-")
            if part.lower().replace("-", " ").split()[:len(title)] == title or q.lower().split()[:len(title)] == title:
                c["score"] += 1.0 / RRF_K
        if anchors:
            c["score"] *= ANCHOR_HIT if any(a in _node_words(onto, c) for a in anchors) else ANCHOR_MISS
        c["score"] *= page * (1.25 if len(c["via"]) > 1 else 1.0)
        if onto is not None and c["id"] in onto.nodes:
            n = onto.nodes[c["id"]]
            c.setdefault("summary", n.get("summary", ""))
            if n.get("readme"):
                c.setdefault("readme", n["readme"])
        if "cmd" not in c:
            c["cmd"] = f"tracedb get {c['readme']}" if c.get("readme") else f"tracedb ls {c['id']}/ --limit 50"
        c["score"] = round(c["score"], 4)
    ranked = collapse_series(sorted(cand.values(), key=lambda c: -c["score"]))
    # Keep the best matching measurement visible even when many pages
    # discuss the subject without giving the requested quantity.
    visible = ranked[:limit]
    if 0 < limit < len(ranked):
        evidence = measurement_excerpt(part, ranked)
        if evidence:
            hit = next(c for c in ranked if (c.get("path"), c.get("snippet")) == evidence)
            if hit not in visible:
                visible[-1] = hit
    return visible, q


DATED = re.compile(r"20\d\d-?[01]\d-?[0-3]\d(?:T?\d{4,6}Z?)?")


def collapse_series(ranked: list) -> list:
    """Dated copies of one thing (rsi/inbox/20261130-plan-2026-11-30, ...-20261203-...) take one slot: the newest copy,
    at the series' best rank, with "older": how many it hides. Otherwise four stale daily plans fill the top four."""
    out, at = [], {}
    for c in ranked:
        key = DATED.sub("#", c["id"])
        if key == c["id"]:
            out.append(c)
        elif key not in at:
            at[key] = len(out); out.append(c)
        else:
            i = at[key]; keep, old = (c, out[i]) if DATED.findall(c["id"]) > DATED.findall(out[i]["id"]) else (out[i], c)
            keep["older"] = out[i].get("older", 0) + 1
            keep["score"] = max(keep["score"], old["score"])
            out[i] = keep
    return out


# ASK_ALSO_CMD: an executable run beside every ask with the question as its one argument (e.g. a search over a
# library this index does not hold); its stdout is shown under "## also". Set it in the env file; unset: nothing runs.
ALSO_TIMEOUT = 8.0
ALSO_BYTES = 4000


def also(question: str) -> dict | None:
    cmd = _setting("ASK_ALSO_CMD")
    if not cmd:
        return None
    try:  # an extra: a slow or broken command must never cost the answer
        p = subprocess.run([cmd, question], capture_output=True, timeout=ALSO_TIMEOUT, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"cmd": os.path.basename(cmd), "error": type(e).__name__}
    text = p.stdout[:ALSO_BYTES].decode("utf8", "replace").rstrip()
    if p.returncode:
        return {"cmd": os.path.basename(cmd), "error": f"exit {p.returncode}"}
    return {"cmd": os.path.basename(cmd), "text": text} if text else None


def facts_numbers(store, question: str) -> dict | None:
    """The "numbers" section: facts/ measurements matching a numeric question (tracedb.facts.numbers). Off when the
    store has no facts/ tables or duckdb is missing; an error is reported, never raised."""
    from . import facts as F
    if not set(F.words(question)) & F.NUM_WORDS or os.environ.get("TRACEDB_ASK_FACTS", "1") == "0":
        return None
    try:
        import importlib.util
        if importlib.util.find_spec("duckdb") is None:
            return None
        root = F.sync(store, os.environ.get("TRACEDB_FACTS_PREFIX", "facts/"),
                      ttl=float(os.environ.get("TRACEDB_ASK_FACTS_TTL", 300)), wait=False)["root"]
        return F.numbers(F.Path(root), question)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:300]}


def facts_claims(store, question: str) -> dict | None:
    """The "claims" section: lever cards and measurement rows naming the question's model / chip (tracedb.facts.claims),
    for answers worded unlike any page. Off without pyarrow, without facts/, or with TRACEDB_ASK_FACTS=0."""
    from . import facts as F
    if os.environ.get("TRACEDB_ASK_FACTS", "1") == "0":
        return None
    try:
        root = F.sync(store, os.environ.get("TRACEDB_FACTS_PREFIX", "facts/"),
                      ttl=float(os.environ.get("TRACEDB_ASK_FACTS_TTL", 300)), wait=False)["root"]
        return F.claims(F.Path(root), question, stop=STOP)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:300]}


def page_excerpt(raw):
    """Finish the list item crossing the budget within the single bounded read."""
    prefix = raw[:PAGE_BUDGET]
    offset = end = 0
    indent = None
    blank = False
    for line in raw.splitlines(keepends=True):
        text = line.rstrip(b"\r\n")
        if not text.strip(b" \t"):
            blank = True
        else:
            marker = re.match(rb"(?:\xef\xbb\xbf)?( {0,3})(?:[-*+]|[0-9]{1,9}[.)])[ \t]", text)
            # Nested markers belong to this item. A non-indented line can
            # continue the paragraph lazily until a blank or block boundary.
            if (indent is None or (marker and len(marker[1]) < indent)
                    or (not text.startswith((b" ", b"\t"))
                        and (blank or text.startswith((b"#", b"```", b">")) or offset >= PAGE_BUDGET))):
                if offset >= PAGE_BUDGET:
                    if end > PAGE_BUDGET:
                        prefix = raw[:end]
                    break
                indent = marker.end() - marker.start(1) if marker else None
            if indent is not None:
                end = offset + len(text)
            blank = False
        offset += len(line)
    else:
        # At the read limit even trailing blank lines can hide a caveat.
        if end > PAGE_BUDGET and len(raw) < PAGE_READ:
            prefix = raw
    return prefix.decode("utf8", "replace")


def prefer_complete_page(store, ranked, query, *, fallback=False):
    """Promote a curated page only if its visible excerpt covers every substantial query word."""
    words = {w.lower() for w in query.split() if len(w) >= 3}
    pages = [c for c in ranked[:3] if c.get("readme") and c["id"].startswith(("ops/", "memory/"))]
    if len(words) < 2 or len(pages) < 2 or pages[0] is not ranked[0]:
        return None
    requests = [(c["readme"], 0, PAGE_READ) for c in pages]
    # Each page has a single excerpt. The store clips the returned end
    # offset to EOF, so short pages have a different key from the request.
    data = {path: raw for (path, _, _), raw in
            store.read_many(requests, max_bytes=-1).items()}
    matches = []
    for c in pages:
        text = data[c["readme"]][:PAGE_BUDGET].decode("utf8", "replace")
        if all(re.search(r"(?<![a-z0-9_])" + re.escape(w) + r"(?![a-z0-9_])", text.lower()) for w in words):
            matches.append((c, text))
    if not matches:
        if not fallback:
            return None
        leader = pages[0]
        return {"id": leader["id"], "path": leader["readme"], "text": page_excerpt(data[leader["readme"]])}
    c, text = matches[0]
    if c is not ranked[0]:
        c, text = max(matches, key=lambda pair: len(words.intersection(pair[0]["id"].split("/")[-1].split("-"))))
        ranked.remove(c)
        ranked.insert(0, c)
    return {"id": c["id"], "path": c["readme"], "text": page_excerpt(data[c["readme"]])}


def ask(store, question: str, limit: int = 8, page: bool = True, index_store=None) -> dict:
    from .index import IndexSet
    t0 = time.time()
    timing: dict = {}

    def open_index():  # I/O (catalog freshness, index manifest) overlaps with the ontology load
        # ontology-sync (every 5 min) keeps the catalog current; a question never waits on a compaction's upsert
        store.sync_if_stale(float(os.environ.get("TRACEDB_ASK_SYNC_TTL", 1800)))
        return IndexSet.open(index_store or store, store)

    parts = split_parts(question)
    # Historical decisions can mention state words without requesting a live report.
    decision = len(parts) == 1 and re.fullmatch(
        r"what did (?:we|you) decide (?:about|on) (.+)", question.strip(), re.I)
    if decision:
        parts = [decision.group(1)]
    wants_live = not decision and bool({w.lower() for w in re.findall(r"[A-Za-z]+", question)} & LIVE_WORDS)
    with ThreadPoolExecutor(3) as ex:
        f_ix = ex.submit(open_index)
        f_also = ex.submit(also, question)
        # Only fetch the remote or local snapshot here. Store fallbacks must
        # wait for the catalog sync and search to finish.
        f_live = ex.submit(_live_fetch) if wants_live else None
        num_box: list = []  # own daemon thread: a pool's exit (and atexit) would join a slow numbers leg
        num_t = threading.Thread(target=lambda: num_box.append(facts_numbers(store, question)), daemon=True)
        cl_box: list = []  # its own thread: a slow numbers leg must not starve it
        cl_t = threading.Thread(target=lambda: cl_box.append(facts_claims(store, question)), daemon=True)
        num_t.start()
        cl_t.start()
        onto = _load_onto()
        try:
            ix = f_ix.result()
        except Exception as e:
            ix, timing["search_error"] = None, repr(e)[:200]
        lists, queries = [], []
        for part in parts:
            r, q = _rank(part, onto, ix, limit, timing, ex)
            lists.append(r); queries.append(q)
        extra = f_also.result()
        t = time.time()
        wait = float(os.environ.get("TRACEDB_ASK_FACTS_TIMEOUT", 3))
        num_t.join(wait)
        cl_t.join(max(0.0, wait - (time.time() - t)))
        num = num_box[0] if num_box else {"error": "timeout"}
        claims = cl_box[0] if cl_box else None  # past the wait (a cold build): none this time
        timing["numbers_wait"] = round(time.time() - t, 2)
        if f_live is not None:
            # Report the remaining live wait including any store fallbacks.
            t = time.time()
            try:
                live = live_summary(store, f_live.result())
            except Exception as e:
                live = {"error": f"{type(e).__name__}: {e}"}
            timing["live"] = round(time.time() - t, 2)
    ranked, seen = [], set()
    for i in range(limit):  # interleave the parts' rankings: each ask gets its best answers near the top
        for L in lists:
            if i < len(L) and L[i]["id"] not in seen:
                seen.add(L[i]["id"]); ranked.append(L[i])
    ranked = ranked[:limit]
    q = " | ".join(queries)

    out = {"question": question, "query": q, "hits": ranked, "timing": timing}
    if extra:
        out["also"] = extra
    if num:
        out["numbers"] = num
    if claims:
        out["claims"] = claims
    if ix is not None and ix.skipped:
        timing["index_skipped_gens"] = len(ix.skipped)
    if f_live is not None:
        out["live"] = live
    if page and len(parts) == 1:
        try:
            complete = prefer_complete_page(store, ranked, q, fallback=True)
        except Exception:  # one inaccessible page must not hide the others
            complete = None
        if complete:
            out["page"] = complete
    if page and "page" not in out:
        for c in ranked[:3]:  # inline the best hit that has a page: the answer is usually on it
            if c.get("readme"):
                try:
                    out["page"] = {"id": c["id"], "path": c["readme"],
                                   "text": page_excerpt(store.read(c["readme"], 0, PAGE_READ, max_bytes=-1))}
                except Exception:
                    continue
                break
    out["timing"]["total"] = round(time.time() - t0, 2)
    return out


def _quantities(question):
    return set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?\s*(?:[a-zA-Z]+/s|[kKMGT]i?B|ms|seconds)\b",
                                question))


def measurement_excerpt(question, hits):
    """Find a cited code or result excerpt with the requested quantity and context."""
    quantities = _quantities(question)
    if not quantities:
        return None
    words = set(re.findall(r"\b[a-z]\w{2,}", question.lower()))
    for hit in hits:
        if not hit.get("path", "").startswith(("code/", "results/")):
            continue
        text = re.sub(r"\[(\w+)\]", r"\1", hit.get("snippet", ""))
        lower = text.lower()
        if all(re.search(r"(?<![\w.])" + re.escape(q) + r"\b", text) for q in quantities):
            if len(words.intersection(re.findall(r"\b[a-z]\w{2,}", lower))) >= 3:
                return hit["path"], hit["snippet"]
    return None


def paired_measurements(question, claims):
    """Find two cited measurements differing only in the requested integer setting and outcome."""
    requests = list(re.finditer(r"\b([a-z]\w*)[ =]+(\d+)\s+(?:vs\.?|versus)\s+(\d+)(?![.\w])", question, re.I))
    if len(requests) != 1 or not claims.get("required"):
        return
    request, = requests
    name, left, right = request.groups()
    if left.lstrip("0") == right.lstrip("0"):
        return
    groups = {}
    for row in claims.get("rows", []):
        if row["kind"] != "measure" or not row.get("src"):
            continue
        context, _, result = row["text"].rpartition(" = ")
        outcome = re.fullmatch(r"\d+(?:\.\d+)? (\S+)", result)
        if not outcome or not all(re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", context, re.I)
                                  for t in claims["required"]):
            continue
        for setting in re.finditer(r"\b([a-z]\w*)=(\d+)(?![.\w])", context, re.I):
            key, value = setting.groups()
            if key.lower() != name.lower():
                # Some measurements use a local 'k' after the named method.
                method = context[:setting.start()].rstrip().rpartition(" ")[2]
                if key != "k" or name.lower() not in {"top_k", "num_neighbors", "num_speculative_tokens"}:
                    continue
                if not method or not re.search(
                        r"\b" + re.escape(method) + r"\s+\Z", question[:request.start()], re.I):
                    continue
            signature = (context[:setting.start(2)], context[setting.end():], outcome[1])
            pair = groups.setdefault(signature, {})
            pair.setdefault(value, row)
            if left in pair and right in pair:
                return pair[left], pair[right]


def render(r: dict) -> str:
    L = [f"# ask: {r['question']}   (query: {r['query']}; {r['timing'].get('total')} s)"]
    if r["timing"].get("index_skipped_gens"):
        L.append(f"(full text partial: {r['timing']['index_skipped_gens']} index generations not prefetched here yet)")
    lv = r.get("live")
    if lv:
        L += ["", "## live state (read from the ops host now when reachable, else its published snapshots; see ops/stallwatch)"]
        if "registry" in lv:
            g = lv["registry"]
            L.append(f"active lanes by priority ({g['active']} of {g['total']} governed; {g['source']}, {g['age']}):")
            L += [f"  - {x}" for x in g["lanes"]]
        if "lanes" in lv:
            L.append(f"lanes ({lv['lanes']['source']}, {lv['lanes']['age']}):")
            L += [f"  - {x}" for x in lv["lanes"]["lanes"]]
        if "stallwatch" in lv:
            w = lv["stallwatch"]
            L.append(f"seats by stallwatch action ({w['source']}, {w['age']}):")
            L += [f"  - {a}: {n}  {', '.join(v)}{' ...' if n > len(v) else ''}" for a, (n, v) in w["seats_by_action"].items()]
            if w["failed_units"]:
                L.append("  failed timer units: " + "; ".join(w["failed_units"]))
        if "error" in lv:
            L.append(f"live state unavailable: {lv['error']}")
        if "ec2" in lv:
            L.append(f"EC2 instances ({lv['ec2']['source']}, {lv['ec2']['age']}):")
            L += [f"  - {x}" for x in lv["ec2"]["instances"]]
    evidence = measurement_excerpt(r["question"], r["hits"])
    if evidence:
        path, text = evidence
        L += ["", f"## matching excerpt ({path})", "", text]
    pair = paired_measurements(r["question"], r.get("claims") or {})
    if pair:
        L += ["", "## paired measurements"]
        L += [f"- {row['text']}  ({row['src']})" for row in pair]
    p = r.get("page")
    if p:
        L += ["", f"## best page: {p['id']}   (tracedb get {p['path']})", "", p["text"].rstrip()]
        if len(p["text"].encode()) >= PAGE_BUDGET:
            L.append(f"... ({len(p['text'].encode())} bytes displayed. Use the get command above for the full page.)")
    n = r.get("numbers")
    if n:
        L += ["", "## numbers (facts/measurements; refine: tracedb facts \"<sql>\", tracedb facts --schema)"]
        if "error" in n:
            L.append(f"unavailable: {n['error']}")
        else:
            L += ["\t".join(n["columns"])] + ["\t".join("" if v is None else str(v) for v in row) for row in n["rows"]]
            L.append(f"sql: {n['sql']}")
    c = r.get("claims")
    if c:
        L += ["", f"## claims (facts/ lever cards, measurements, run summaries naming {', '.join(c.get('required', [])) or '?'})"]
        if "error" in c:
            L.append(f"unavailable: {c['error']}")
        else:
            L += [f"- [{x['kind']}] {x['text'][:300]}  ({x['src']})" for x in c["rows"]]
    a = r.get("also")
    if a:
        L += ["", f"## also ({a['cmd']})", a.get("text") or f"unavailable: {a['error']}"]
    L += ["", "## hits"]
    for i, c in enumerate(r["hits"], 1):
        what = c.get("summary") or c.get("snippet") or ""
        what = " ".join(what.split())[:220]
        older = f"  (+{c['older']} older dated copies)" if c.get("older") else ""
        L.append(f"{i}. {c['id']}  [{'+'.join(c['via'])}]{older}  {what}")
        L.append(f"   -> {c['cmd']}")
    if not r["hits"]:
        L.append("nothing found: try other words (a path fragment, a phrase from its output), then `ontolagni find ops search`")
    return "\n".join(L)
