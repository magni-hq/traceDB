#!/usr/bin/env python3
"""publish_ops.py -- publish the operations runbook (how this user's machines, credentials and agent teams work) and
the user's Claude memory to traceDB and the ontology, so every session on every machine finds them with
`ontolagni find` / `tracedb ask` without being told.

Sources (private, never in this repo):
  ops     one README.md per topic under $OPS_DIR (default ~/tracedb-work/ops/<topic>/README.md) -> ops/<topic>/README.md
  memory  one <name>.md per memory under $MEMORY_DIR (default ~/tracedb-work/memory/laptop, a copy of the laptop's
          ~/.claude/projects/<home dir>/memory pushed by its memory-push timer) -> memory/<name>/README.md
Each page is redacted, put in the main store and becomes ontology node <root>/<topic> (kind ops|memory) through
ontolagni's overlay protocol (overlays/<root>.jsonl, compare-and-swap on ontology.jsonl, every $ONTOLOGY_DESTS).
The node's summary is the page's first lines (a memory's frontmatter description first); its `text` holds the page
body, which `ontolagni find` indexes at low weight, so a word deep in a page still finds it. Idempotent.

    python publish_ops.py [--root ops|memory|all] [--dry-run]
"""
import argparse, hashlib, json, os, pathlib, re, sys

STORE = os.environ.get("TRACEDB_STORE")
DSTS = (os.environ.get("ONTOLOGY_DESTS") or "").split()
SOURCES = {  # root -> (source dir, glob, keywords added to every node)
    "ops": (pathlib.Path(os.environ.get("OPS_DIR", pathlib.Path.home() / "tracedb-work/ops")), "*/README.md",
            "ops runbook operations setup how to credentials login vault keys push timer team seats orchestrator never ask"),
    "memory": (pathlib.Path(os.environ.get("MEMORY_DIR", pathlib.Path.home() / "tracedb-work/memory/laptop")), "*.md",
               "memory rule user feedback project lane decision what the user said"),
}
TEXT_CAP = 8000  # whole runbook pages: a word in the last row of a table still finds it

REDACT = [(re.compile(p, f), r) for p, f, r in [
    (rb"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S, b"[REDACTED:PRIVATE_KEY]"),
    (rb"\b(AKIA|ASIA)[0-9A-Z]{16}\b", 0, b"[REDACTED:AWS_KEY_ID]"),
    (rb"\bsk-(ant-|proj-|or-v1-)?[A-Za-z0-9_-]{20,}", 0, b"[REDACTED:API_KEY]"),
    (rb"\bgh[pousr]_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{40,}\b", 0, b"[REDACTED:GH_TOKEN]"),
    (rb"\bhf_[A-Za-z0-9]{30,}\b", 0, b"[REDACTED:HF_TOKEN]"),
    # the value must hold a digit: real keys do, resource names (machine-keys/tracedb-agent) usually do not
    (rb"(?i)((?:api[_-]?key|apikey|secret|passwd|password|token)[\"']?\s*[:=]\s*[\"']?)(?=[A-Za-z0-9_\-./+=]*\d)[A-Za-z0-9_\-./+=]{24,}", 0,
     rb"\1[REDACTED:CRED]"),
]]


def redact(b):
    for rx, rep in REDACT:
        b = rx.sub(rep, b)
    return b


def store_form(st, items):
    """items as the store keeps them: Store.put aliases configured terms (the redact module, the leak scanner's word and
    CamelCase forms) in path and body. guard() compares these shas with the store's, so a page whose local copy holds
    the raw form is not a change made elsewhere (it was a CONFLICT on every later local edit)."""
    red = st.redactor()
    if not red:
        return items
    return [(red.text(p)[0], red.data(b)[0], m) for p, b, m in items]


def one_line(s, n):
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def split_front(t: str):
    """'---\nk: v\n---\nbody' -> ({k: v}, body). Pages without frontmatter -> ({}, t)."""
    m = re.match(r"---\n(.*?)\n---\n?", t, re.S)
    if not m:
        return {}, t
    fm = {}
    for l in m.group(1).splitlines():
        k, _, v = l.partition(":")
        if v and not l.startswith(" "):
            fm[k.strip()] = v.strip().strip('"')
    return fm, t[m.end():]


def describe_page(t: str) -> dict:
    fm, body = split_front(t)
    lines = [l.replace("**", "").strip("-* ").strip() for l in body.splitlines() if l.strip() and not l.startswith(("#", "|"))]
    head = ([fm["description"]] if fm.get("description") else []) + lines[:3]
    return {"summary": one_line(" ".join(head), 600), "status": head[:3],
            "text": one_line(" ".join(([fm.get("name", "")] if fm else []) + lines), TEXT_CAP)}


STATE = pathlib.Path(os.environ.get("OPS_PUBLISH_STATE", pathlib.Path.home() / ".local/state/ops-publish"))


def lines_lost(a, b):
    """The lines of page a (bytes) that page b lacks, counted: a line held twice in a and once in b is lost once."""
    from collections import Counter
    return Counter(a.splitlines()) - Counter(b.splitlines())


def aliased(st, b):
    """b in the form the store keeps under its current term list (a page recorded before the list grew holds a raw term)."""
    red = getattr(st, "redactor", lambda: None)()
    return red.data(b)[0] if red else b


def rec(v):
    """A state record -> (sha, body or None). {"sha", "body"} since 2026-12-11; a bare sha before."""
    if isinstance(v, dict):
        return v.get("sha"), (v["body"].encode("utf-8", "surrogateescape") if v.get("body") is not None else None)
    return v, None


def mkrec(sha, body):
    return {"sha": sha, "body": body.decode("utf-8", "surrogateescape")}


def guard(st, root, items, files):
    """Never overwrite a page someone changed in traceDB from another machine (2026-11-26: a publish from the ops host's
    older local copy reverted ops/pb-team). Per page, against what this machine last published (P: its sha, and its
    body B as the store kept it), the store's current sha (R) and the local page (L):  R == L: nothing to do.
    R missing or R == P: local edit -> put.  R changed elsewhere and the local page is unedited (L == P, or no record
    yet): pull R into the local file.  Both changed: put the local page only when the store side removed no line of B
    and the local page holds every line of the store's copy (lines_lost); a store-side scrub is never undone, and a
    record without B never merges.  Otherwise keep the store's copy, save it next to the local file as .remote, report
    the conflict."""
    sp = STATE / f"{root}.shas.json"
    last = json.loads(sp.read_text()) if sp.exists() else {}
    keep, conflicts = [], []
    for (path, body, meta), f in zip(items, files):
        e = st.locate(path)
        L, R = hashlib.sha256(body).hexdigest(), (e or {}).get("sha")
        P, B = rec(last.get(path))
        if R == L:
            last[path] = mkrec(L, body)
            continue
        if R is None or R == P:
            keep.append((path, body, meta))
            continue
        remote = st.read(path, max_bytes=-1)
        if P is None or L == P:
            f.write_bytes(remote)
            last[path] = mkrec(R, remote)
            print(f"{path}: changed in traceDB elsewhere, pulled into {f}")
        elif B is not None and not lines_lost(aliased(st, B), remote) and not lines_lost(remote, body):
            keep.append((path, body, meta))   # the store only added lines, and the local page holds them all
        else:
            f.with_name(f.name + ".remote").write_bytes(remote)
            conflicts.append(path)
            print(f"{path}: CONFLICT, changed both here and in traceDB; kept traceDB's copy, merge {f}.remote into {f}")
    return keep, last, sp, conflicts


def record(st, last, put_items):
    """After a put: remember each page as the store now holds it (sha and body)."""
    for path, body, _ in put_items:
        e = st.locate(path)
        last[path] = mkrec(e["sha"], st.read(path, max_bytes=-1)) if e else mkrec(hashlib.sha256(body).hexdigest(), body)


def write_private(path: pathlib.Path, text: str):
    """Write text to path through a 0600 temp file and an atomic rename: no reader ever sees it wider or half written."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)   # O_CREAT keeps the mode of a file that already exists
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)

def publish_root(root: str, dry_run: bool):
    src, pattern, words = SOURCES[root]
    pages = sorted(p for p in src.glob(pattern) if p.name != "MEMORY.md")  # MEMORY.md is the index, not a memory
    if not pages:
        sys.exit(f"no pages under {src}")
    topic = (lambda p: p.parent.name) if pattern.endswith("README.md") else (lambda p: p.stem)
    items = [(f"{root}/{topic(p)}/README.md", redact(p.read_bytes()), {"project": root, "kind": root}) for p in pages]
    for path, body, _ in items:
        print(f"{path}: {len(body)} B")
    if dry_run:
        return
    from tracedb.store import open_store
    from ontolagni.build import build
    from ontolagni.publish import publish
    st = open_store(STORE)
    st.sync()
    items = store_form(st, items)
    items, last, state_file, conflicts = guard(st, root, items, pages)
    res = st.put(items) if items else {"added": 0}
    print("traceDB put:", json.dumps(res))
    record(st, last, items)
    STATE.mkdir(parents=True, exist_ok=True)
    write_private(state_file, json.dumps(last, indent=1, sort_keys=True))   # it holds page bodies
    ents = st.ls(root + "/", limit=10 ** 7)
    desc = {}
    for e in ents:
        if e["path"].endswith("/README.md"):
            d = describe_page(st.read(e["path"]).decode(errors="replace"))
            desc[e["path"].rsplit("/", 1)[0]] = dict(d, readme=e["path"])
    lines = [json.dumps({"path": e["path"], "sha": e["sha"], "size": e["size"], "meta": e.get("meta") or {}}) for e in ents]
    nodes, _ = build(lines, max_depth=3, store_label=STORE, describe=desc)
    nodes = [n for n in nodes if n["id"].split("/")[0] == root]
    for n in nodes:
        n["project"] = n["campaign"] = n["kind"] = root
        page = desc.get(n["id"], {})
        n["text"] = one_line(" ".join(filter(None, [n.get("text", ""), words, n.get("summary", ""), page.get("text", "")])), TEXT_CAP)
    for dst in DSTS:
        res = publish(dst, overlay=(root, nodes), render_docs=True)
        print(f"overlay {root} -> {dst}: {len(nodes)} nodes, ontology now {res['nodes']} ({res['attempts']} attempts)")
    return conflicts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", choices=[*SOURCES, "all"], default="ops")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not STORE or not DSTS:
        sys.exit("set TRACEDB_STORE and ONTOLOGY_DESTS (. ~/.config/tracedb/env)")
    # A conflict skips its own page only: every other page and root still publishes. Each conflict is logged (a
    # CONFLICT line per page, from guard) and listed in conflicts.json, and the run then exits nonzero.
    conflicts = []
    for root in (SOURCES if a.root == "all" else [a.root]):
        conflicts += publish_root(root, a.dry_run) or []
    if not a.dry_run:
        STATE.mkdir(parents=True, exist_ok=True)
        (STATE / "conflicts.json").write_text(json.dumps(sorted(conflicts), indent=1))
    if conflicts:   # every other page and root is published by now; the nonzero exit fails the unit and alerts
        sys.exit(f"{len(conflicts)} CONFLICT(s) skipped, other pages published: {conflicts}")


if __name__ == "__main__":
    main()
