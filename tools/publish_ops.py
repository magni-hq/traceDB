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
    if red:
        items = [(red.text(p)[0], red.data(b)[0], m) for p, b, m in items]
    mod = put_mask()
    if mod:
        mask = lambda b: mod.mask_bytes(b)[0]
        items = [(mask(p.encode()).decode(), mask(b), m) for p, b, m in items]
    return items


def put_mask():
    """The site's put gate, if TRACEDB_PUT_MASK names one: a Python file with mask_bytes(b) -> (bytes, hits), the same
    mask every other gated put applies, and refuse(items) -> {path: why} for masked pages its leak scan still flags.
    A page published here then holds the same form as the gated puts, so guard() sees no false change.
    Set but not loadable, or missing either function -> exit before any put (fail closed).
    The site marker ~/.config/tracedb/put-mask (a file holding the mask's path; bootstrap never rewrites it) or
    TRACEDB_REQUIRE_PUT_MASK=1 makes the mask required: no mask then exits before any put, so an env file
    rewritten without TRACEDB_PUT_MASK cannot fail open."""
    site = os.path.expanduser("~/.config/tracedb/put-mask")
    f = os.environ.get("TRACEDB_PUT_MASK")
    if not f and os.path.isfile(site):
        with open(site) as h:
            f = h.read().strip()
    if not f:
        if os.environ.get("TRACEDB_REQUIRE_PUT_MASK") == "1" or os.path.exists(site):
            sys.exit("the site requires a put mask (TRACEDB_REQUIRE_PUT_MASK or the site marker) but none is set; nothing put")
        return None
    import importlib.util
    try:
        spec = importlib.util.spec_from_file_location("tracedb_put_mask", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not (callable(mod.mask_bytes) and callable(mod.refuse)):
            raise AttributeError
    except (OSError, AttributeError, ImportError, SyntaxError) as e:
        sys.exit(f"TRACEDB_PUT_MASK set but not loadable ({type(e).__name__}); nothing put")
    return mod


def gate(items):
    """Drop every page the site gate refuses (never put it raw); return (items, refused paths)."""
    mod = put_mask()
    if not mod or not items:
        return items, []
    bad = mod.refuse([(p, b) for p, b, _ in items])
    for p in sorted(bad):
        print(f"{p}: REFUSED by the put gate ({bad[p]}); not put")
    return [i for i in items if i[0] not in bad], sorted(bad)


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


def guard(st, root, items, files):
    """Never overwrite a page someone changed in traceDB from another machine (2026-11-26: a publish from the ops host's
    older local copy reverted ops/pb-team). Per page, against the sha this machine last published (P), the store's
    current sha (R) and the local page (L):  R == L: nothing to do.  R missing or R == P: local edit -> put.
    R changed elsewhere and the local page is unedited (L == P, or no record yet): pull R into the local file.
    Both changed: keep the store's copy, save it next to the local file as .remote, report the conflict."""
    sp = STATE / f"{root}.shas.json"
    last = json.loads(sp.read_text()) if sp.exists() else {}
    keep, conflicts = [], []
    for (path, body, meta), f in zip(items, files):
        e = st.locate(path)
        L, R, P = hashlib.sha256(body).hexdigest(), (e or {}).get("sha"), last.get(path)
        if R == L:
            last[path] = L
        elif R is None or R == P:
            keep.append((path, body, meta))
        elif P is None or L == P:
            f.write_bytes(st.read(path, max_bytes=-1))
            last[path] = R
            print(f"{path}: changed in traceDB elsewhere, pulled into {f}")
        else:
            f.with_name(f.name + ".remote").write_bytes(st.read(path, max_bytes=-1))
            conflicts.append(path)
            print(f"{path}: CONFLICT, changed both here and in traceDB; kept traceDB's copy, merge {f}.remote into {f}")
    return keep, last, sp, conflicts


def sync_catalog(st, incremental):
    if incremental:
        if st.sync_incremental(lock_wait=5).get("behind"):
            sys.exit("catalog busy or compacted, retry next run")
    else:
        st.sync()


def page_descriptions(st, entries):
    """Coalesce full README reads within the store's raw byte budget."""
    desc = {}
    pages = (e for e in entries if e["path"].endswith("/README.md"))
    for path, body in st.read_files(pages):
        d = describe_page(body.decode(errors="replace"))
        desc[path.rsplit("/", 1)[0]] = dict(d, readme=path)
    return desc


def publish_root(root: str, dry_run: bool, incremental=False):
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
    sync_catalog(st, incremental)
    items = store_form(st, items)
    items, last, state_file, conflicts = guard(st, root, items, pages)
    items, refused = gate(items)
    res = st.put(items) if items else {"added": 0}
    print("traceDB put:", json.dumps(res))
    for path, body, _ in items:
        last[path] = hashlib.sha256(body).hexdigest()
    STATE.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(last, indent=1, sort_keys=True))
    ents = st.ls(root + "/", limit=10 ** 7)
    desc = page_descriptions(st, ents)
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
    if conflicts or refused:
        sys.exit(f"{len(conflicts)} conflict(s): {conflicts}; {len(refused)} refused by the put gate")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", choices=[*SOURCES, "all"], default="ops")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--sync-only", action="store_true", help="refresh the catalog before taking the ingest lock")
    mode.add_argument("--incremental", action="store_true", help="defer if the initial catalog check needs a rebuild")
    a = ap.parse_args()
    if not STORE or not DSTS:
        sys.exit("set TRACEDB_STORE and ONTOLOGY_DESTS (. ~/.config/tracedb/env)")
    if a.sync_only:
        from tracedb.store import open_store
        sync_catalog(open_store(STORE), False)
        return
    for root in (SOURCES if a.root == "all" else [a.root]):
        publish_root(root, a.dry_run, a.incremental)


if __name__ == "__main__":
    main()
