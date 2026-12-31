"""`tracedb ask-serve`: answer `tracedb ask` from one long-lived process.

A cold `tracedb ask` spends most of its time before the search: interpreter + imports (~0.6 s), the ontology pickle
(~2 s, holding the GIL while the index threads wait; rebuilt after every ontology-sync) and opening the store. The
server pays these once and keeps them; `tracedb ask` sends its question over a unix socket and prints the answer.

The client falls back to answering in-process whenever the server is absent, refuses (another store, another
setting) or fails, so the server only ever makes an ask faster. TRACEDB_ASK_SOCK picks the socket (default
~/.cache/tracedb/ask.sock); TRACEDB_ASK_SOCK=0 turns the client off. The server exits after answering once its code
changed on disk, so a supervisor (systemd Restart=always) brings up the new code.
"""
from __future__ import annotations
import json, os, socket, socketserver, sys, threading, time

MAX_REQ = 1 << 20
# settings that change an answer: the client is served only when its values match the server's
KEYS_PREFIX = ("TRACEDB_", "ONTOLAGNI_", "ONTOLOGY_")
KEYS_SKIP = {
    "TRACEDB_ASK_HOST",
    "TRACEDB_ASK_SOCK",
    "TRACEDB_ASK_SOCK_TIMEOUT",
    "TRACEDB_ASK_SERVE_ONTO_S",
    "TRACEDB_ENV_FILE",
    "TRACEDB_INGEST_LOCK",
    "TRACEDB_INGEST_LOCK_WAIT",
    "TRACEDB_STORE",
    "ONTOLOGY_DESTS",
}
KEYS_SKIP_PREFIX = ("TRACEDB_REDACT_",)
CANON_KEYS = ("TRACEDB_OPS_HOST", "TRACEDB_OPS_LANES_DIR")


def sock_path() -> str | None:
    p = os.environ.get("TRACEDB_ASK_SOCK")
    if p == "0":
        return None
    root = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return p or os.path.join(root, "tracedb", "ask.sock")


def _read_env_file() -> dict[str, str]:
    f = os.environ.get("TRACEDB_ENV_FILE") or os.path.expanduser("~/.config/tracedb/env")
    try:
        with open(f, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except (OSError, UnicodeDecodeError):
        return {}
    vals: dict[str, str] = {}
    for line in lines:
        s = line.lstrip().removeprefix("export ").lstrip()
        k, eq, val = s.partition("=")
        if eq:
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] in ("'", '"'):
                val = val[1:-1]
            vals[k] = val
    return vals


def settings() -> dict:
    out = {
        k: v
        for k, v in os.environ.items()
        if k.startswith(KEYS_PREFIX)
        and k not in KEYS_SKIP
        and not k.startswith(KEYS_SKIP_PREFIX)
        and k not in CANON_KEYS
    }
    file_vals = _read_env_file()
    for k in CANON_KEYS:
        v = os.environ.get(k)
        if v is None:
            v = file_vals.get(k)
        v = (v or "").strip()
        if v:
            out[k] = v
    return out


def code_sig() -> tuple:
    """size+mtime of this package's modules and the ontology reader: a change means this process runs old code."""
    files = []
    pkg = os.path.dirname(os.path.abspath(__file__))
    for f in sorted(os.listdir(pkg)):
        if f.endswith(".py"):
            files.append(os.path.join(pkg, f))
    try:
        import ontolagni.query as Q
        files.append(Q.__file__)
    except ImportError:
        pass
    sig = []
    for f in files:
        try:
            s = os.stat(f)
            sig.append((f, s.st_size, s.st_mtime_ns))
        except OSError:
            sig.append((f, None, None))
    return tuple(sig)


def ask_via_server(store: str, text: str, limit: int, page: bool, as_json: bool) -> str | None:
    """The printed answer from a running server, or None (no server, refused, failed): the caller asks in-process."""
    path = sock_path()
    if not path or not os.path.exists(path):
        return None
    req = {"store": store, "text": text, "limit": limit, "page": page, "json": as_json, "settings": settings()}
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            s.connect(path)
            s.settimeout(float(os.environ.get("TRACEDB_ASK_SOCK_TIMEOUT", 120)))
            s.sendall(json.dumps(req).encode() + b"\n")
            s.shutdown(socket.SHUT_WR)
            chunks = []
            while True:
                b = s.recv(1 << 16)
                if not b:
                    break
                chunks.append(b)
        r = json.loads(b"".join(chunks))
    except (OSError, ValueError):
        return None
    out = r.get("out") if isinstance(r, dict) else None
    return out if isinstance(out, str) else None


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        srv = self.server
        try:
            req = json.loads(self.rfile.readline(MAX_REQ))
            reply = srv.answer(req)
        except Exception as e:  # the client asks in-process instead
            reply = {"error": f"{type(e).__name__}: {e}"[:300]}
        try:
            self.wfile.write(json.dumps(reply).encode())
        except OSError:
            pass
        if srv.code_changed():
            threading.Thread(target=srv.shutdown, daemon=True).start()


class AskServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path: str, store_url: str, st, log=sys.stderr, env: dict | None = None):
        self.store_url, self.st, self.log = store_url, st, log
        self.settings, self.sig = (settings() if env is None else env), code_sig()
        self.lock = threading.Lock()  # one ask at a time: the store's catalog and caches are shared
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}"
        if os.path.exists(tmp):
            os.remove(tmp)
        super().__init__(tmp, _Handler)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)  # atomic: a client never sees a missing socket while a new server takes over
        self.ino = os.stat(path).st_ino

    def answer(self, req: dict) -> dict:
        if req.get("store") != self.store_url:
            return {"error": "another store"}
        if req.get("settings") != self.settings:
            diff = sorted(k for k in set(req.get("settings") or {}) | set(self.settings)
                          if (req.get("settings") or {}).get(k) != self.settings.get(k))
            print(f"ask-serve: refused, settings differ: {', '.join(diff)}", file=self.log, flush=True)
            return {"error": "settings differ"}
        from .ask import ask, render
        t = time.time()
        # A stalled query must not hold every client behind it. Refuse
        # before starting work so the existing local fallback runs once.
        if not self.lock.acquire(timeout=2.0):
            print("ask-serve: queue timeout", file=self.log, flush=True)
            return {"error": "busy"}
        try:
            r = ask(self.st, str(req["text"]), int(req.get("limit", 8)), bool(req.get("page", True)))
        finally:
            self.lock.release()
        print(f"ask-serve: {time.time() - t:.2f}s", file=self.log, flush=True)
        return {"out": json.dumps(r) if req.get("json") else render(r)}

    def code_changed(self) -> bool:
        return code_sig() != self.sig

    def server_close(self):
        super().server_close()
        try:  # leave a successor's socket alone
            if os.stat(self.path).st_ino == self.ino:
                os.remove(self.path)
        except OSError:
            pass


def _keep_onto(A, every: float):
    """Reload the ontology soon after ontology-sync rewrites it, so no question waits for the load."""
    while True:
        time.sleep(every)
        try:
            A._load_onto()
        except Exception as e:
            print(f"ask-serve: ontology reload: {type(e).__name__}: {e}"[:300], file=sys.stderr, flush=True)


def serve(store_url: str, path: str | None = None, warm: bool = True) -> int:
    from .store import open_store
    path = path or sock_path()
    if not path:
        print("ask-serve: TRACEDB_ASK_SOCK=0", file=sys.stderr)
        return 1
    env = settings()  # as a client sees them: before the defaults below
    st = open_store(store_url)
    os.environ.setdefault("TRACEDB_SYNC_TTL", "0")
    from . import ask as A, index  # noqa: F401
    if warm:  # pay the first ask's loads before taking questions
        A._load_onto()
        threading.Thread(target=_keep_onto, args=(A, float(os.environ.get("TRACEDB_ASK_SERVE_ONTO_S", 15))),
                         daemon=True).start()
    srv = AskServer(path, store_url, st, env=env)
    print(f"ask-serve: listening on {path}", file=sys.stderr, flush=True)
    try:
        srv.serve_forever(poll_interval=1.0)
    finally:
        srv.server_close()
    return 0
