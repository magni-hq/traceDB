"""Run summaries: one row per run dir under a store prefix, written to Parquet.

A run dir is a directory that directly holds one of MARKERS. Files in its plain subdirectories (raw/, logs/, ...)
belong to it; a nested dir with its own markers is its own run (except FOLD dirs, which merge into the parent).
Each row says which model ran on which chip with which engine, what it measured (metrics, headline), and what limited
it (bottleneck + the one log line that shows it). Everything comes from file contents and paths, defensively: a bad
or truncated file makes a field null, never a crash.

    python -m tracedb.runs --prefix traces/ --exclude traces/old/ --out runs.parquet --jobs 8
"""
import argparse, json, math, os, re, sqlite3, sys, time
from datetime import datetime, timezone
from typing import Iterable, Optional

V = "runs-2"
MARKERS = {"server.log", "serve_cmd.txt", "record.json", "summary.json", "meta.json", "job.txt"}
FOLD = {"raw", "logs", "log", "out", "output", "results"}  # a marker dir by these names is part of its parent run
KERNEL_CACHE = {"kernel.cu", "kernel.cubin"}               # compiled-kernel cache dirs carry a meta.json too
HEAD, TAIL = 64 << 10, 256 << 10                           # log bytes read: first 64 KB + last 256 KB
JSON_CAP = 256 << 10                                       # small-file read cap
BENCH_CAP = 64 << 10                                       # bench-result json: scalars sit at the top
MAX_BENCH = 24
LOG_NAMES = ("server.log", "client.log", "run.log", "console.log", "docker.log", "boot.log", "serve.log",
             "job.log", "steps.log", "log.txt")  # the last three: harness logs that echo the bench result lines
RESULT_JSONL = ("bench.jsonl", "serve.jsonl", "results.jsonl")  # one result object per line, read from the top
SMALL = {"record.json", "summary.json", "meta.json", "job.txt", "serve_cmd.txt", "serve_argv.txt", "launch.cmd",
         "serve.sh", "start.txt", "end.txt", "DONE", "vllm_version.txt", "sglang_version.txt", "version.txt",
         "versions.txt", "env.txt", "env.json", "env_flags.txt", "serve_env.txt", "arm.json", "launch.json",
         "boot.json", "spec.json", "image.txt", "matrix.txt", "workloads.txt", "gpu.txt", "nvidia_smi.txt",
         "amd_smi.txt", "up.txt", "ready.txt", "healthy.txt", "ready_at.txt", "load_s.txt", "boot_s", "config.json",
         "result.json", "results.json", "bench.json", "provenance.json", "served_defaults.json"}
NOT_BENCH = re.compile(r"^(texts|quality|requests|ttfts|humaneval|greedy|vocab|calls|journal|schedule|stats|state|"
                       r"replay|precond|served|env|arm|launch|boot|spec|meta|record|summary|config|result|bench|"
                       r"provenance|request-|.*\.request|.*\.response)", re.I)
BENCH_JSON = re.compile(r"^[A-Za-z]{1,4}\d+[A-Za-z]?(\d+k\d+k)?(_c\d+)?(-?\d+k)?\.json$|^.*_c\d+\.json$")

# chip id -> spellings seen in device strings, job files and dir names (longest match wins)
CHIPS = {
    "h100": ("h100", "h100-sxm", "h100 80gb", "h100-80gb", "h100-sxm5"), "h100-pcie": ("h100 pcie", "h100-pcie"),
    "h200": ("h200",), "b200": ("b200",), "b300": ("b300",), "gb200": ("gb200",), "gh200": ("gh200",),
    "a100": ("a100", "a100-80gb", "a100-sxm4-80gb", "a100 80gb"), "a100-40gb": ("a100-40gb", "a100-sxm4-40gb", "a100 40gb"),
    "a10g": ("a10g",), "l40s": ("l40s",), "l4": ("l4",),
    "rtx-pro-6000": ("rtx pro 6000", "rtxpro6000", "rtx-pro-6000", "pro6000", "rtx6000"),
    "rtx5090": ("5090", "rtx5090", "rtx-5090"), "rtx4090": ("4090", "rtx4090", "rtx-4090"),
    "rtx3090": ("3090", "rtx3090"), "rtx3080": ("3080", "rtx3080"),
    "mi300x": ("mi300x", "mi300"), "mi325x": ("mi325x", "mi325"), "mi350x": ("mi350x", "mi350"),
    "mi355x": ("mi355x", "mi355"), "gb10": ("gb10", "dgx spark"),
    "arc-b390": ("b390", "arc b390"), "arc-140v": ("140v", "arc 140v"), "arc-b580": ("b580",),
}
_CHIP_RE = [(cid, re.compile(r"(?<![a-z0-9])(?:\d{1,2}x-?)?" + re.escape(a).replace(r"\ ", r"[ _-]?")
                             + r"(?:-?x\d{1,2})?(?![a-z0-9])"), len(a)) for cid, al in CHIPS.items() for a in al]
_FAMILY = re.compile(r"(?<![a-z0-9])(qwen|llama|gpt-?oss|deepseek|mistral|mixtral|ministral|gemma|minimax|glm|kimi|phi|"
                     r"olmo|granite|nemotron|smollm|falcon|internlm|baichuan|yi|ernie|hunyuan|seed)[0-9a-z.]*", re.I)
_MTOK = re.compile(r"^(\d[\w.]*|a\d+(\.\d+)?b|instruct|it|chat|base|coder|thinking|moe|vl|r1|v\d[\w.]*|fp8|bf16|fp16|"
                   r"awq|gptq|int4|int8|w4a16|w8a8|mxfp4|nvfp4|fp4|gguf|q\d[\w]*|distill|preview|mini|small|medium|"
                   r"large|nano|turbo|flash|air|scout|maverick|oss|exp|lite|omni)$")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
ISO = re.compile(r"(20\d\d)-(\d\d)-(\d\d)[T _](\d\d):(\d\d):(\d\d)")
VLLM_TS = re.compile(r"(?:INFO|WARNING|ERROR|DEBUG|CRITICAL)\s+(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)")
NUM = re.compile(r'"([A-Za-z_][\w.]*)"\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*[,}\n]')

READY = re.compile(r"Application startup complete|Uvicorn running|The server is fired up|server is listening|"
                   r"HTTP server listening|Started server process|Starting vLLM API server|"
                   r"main: server is listening|ready to roll|Server started|main: model loaded|all slots are idle|"
                   r'"event":\s*"ready"|\] ready\b|\bready=1\b|\bready after \d', re.I)
SERVED = re.compile(r'"(?:POST|GET) /v1/(?:chat/)?completions[^"]*" 200|POST /v1/\S+ HTTP/1\.\d"? 200|'
                    r"Avg generation throughput: [1-9]|gen throughput \(token/s\): [1-9]|"
                    r"Successful requests:\s+[1-9]|Output token throughput|slot release|request: POST /v1/\S+ \S+ 200|"
                    r"SpecDecoding metrics|quality: [1-9]\d*/\d+ correct|TEST COMPLETED SUCCESSFULLY|"
                    r'"(?:successful_requests|num_completed_requests)":\s*[1-9]', re.I)
SERVED_METRIC = re.compile(r"completed\Z|tok_s|throughput|_per_s\Z|per_second\Z")  # > 0: work was served
# a rate of failed work is not served work, and never a headline
NOT_SERVED_METRIC = re.compile(r"(?:^|[._])(?:errs?|errors?|fail(?:s|ed|ures?)?|reject(?:s|ed)?|drop(?:s|ped)?|"
                               r"timeouts?|abort(?:s|ed)?)(?=[._]|$)", re.I)


def not_served(key: str) -> bool:
    """A failed-work rate, judged on the metric name alone (the last part of the key), never on a set or load tag."""
    return bool(NOT_SERVED_METRIC.search(key.rpartition(".")[2]))


def served_metric(key: str) -> bool:
    """A served-work rate: a printable name (no newline or other control character) that names a rate of done work."""
    return key.isprintable() and bool(SERVED_METRIC.search(key)) and not not_served(key)
LOAD_KEYS = ("calls", "connections", "requests", "errors")  # a result load line has one; a health reply has none
OOM = re.compile(r"CUDA out of memory|HIP out of memory|OutOfMemoryError|out of memory|"
                 r"No available memory for the cache blocks|larger than the available KV cache memory|"
                 r"Not enough memory|failed to allocate .{0,40}buffer|"
                 r"insufficient (GPU|device) memory", re.I)
TIMEOUT = re.compile(r"TimeoutError|Timed out|timed out|killed by timeout|timeout after|TIMEOUT\b|"
                     r"exceeded .{0,30}time ?limit|deadline exceeded|ReadTimeout|did not become (ready|healthy)", re.I)
CRASH = re.compile(r"Traceback \(most recent call last\)|\b\w*Error:|RuntimeError|Segmentation fault|core dumped|"
                   r"EngineDeadError|illegal memory access|NCCL error|Received sigquit|Aborted|FATAL|"
                   r"Engine core initialization failed|exited with code [1-9]|Killed\b", re.I)
HARD = re.compile(r"illegal memory access|Segmentation fault|core dumped|NCCL error|CUDA error|HIP error", re.I)
HARD_SERVED = re.compile(r"illegal memory access|Segmentation fault|core dumped|EngineDeadError", re.I)  # fatal even mid-bench
PREEMPT = re.compile(r"preempted|Retract requests|#retracted_req: [1-9]|PreemptionMode|"
                     r"KV cache pool is full", re.I)
ARGS_LINE = re.compile(r"non-default args|server_args=|ServerArgs\(|args=Namespace|--timeout|timeout_keep_alive|"
                       r"\btimeout\s*[=:]\s*\d", re.I)
COMPILE_S = re.compile(r"torch\.compile takes ([\d.]+) ?s in total|Compiling a graph for dynamic shape takes ([\d.]+) s|"
                       r"Graph capturing finished in ([\d.]+) secs|Capture cuda graph end\. Time elapsed: ([\d.]+) ?s|"
                       r"Compil\w+ .{0,40}(?:took|in) ([\d.]+) ?s")
BOOT_S = re.compile(r"init engine \(profile, create kv cache, warmup model\) took (\d+(?:\.\d+)?) s(?:econds)?\b"
                    r"(?: \(compilation: (\d+(?:\.\d+)?) s\))?")


def _longest_boot(server):
    return max(BOOT_S.finditer(server), key=lambda m: float(m[1]), default=None)


# ------------------------------------------------------------------ listing

def list_files(db, prefixes: Iterable[str], exclude: Iterable[str] = ()) -> Iterable[tuple[str, int]]:
    """(path, size) of every catalog entry under the prefixes, skipping excluded prefixes. db: a sqlite connection
    (or the store's) on the catalog; read only."""
    ex = tuple(exclude)
    for pre in prefixes:
        hi = pre[:-1] + chr(ord(pre[-1]) + 1) if pre else "￿"
        for p, s in db.execute("SELECT path,size FROM entries WHERE path>=? AND path<? ORDER BY path", (pre, hi)):
            if not (ex and p.startswith(ex)):
                yield p, s


def find_run_dirs(entries: Iterable[tuple[str, int]]) -> dict[str, dict[str, int]]:
    """{run dir: {path relative to it: size}}. Every file goes to its deepest ancestor run dir."""
    byd: dict[str, dict[str, int]] = {}
    for p, s in entries:
        d, _, f = p.rpartition("/")
        byd.setdefault(d, {})[f] = s
    runs = set()
    for d, fs in byd.items():
        names = set(fs)
        if not names & MARKERS:
            continue
        if names & MARKERS == {"meta.json"} and names & KERNEL_CACHE:
            continue
        runs.add(d)
    for d in sorted(runs, key=lambda x: -x.count("/")):
        par, _, base = d.rpartition("/")
        if base in FOLD and par in runs:
            runs.discard(d)
    out: dict[str, dict[str, int]] = {d: {} for d in runs}
    for d, fs in byd.items():
        a = d
        while a and a not in runs:
            a = a.rpartition("/")[0]
        if not a:
            continue
        rel = d[len(a) + 1:]
        for f, s in fs.items():
            out[a][f"{rel}/{f}" if rel else f] = s
    return out


def plan_reads(files: dict[str, int]) -> list[tuple[str, int, int]]:
    """(relpath, start, end) to read for one run dir: small files whole (capped), logs head + tail, bench jsons' tops."""
    reqs, bench, logs = [], [], []
    for rel, size in files.items():
        name = rel.rpartition("/")[2]
        if size <= 0:
            continue
        if name in SMALL and rel.count("/") <= 1:
            reqs.append((rel, 0, min(size, JSON_CAP if name.endswith(".json") else 64 << 10)))
        elif name in LOG_NAMES and rel.count("/") <= 2:
            logs.append((rel, size))
        elif name.endswith(".json") and rel.count("/") <= 1 and BENCH_JSON.match(name) and not NOT_BENCH.match(name):
            bench.append((rel, size))
        elif re.fullmatch(r"summary\.c\d+\.json", name) and rel.count("/") <= 1:
            bench.append((rel, size))
        elif name in RESULT_JSONL and rel.count("/") <= 1:
            reqs.append((rel, 0, min(size, BENCH_CAP)))
    for rel, size in sorted(bench)[:MAX_BENCH]:
        reqs.append((rel, 0, min(size, BENCH_CAP)))
    logs.sort(key=lambda x: (LOG_NAMES.index(x[0].rpartition("/")[2]), x[0].count("/"), x[0]))
    for rel, size in logs[:4]:
        if size <= HEAD + TAIL:
            reqs.append((rel, 0, size))
        else:
            reqs += [(rel, 0, HEAD), (rel, size - TAIL, size)]
    return reqs


# ------------------------------------------------------------------ helpers

def _txt(b: Optional[bytes]) -> str:
    return ANSI.sub("", b.decode("utf-8", "replace")) if b else ""


def _json(s: str):
    try:
        return json.loads(s)
    except Exception:
        return None


def load_ok(o) -> bool:
    """A result load line that served work: an int ok count > 0, a load key, and no error text."""
    ok = o.get("ok")
    return type(ok) is int and ok > 0 and not o.get("error") and any(k in o for k in LOAD_KEYS)


def log_load_ok(text: str) -> bool:
    """Some log line is a json result load line (after any prefix) that served work."""
    for ln in text.splitlines():
        if '"ok"' in ln:
            o = _json(ln[ln.find("{"):])
            if isinstance(o, dict) and load_ok(o):
                return True
    return False


def _flat(o, pre="", out=None, depth=0) -> dict:
    """Dotted keys -> scalar values of a json object (depth <= 4, short lists of scalars skipped)."""
    out = {} if out is None else out
    if isinstance(o, dict) and depth <= 4:
        for k, v in list(o.items())[:400]:
            if isinstance(v, dict):
                _flat(v, f"{pre}{k}.", out, depth + 1)
            elif not isinstance(v, list):
                out[f"{pre}{k}"] = v
            elif isinstance(v, list) and k in ("argv", "cmd", "launch_argv", "serve_argv", "command") \
                    and all(isinstance(x, (str, int, float)) for x in v):
                out[f"{pre}{k}"] = " ".join(map(str, v))
    return out


def _num(v) -> Optional[float]:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        try:
            n = float(v)
        except OverflowError:  # an int too large for a float is not a number we can file
            return None
    else:
        m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*([kK])?\s*", str(v))
        if not m:
            return None
        n = float(m.group(1)) * (1024 if m.group(2) else 1)
    return n if math.isfinite(n) else None


def _int(v) -> Optional[int]:
    n = _num(v)
    return int(n) if n is not None and n >= 0 and n == int(n) and n < 1e9 else None


def _iso(v) -> Optional[str]:
    """ISO 'YYYY-MM-DDTHH:MM:SSZ' from an ISO-ish string, a bench 'YYYYMMDD-HHMMSS' date or unix seconds."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return datetime.fromtimestamp(v, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if 1.5e9 < v < 2.2e9 else None
    s = str(v)
    m = ISO.search(s)
    if m:
        return "{}-{}-{}T{}:{}:{}Z".format(*m.groups())
    m = re.search(r"(20\d\d)(\d\d)(\d\d)[-T_](\d\d)(\d\d)(\d\d)?", s)
    if m:
        return "{}-{}-{}T{}:{}:{}Z".format(*m.groups()[:5], m.group(6) or "00")
    n = _num(s)
    return _iso(n) if n else None


def chip_of(text) -> Optional[str]:
    """Canonical chip id named in a device string or path, longest spelling first; None if none."""
    if not text:
        return None
    t = str(text).lower().replace("(tm)", "").replace("(r)", "").replace("_", "-")
    best = None
    for cid, rx, n in _CHIP_RE:
        if (best is None or n > best[1]) and rx.search(t):
            best = (cid, n)
    if best and best[0] == "a100" and re.search(r"40 ?gb", t):
        return "a100-40gb"
    return best[0] if best else None


def model_of(v) -> Optional[str]:
    """Model name from a value: HF cache snapshot path -> Org/Name, a local path -> its last part."""
    if not isinstance(v, str):
        return None
    s = v.strip().strip("'\"")
    m = re.search(r"models--([^/]+?)--([^/]+)", s)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    if s.startswith("/") or s.startswith("~"):
        parts = [p for p in s.rstrip("/").split("/") if p and p not in ("snapshots", "main")]
        if len(parts) >= 2 and re.fullmatch(r"[0-9a-f]{40}", parts[-1]):
            parts = parts[:-1]
        s = "/".join(parts[-2:]) if len(parts) >= 2 and parts[-2][:1].isupper() else (parts[-1] if parts else "")
    if len(s) < 3 or s.lower() in ("default", "model", "none", "null", "true", "false") or " " in s:
        return None
    return s


def model_key(model: Optional[str]) -> Optional[str]:
    """One spelling per model for grouping: lowercase, org prefix and path dropped ('Org/Name-FP8' -> 'name-fp8')."""
    if not model:
        return None
    return model.rstrip("/").split("/")[-1].lower() or None


def headline_kind(metric: str) -> str:
    """What the headline number counts, so output tok/s is never compared with in+out tok/s or req/s."""
    if re.search(r"total_token_throughput\Z", metric):
        return "total_tok_s"
    if re.search(r"capacity_rps\Z|request_throughput\Z", metric):
        return "req_s"
    if re.search(r"images_per_s\Z", metric):
        return "images_s"
    if re.search(r"chunks_per_s\Z", metric):
        return "chunks_s"
    if re.search(r"predicted_per_second\Z", metric):
        return "user_tok_s"  # llama.cpp: one request's decode rate, not the server's total
    if re.search(r"(^|[._])(median_decode_tok_s|per_req_decode_tok_s_median|tok_weighted_decode_tok_s|user_tok_s)\Z", metric):
        return "user_tok_s"  # a per-request decode rate (median or token-weighted over requests), not the server's total
    return "out_tok_s"


def model_from_path(path: str) -> Optional[str]:
    """A model family name and its size/variant tokens found in a dir path ('...-qwen3-30b-a3b-fp8-1x-...')."""
    for seg in reversed(path.lower().split("/")):
        m = _FAMILY.search(seg)
        if not m:
            continue
        toks = re.split(r"[-_]", seg[m.start():])
        out = [toks[0]]
        for t in toks[1:]:
            if re.fullmatch(r"\d{1,2}x|\d{8}t?\d*z?|c\d+|r\d+|tp\d+|ep\d+", t) or chip_of(t) or not _MTOK.match(t):
                break
            out.append(t)
        return "-".join(out)
    return None


def _cmd_model(cmd: str) -> Optional[str]:
    for rx in (r"(?:vllm\s+serve|vllm\.entrypoints\.openai\.api_server)\s+(?!-)(\S+)",
               r"--model(?:-path)?[= ]+(\S+)", r"(?:^|\s)-m\s+(\S+)", r"--hf-repo[= ]+(\S+)"):
        m = re.search(rx, cmd)
        if m:
            v = model_of(m.group(1))
            if v:
                return v
    return None


def served_repo(model: Optional[str], cmd_model: Optional[str]) -> Optional[str]:
    """The Hub repo the launch line served wins over a short label a record file gives ('var1', 'gemma', a bare
    'gpt-oss-120b' when the line served an FP4 or another model's repo): only an Org/Name repo replaces, and only a
    name without an org."""
    if cmd_model and re.fullmatch(r"[^/\s]+/[^/\s]+", cmd_model) and not (model and "/" in model):
        return cmd_model
    return model


def _cmd_ngpu(cmd: str) -> Optional[int]:
    tp = re.search(r"(?:--tensor-parallel-size|--tp-size|--tp|-tp)[= ]+(\d+)", cmd)
    dp = re.search(r"(?:--data-parallel-size|--dp-size|--dp|-dp)[= ]+(\d+)", cmd)
    pp = re.search(r"(?:--pipeline-parallel-size|--pp-size|-pp)[= ]+(\d+)", cmd)
    if not (tp or dp or pp):
        return None
    return int(tp.group(1) if tp else 1) * int(dp.group(1) if dp else 1) * int(pp.group(1) if pp else 1)


def _engine_of(text: str) -> Optional[str]:
    t = text.lower()
    for name, rx in (("sglang", r"sglang"), ("vllm", r"\bvllm\b|vllm[ ./:-]|vllm/vllm"),
                     ("llama.cpp", r"llama-server|llama\.cpp|llama-bench"), ("trt-llm", r"trtllm|tensorrt[-_]llm"),
                     ("tgi", r"text-generation-launcher|text-generation-inference"), ("ollama", r"\bollama\b"),
                     ("lmdeploy", r"lmdeploy"), ("atom", r"\batom\b")):
        if re.search(rx, t):
            return name
    return None


def _unit(name: str) -> str:
    n = name.lower()
    for suf, u in (("images_per_s", "images/s"), ("chunks_per_s", "chunks/s"), ("tokens_per_second", "tok/s"),
                   ("predicted_per_second", "tok/s"), ("tok_s", "tok/s"), ("tokens_per_s", "tok/s"),
                   ("throughput", "tok/s"), ("tok_per_s", "tok/s"),
                   ("_rps", "req/s"), ("req_s", "req/s"), ("_ms", "ms"), ("_s", "s"), ("_sec", "s"), ("secs", "s"),
                   ("_pct", "%"), ("_gb", "GB"), ("_gib", "GiB"), ("_usd", "usd"), ("_w", "W"), ("_j", "J")):
        if n.endswith(suf):
            return "req/s" if n.endswith("request_throughput") else u
    if n.endswith(("completed", "failed", "num_prompts", "count", "_n", "steps")):
        return "count"
    return ""


# speech sweep rows; throughput_x is not read: its wall is the slowest single request while the audio sums every
# sequential round, so it scales with the round count and one outlier (2.18 vs 331 at c=1 on one setup)
TTS_SWEEP = (("ttfa_p50", "ms"), ("ttfa_p99", "ms"), ("rtf_p50", ""), ("rtf_p99", ""), ("errors", "count"),
             ("samples", "count"))
HEADLINE = (r"(^|\.)output_throughput\Z", r"out_tok_s\Z", r"agg_out_tok_s\Z", r"goodput_tok_s\Z",
            r"mean_output_throughput_tokens_per_s\Z", r"decode_tok_s(_median)?\Z", r"tok_weighted_decode_tok_s\Z",
            r"user_tok_s\Z", r"tok_s\Z", r"total_token_throughput\Z", r"capacity_rps\Z", r"request_throughput\Z",
            r"log\.gen_throughput_max\Z", r"result_tokens_per_second\Z", r"predicted_per_second\Z",
            r"images_per_s\Z", r"chunks_per_s\Z")


def _year_hint(path: str, texts: Iterable[str]) -> Optional[str]:
    m = re.search(r"(?<!\d)(20[2-3]\d)(\d\d)(\d\d)(?!\d)", path) or re.search(r"(20[2-3]\d)-\d\d-\d\d", path)
    if m:
        return m.group(1)
    for t in texts:
        m = ISO.search(t)
        if m:
            return m.group(1)
    return None


def _log_ts(text: str, year: Optional[str], last: bool) -> Optional[str]:
    lines = text.splitlines()
    for ln in (reversed(lines) if last else lines):
        m = ISO.search(ln[:80])
        if m:
            return "{}-{}-{}T{}:{}:{}Z".format(*m.groups())
        m = VLLM_TS.search(ln[:120])
        if m and year:
            return "{}-{}-{}T{}:{}:{}Z".format(year, *m.groups())
    return None


# ------------------------------------------------------------------ one run

def summarize(run: str, files: dict[str, int], blobs: dict[str, bytes]) -> dict:
    """The summary row of one run dir. files: {relpath: size}; blobs: {relpath: bytes} from plan_reads (a log read in
    two pieces arrives as one blob with b'\\n...\\n' between head and tail)."""
    parts = run.split("/")
    row = {"run": run, "lane": parts[1] if len(parts) > 2 else parts[0]}
    T = {rel: _txt(b) for rel, b in blobs.items()}
    J = {rel: _json(t) for rel, t in T.items() if rel.endswith(".json")}
    base = lambda rel: rel.rpartition("/")[2]
    by = {}
    for rel in sorted(T, key=lambda r: r.count("/")):
        by.setdefault(base(rel), rel)
    t_of = lambda name: T.get(by.get(name, ""), "")
    j_of = lambda name: J.get(by.get(name, ""))
    logs = [(rel, T[rel]) for rel in T if base(rel) in LOG_NAMES]
    server = "\n".join(t for rel, t in logs if base(rel) in ("server.log", "serve.log", "docker.log", "console.log",
                                                             "boot.log", "run.log"))
    alllog = "\n".join(t for _, t in logs)

    # facts from json files, in source precedence order
    flats = []
    for name in ("record.json", "summary.json", "meta.json", "arm.json", "launch.json", "spec.json", "boot.json",
                 "env.json", "config.json", "result.json", "results.json", "provenance.json", "bench.json"):
        o = j_of(name)
        if isinstance(o, dict):
            flats.append((name, _flat(o)))
    bench = [(rel, J.get(rel), T[rel]) for rel in T if rel.endswith(".json") and base(rel) not in SMALL]
    for rel, o, _ in bench:
        if isinstance(o, dict):
            flats.append((rel, {k: v for k, v in _flat(o).items() if not isinstance(v, str) or len(v) < 400}))

    def pick(keys, conv=lambda v: v, skip=(), small_only=False):
        for src, f in flats:
            if small_only and src not in SMALL:
                continue
            for k, v in f.items():
                last = k.rpartition(".")[2].lower()
                if last in keys and not any(s in k.lower() for s in skip):
                    c = conv(v)
                    if c not in (None, ""):
                        return c, src
        return None, None

    # launch command
    cmds = [t_of(n) for n in ("serve_cmd.txt", "serve_argv.txt", "launch.cmd", "serve.sh") if t_of(n)]
    for src, f in flats:
        for k, v in f.items():
            if k.rpartition(".")[2] in ("argv", "cmd", "launch", "launch_argv", "serve_argv", "command", "serve_cmd") \
                    and isinstance(v, str) and len(v) > 8:
                cmds.append(v)
    job = t_of("job.txt")
    cmd = next((c for c in cmds if re.search(r"vllm|sglang|llama-server|serve|--model", c)), cmds[0] if cmds else "")
    jobkv = dict(re.findall(r"(?m)^\s*(?:export\s+)?([A-Z][A-Z0-9_]+)=(.*)$", job))
    jobsp = dict(re.findall(r"(?:^|\s)(run|model|gpu|gpus|chip|env|engine|tp|isl|osl|conc)\s+(\S+)", job))
    m_args = re.search(r"non-default args: (\{.*\})", server)
    vargs = m_args.group(1) if m_args else ""
    sargs = (re.search(r"server_args=ServerArgs\((.*?)\)\s*$", server, re.M) or [None, ""])[1] if "ServerArgs" in server else ""

    # model
    model, _ = pick({"model", "model_id", "model_name", "served_model", "hf_model", "model_path", "checkpoint"},
                    model_of, skip=("tokenizer", "draft", "speculative"))
    model = model or _cmd_model(cmd) or model_of(jobkv.get("MODEL") or jobsp.get("model")) \
        or model_of((re.search(r"'model': '([^']+)'", vargs) or [None, None])[1]) \
        or model_of((re.search(r"model_path='([^']+)'", sargs) or [None, None])[1]) \
        or model_of((re.search(r"LLM engine \(v[^)]*\) with config: model='([^']+)'", server) or [None, None])[1]) \
        or model_of((re.search(r"llama_model_loader: - kv\s+\d+:\s+general\.name\s+str\s+= (.+)", alllog) or [None, None])[1]) \
        or model_from_path(run)
    model = served_repo(model, _cmd_model(cmd))
    row["model"] = model
    row["model_key"] = model_key(model)

    # chip
    chip = None
    for src, f in flats:
        for k, v in f.items():
            if k.rpartition(".")[2].lower() in ("chip", "gpu_name", "gpu", "device", "accelerator", "gpu_type",
                                                "hardware", "device_name", "gpu_model"):
                chip = chip_of(v)
                if chip:
                    break
        if chip:
            break
    chip = chip or chip_of(jobkv.get("GPU") or jobsp.get("gpu") or jobsp.get("chip")) \
        or chip_of(t_of("gpu.txt")) or chip_of(t_of("nvidia_smi.txt")[:4000]) or chip_of(t_of("amd_smi.txt")[:4000]) \
        or chip_of("/".join(parts[1:]))
    row["chip"] = chip

    # n_gpu
    n_gpu, _ = pick({"n_gpu", "n_gpus", "num_gpus", "gpus", "gpu_count", "tensor_parallel_size", "tp", "world_size",
                     "tp_size"}, _int)
    n_gpu = n_gpu or _cmd_ngpu(cmd) or _int(jobsp.get("gpus") or jobsp.get("tp") or jobkv.get("TP") or jobkv.get("NGPU"))
    if not n_gpu and vargs:
        m = re.search(r"'tensor_parallel_size': (\d+)", vargs)
        n_gpu = int(m.group(1)) if m else None
    if not n_gpu and sargs:
        m = re.search(r"\btp_size=(\d+)", sargs)
        n_gpu = int(m.group(1)) if m else None
    if not n_gpu:
        p = run.lower()
        m = re.search(r"(?<![a-z0-9])([1-9])x-?(?=[a-z]{1,3}\d|[-_/]|$)", p) or \
            re.search(r"(?:h100|h200|b200|b300|a100|l40s|mi300x|mi325x|mi350x|mi355x)-?x([1-9])(?![0-9])", p) or \
            re.search(r"(?<![a-z0-9])tp([1-9])(?![0-9])", p)
        n_gpu = int(m.group(1)) if m else None
    if not n_gpu and cmd:
        m = re.search(r"--gpus\s+'?\"?device=([\d,]+)", cmd)
        if m:
            n_gpu = len(m.group(1).split(","))
        elif re.search(r"vllm\s+serve|api_server|sglang\.launch_server|llama-server", cmd):
            n_gpu = 1  # no parallelism flag: these engines default to one GPU
    row["n_gpu"] = n_gpu

    # engine + version
    eng_v, _ = pick({"engine"}, lambda v: _engine_of(str(v)))
    image = t_of("image.txt").strip()
    engine = eng_v or _engine_of(cmd) or _engine_of(image) or _engine_of(jobkv.get("IMAGE", "")) \
        or ("vllm" if re.search(r"\(APIServer pid=|vLLM API server version|\(EngineCore", server) else None) \
        or ("sglang" if re.search(r"sglang|Decode batch\. #running-req", server) else None) \
        or ("llama.cpp" if re.search(r"llama_model_loader|main: server is listening|slot launch_slot_", server) else None) \
        or _engine_of(job)
    row["engine"] = engine
    ver = t_of("vllm_version.txt").strip() or t_of("sglang_version.txt").strip()
    if not ver and engine and t_of("versions.txt"):
        m = re.search(rf"(?mi)^{re.escape(engine.replace('.', ''))}\s*[=: ]\s*v?(\S+)", t_of("versions.txt"))
        ver = m.group(1) if m else ""
    if not ver:
        v, _ = pick({"engine_version", "vllm_version", "sglang_version", "version"}, lambda v: str(v).strip() if v else None)
        ver = v or ""
    if not ver:
        m = re.search(r"vLLM API server version ([\w.+-]+)|vLLM version ([\w.+-]+)|LLM engine \(v(\d[\w.+-]*)\)|█\s+version (\d[\w.+-]*)|"
                      r"sglang(?: version)?[ =:]+v?(\d[\w.+-]+)|"
                      r"\bbuild: (\d+ \(\w+\))|version: (\d[\w.+-]* ?\(build[^)]*\))", alllog + "\n" + t_of("env.txt"))
        ver = next((g for g in m.groups() if g), "") if m else ""
    if not ver:
        m = re.search(r":v?(\d+\.\d+[\w.+-]*)", image or jobkv.get("IMAGE", ""))
        ver = m.group(1) if m else ""
    row["engine_version"] = ver.splitlines()[0].strip()[:60] if ver else None

    # workload: isl / osl / concurrency
    isl, _ = pick({"isl", "input_len", "random_input_len", "input_tokens", "prompt_len", "prompt_tokens", "in_len"}, _int)
    osl, _ = pick({"osl", "output_len", "random_output_len", "output_tokens", "max_tokens", "gen_len", "out_len"}, _int)
    conc, _ = pick({"concurrency", "max_concurrency", "conc", "num_concurrency", "c", "batch_size"}, _int)
    names = [base(rel) for rel in files]
    fm = next((re.search(r"(\d+)k(\d+)k", n) for n in names if re.search(r"\d+k\d+k", n)), None)
    if fm and not isl:
        isl, osl = int(fm.group(1)) * 1024, osl or int(fm.group(2)) * 1024
    mt = re.search(r"(?m)^\s*\w+\s+(\d+)\s+(\d+)\s+\d+\s+(\d+)", t_of("matrix.txt"))
    if mt:
        isl, osl, conc = isl or int(mt.group(1)), osl or int(mt.group(2)), conc or int(mt.group(3))
    concs = sorted({int(m.group(1)) for n in names for m in [re.search(r"_c(\d+)[._]", n)] if m})
    if not conc and concs:
        conc = concs[-1]
    if not isl and m_args is None:
        isl = _int(jobsp.get("isl")) or _int(jobkv.get("ISL"))
    if not osl:
        osl = _int(jobsp.get("osl")) or _int(jobkv.get("OSL"))
    if not conc:
        conc = _int(jobsp.get("conc")) or _int(jobkv.get("CONC")) or _int(jobkv.get("CONCURRENCY"))
    row.update(isl=isl, osl=osl, concurrency=conc)

    # metrics
    metrics: dict = {}

    def put(name, v, unit=None):
        n = _num(v)
        if n is not None and len(metrics) < 200:
            metrics.setdefault(name, {"value": round(n, 6), "unit": unit if unit is not None else _unit(name)})
    rec = j_of("record.json")
    if isinstance(rec, dict) and isinstance(rec.get("metrics"), dict):
        for k, v in rec["metrics"].items():
            put(k, v)
    for name in ("summary.json", "meta.json", "result.json", "results.json", "bench.json", "boot.json"):
        o = j_of(name)
        if isinstance(o, dict):
            for k, v in _flat(o).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and \
                        re.search(r"tok|thr|ttft|tpot|itl|lat|rps|req_s|_ms$|_s$|goodput|capacity|completed|failed|boot|"
                                  r"accept|steps|score|acc", k, re.I) and not re.search(r"(^|\.)args\.|seed|port", k):
                    put(k, v)
    sweep = j_of("bench.json")
    if isinstance(sweep, list):  # speech sweep: one row per concurrency (ttfa in ms, rtf a ratio)
        for s in sweep[:16]:
            c = s.get("concurrency") if isinstance(s, dict) else None
            if not isinstance(c, (int, float)) or isinstance(c, bool) or \
                    not (isinstance(c, int) or math.isfinite(c)) or c != int(c) or c < 1:
                continue  # a row named c{N} must be a whole count of at least 1, so a bad row never takes a good row's name
            for k, unit in TTS_SWEEP:
                put(f"bench.c{int(c)}.{k}", s.get(k), unit)
    for rel, o, txt in bench:
        stem = base(rel).rsplit(".", 1)[0]
        if isinstance(o, dict) and isinstance(o.get("sets"), list):
            for s in o["sets"][:16]:
                if isinstance(s, dict):
                    for k in ("agg_out_tok_s", "tok_weighted_decode_tok_s", "per_req_decode_tok_s_median", "ttft_median_s"):
                        put(f"{stem}.{s.get('set')}.{k}", s.get(k))
            continue
        kv = {k: v for k, v in NUM.findall(txt[:BENCH_CAP])}
        for k in ("output_throughput", "total_token_throughput", "request_throughput", "median_ttft_ms", "p99_ttft_ms",
                  "median_tpot_ms", "p99_tpot_ms", "median_itl_ms", "median_e2el_ms", "completed", "failed",
                  "mean_output_throughput_tokens_per_s", "requests_per_second", "num_completed_requests"):
            if k in kv:
                put(f"{stem}.{k}", kv[k])
    jsonl_ok = False
    idle = set()  # metric keys whose value came from a load line that served nothing (int ok <= 0)
    for rel in sorted(T):
        if base(rel) not in RESULT_JSONL:
            continue
        stem = base(rel).rsplit(".", 1)[0]
        for ln in T[rel].splitlines()[:200]:
            o = _json(ln)
            if not isinstance(o, dict) or o.get("kind") == "call":  # per-call lines: the load line sums them
                continue
            jsonl_ok = jsonl_ok or load_ok(o)
            zero = type(o.get("ok")) is int and o["ok"] <= 0 and any(k in o for k in LOAD_KEYS)
            tag = next((str(o[k]) for k in ("load", "name", "set", "phase") if isinstance(o.get(k), (str, int))), "")
            for k, v in o.items():
                if isinstance(v, (int, float)) and \
                        re.search(r"_per_s$|per_second$|tok_s$|throughput|^ok$|^errors$|^calls$|p\d+_s$|p\d+_ms$", k):
                    key = f"{stem}.{tag}.{k}" if tag else f"{stem}.{k}"
                    filed = key not in metrics
                    put(key, v)
                    if zero and filed and key in metrics:  # idle only when this line filed the value (put keeps the first)
                        idle.add(key)
    done = t_of("DONE")
    dj = _json(done) if done.strip().startswith("{") else None
    if isinstance(dj, dict):
        for k, v in _flat(dj).items():
            put(f"done.{k}", v, "s" if k.endswith("_s") or k == "s" or k.endswith(".s") else "")
    for k, v in re.findall(r"\b(rc|measured_steps|boot_s|bench_s)=(\S+)", done):
        put(f"done.{k}", v, "s" if k.endswith("_s") else "")
    put("load_s", t_of("load_s.txt").strip(), "s")
    put("boot_s", t_of("boot_s").strip(), "s")
    gen = [float(x) for x in re.findall(r"gen throughput \(token/s\): ([\d.]+)", alllog)] + \
          [float(x) for x in re.findall(r"Avg generation throughput: ([\d.]+) tokens/s", alllog)]
    if gen:
        put("log.gen_throughput_max", max(gen), "tok/s")
    comp = {}  # per kind, max over workers (every TP rank logs its own compile time)
    for m in COMPILE_S.finditer(server):
        i = next(i for i, g in enumerate(m.groups()) if g)
        comp[i] = max(comp.get(i, 0.0), float(m.group(i + 1)))
    # Keep the compilation total paired with the slowest engine. Phase logs
    # (including graph capture) are a fallback, never added to that total.
    boot = _longest_boot(server)
    if boot:
        put("log.boot_s", boot[1], "s")
    if boot and boot[2] is not None:
        put("log.compile_s", boot[2], "s")
    elif comp:
        put("log.compile_s", sum(comp.values()), "s")
    row["metrics"] = json.dumps(metrics, sort_keys=True)

    head = None
    for rx in HEADLINE:
        cand = [(k, m) for k, m in metrics.items() if re.search(rx, k) and m["value"] > 0 and
                not re.search(r"ttft|tpot|itl|lat|baseline|stock|ref|delta", k)]
        cand = [(k, m) for k, m in cand if k.isprintable() and not not_served(k) and k not in idle]
        if cand:
            head = max(cand, key=lambda km: km[1]["value"])
            break
    row["headline_metric"], row["headline_value"], row["headline_unit"] = \
        (head[0], head[1]["value"], head[1]["unit"] or "tok/s") if head else (None, None, None)
    row["headline_kind"] = headline_kind(head[0]) if head else None

    # levers + config
    levers = {}
    for k in ("lever", "levers", "arm", "variant", "role", "label", "name", "recipe", "mode"):
        v, _ = pick({k}, lambda v: v if isinstance(v, (str, int, float)) and str(v) else None,
                    skip=("model", "args.", "sets"))
        if v is not None:
            levers[k] = v
    flags = re.findall(r"(--[a-z][\w-]*)(?:[= ](?!--)(\S+))?", cmd)
    keep = [f"{f}={v}" if v else f for f, v in flags if f not in ("--port", "--host", "--model", "--model-path",
                                                                   "--served-model-name", "--api-key", "--download-dir")]
    if keep:
        levers["flags"] = keep[:60]
    env = {}
    for name in ("env_flags.txt", "serve_env.txt", "env.txt"):
        env.update(dict(re.findall(r"(?m)^\s*(?:export\s+)?([A-Z][A-Z0-9_]*)=(.{0,200})$", t_of(name))))
    for src, f in flats:
        for k, v in f.items():
            if re.search(r"(^|\.)env\.([A-Z][A-Z0-9_]+)$", k) and isinstance(v, (str, int, float)):
                env.setdefault(k.rpartition(".")[2], str(v)[:200])
    env = {k: v for k, v in env.items() if re.match(r"(VLLM|SGLANG|SGL|NCCL|CUDA|HIP|ROCM|AITER|TORCH|PYTORCH|"
                                                     r"LLAMA|GGML|OMP|NVTE|TRTLLM|FLASHINFER|ATOM|HSA|RCCL)_", k)
           and not re.search(r"KEY|TOKEN|SECRET|PASS", k)}
    if env:
        levers["env"] = env
    row["levers"] = json.dumps(levers, sort_keys=True, default=str)
    config = {"serve_cmd": cmd[:4000] or None, "env": env or None, "job": job[:2000] or None,
              "image": image[:200] or None, "concurrencies": concs or None}
    row["config"] = json.dumps({k: v for k, v in config.items() if v}, sort_keys=True)

    # time span
    texts = [t for t in T.values()][:8]
    year = _year_hint(run, texts)
    ts, _ = pick({"t", "ts", "start", "started", "t0", "started_utc", "start_utc", "utc", "t_start", "time", "date",
                  "timestamp", "created"}, _iso, skip=("args.",), small_only=True)
    t_start = _iso(t_of("start.txt")) or _iso(t_of("up.txt")) or ts or _iso(t_of("ATTEMPT_START.txt")) \
        or _log_ts(server or alllog, year, False) or pick({"date", "timestamp"}, _iso)[0]
    te, _ = pick({"end", "ended", "finished", "t1", "finished_utc", "end_utc", "t_end"}, _iso)
    up_lines = re.findall(ISO.pattern, t_of("up.txt"))
    t_end = _iso(t_of("end.txt")) or te or _log_ts(server or alllog, year, True) \
        or ("{}-{}-{}T{}:{}:{}Z".format(*up_lines[-1]) if len(up_lines) > 1 else None) \
        or (_iso(done) if ISO.search(done) else None)
    if t_start and t_end and t_end < t_start:
        t_end = None
    row["t_start"], row["t_end"] = t_start, t_end

    # bottleneck + status
    served = bool(SERVED.search(alllog)) or bool(head) or jsonl_ok or log_load_ok(alllog) or any(
        m["value"] > 0 for k, m in metrics.items()
        if served_metric(k) and k not in idle)
    rc = re.search(r"\brc[=:]\s*(-?\d+)", done)
    if rc and rc.group(1) != "0" and not head:
        served = False
    ready = bool(READY.search(server)) or served
    serverlog = any(base(rel) in ("server.log", "serve.log", "boot.log", "docker.log") for rel, _ in logs)
    bott, ev = classify(alllog, server, served, ready, metrics, has_log=serverlog)
    row["bottleneck"], row["bottleneck_evidence"] = bott, ev
    if served:
        row["status"] = "partial" if bott in ("oom", "crash", "timeout") else "ok"
    elif bott in ("oom", "crash", "boot_fail", "timeout") or (rc and rc.group(1) != "0"):
        row["status"] = "failed"
    else:
        row["status"] = "partial"
    row["files"] = len(files)
    row["v"] = V
    row["run_json"] = json.dumps(row, sort_keys=True, default=str)
    return row


def _line(text: str, m) -> str:
    a = text.rfind("\n", 0, m.start()) + 1
    b = text.find("\n", m.end())
    return text[a:b if b >= 0 else len(text)].strip()[:300]


SHUTDOWN = re.compile(r"\[shutdown\]|shutdown triggered|received signal=SIG|Received signal \d+|"
                      r"Shutting down|Stopping server|Terminated", re.I)


def _last(rx, text: str, skip_args=True):
    hit = None
    for m in rx.finditer(text):
        ln = _line(text, m)
        if skip_args and ARGS_LINE.search(ln) and not re.search(r"Error|Timed out", ln):
            continue
        hit = (m, ln)
    return hit


def classify(alllog: str, server: str, served: bool, ready: bool, metrics: dict, has_log: bool) -> tuple[str, Optional[str]]:
    """(bottleneck class, the log line that shows it)."""
    tail = alllog[-(TAIL * 2):]
    stop = SHUTDOWN.search(tail)
    if stop and served:  # errors raised while a finished run is being torn down are not its bottleneck
        tail = tail[:stop.start()]
    oom = _last(OOM, tail)
    if oom and not re.search(r"gpu_memory_utilization|--gpu-memory|mem_fraction|out of memory errors?\s*[:=]\s*0|"
                             r"mlock|warning", oom[1], re.I):
        return "oom", oom[1]
    if not served:
        to = _last(TIMEOUT, tail)
        hard = _last(HARD, tail)
        cr = hard or _last(CRASH, tail)
        if has_log and not ready:  # the server never came up: its last error says why
            if cr:
                return "boot_fail", cr[1]
            if to:
                return "timeout", to[1]
            return "boot_fail", next((x.strip()[:300] for x in reversed(server.splitlines()) if x.strip()), None)
        if to and not hard:
            return "timeout", to[1]
        if cr:
            return "crash", cr[1]
    else:
        hard = _last(HARD_SERVED, tail)
        if hard:
            return "crash", hard[1]
    pre = list(PREEMPT.finditer(alllog))
    if len(pre) >= 20:
        return "kv_preempt", f"{len(pre)} preemption lines; last: " + _line(alllog, pre[-1])[:250]
    comp = (metrics.get("log.compile_s") or {}).get("value")
    boot = max([(metrics.get(k) or {}).get("value") or 0 for k in ("log.boot_s", "boot_s", "done.boot_s")])
    if comp and comp >= 60 and (comp >= 0.5 * boot if boot else comp >= 120):
        m = _longest_boot(server)
        if not m or m[2] is None:
            m = COMPILE_S.search(server)
        return "compile", (f"compile {comp:.0f}s of boot {boot:.0f}s; " if boot else f"compile {comp:.0f}s; ") + \
            (_line(server, m)[:220] if m else "")
    return "none_found", None


# ------------------------------------------------------------------ many runs

def _read(st, run: str, reqs: list) -> dict:
    """{relpath: bytes} for one run's requests; head + tail of one file joined. Unreadable files are skipped."""
    full = [(f"{run}/{rel}", a, b) for rel, a, b in reqs]
    try:
        got = st.read_many(full, max_bytes=-1)
    except Exception:
        got = {}
        for r in full:
            try:
                got.update(st.read_many([r], max_bytes=-1))
            except Exception:
                pass
    out: dict = {}
    for (p, a, b) in full:
        v = got.get((p, a, b))
        if v is None:
            continue
        rel = p[len(run) + 1:]
        out[rel] = out[rel] + b"\n...\n" + v if rel in out else v
    return out


def summarize_runs(st, runs: dict[str, dict[str, int]]) -> list[dict]:
    """Rows for {run dir: files}, reading through the store. Never raises for one bad run: it gets a minimal row."""
    rows = []
    for run, files in runs.items():
        try:
            rows.append(summarize(run, files, _read(st, run, plan_reads(files))))
        except Exception as ex:  # a summarizer bug on one odd run must not lose the other rows
            parts = run.split("/")
            r = {"run": run, "lane": parts[1] if len(parts) > 2 else parts[0], "status": "partial",
                 "bottleneck": "none_found", "bottleneck_evidence": f"summarizer error: {type(ex).__name__}: {ex}"[:300],
                 "files": len(files), "v": V}
            r["run_json"] = json.dumps(r, sort_keys=True)
            rows.append(r)
    return rows


COLUMNS = [("run", "string"), ("lane", "string"), ("t_start", "string"), ("t_end", "string"), ("model", "string"),
           ("model_key", "string"), ("chip", "string"), ("n_gpu", "int64"), ("engine", "string"), ("engine_version", "string"),
           ("isl", "int64"), ("osl", "int64"), ("concurrency", "int64"), ("levers", "string"), ("config", "string"),
           ("metrics", "string"), ("headline_metric", "string"), ("headline_value", "float64"),
           ("headline_unit", "string"), ("headline_kind", "string"), ("status", "string"), ("bottleneck", "string"),
           ("bottleneck_evidence", "string"), ("files", "int64"), ("run_json", "string"), ("v", "string")]


def write_parquet(rows: list[dict], out: str) -> str:
    """Write rows to out (atomic rename) with the fixed column set."""
    import pyarrow as pa, pyarrow.parquet as pq
    schema = pa.schema([(n, getattr(pa, t)()) for n, t in COLUMNS])
    cols = {n: [r.get(n) for r in rows] for n, _ in COLUMNS}
    tbl = pa.table(cols, schema=schema)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    pq.write_table(tbl, tmp, compression="zstd")
    os.replace(tmp, out)
    return out


_W = {}


def _worker(spec_and_chunk):
    spec, chunk = spec_and_chunk
    if "st" not in _W:
        from .store import open_store
        _W["st"] = open_store(spec, workers=16)
    return summarize_runs(_W["st"], chunk)


def build(st, prefixes, exclude=(), jobs=1, spec=None, chunk=64, log=None) -> list[dict]:
    """Find every run dir under prefixes and summarize it. jobs > 1 needs spec (each process opens its own store)."""
    runs = find_run_dirs(list_files(st.db, prefixes, exclude))
    items = sorted(runs.items())
    if log:
        log(f"{len(items)} run dirs")
    if jobs <= 1 or not spec:
        return summarize_runs(st, dict(items))
    from concurrent.futures import ProcessPoolExecutor
    chunks = [(spec, dict(items[i:i + chunk])) for i in range(0, len(items), chunk)]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=min(jobs, 8)) as ex:
        for i, part in enumerate(ex.map(_worker, chunks)):
            rows += part
            if log and (i + 1) % 20 == 0:
                log(f"{len(rows)}/{len(items)} rows, {time.time() - t0:.0f}s")
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tracedb runs", description="one summary row per run dir -> Parquet")
    ap.add_argument("--store", default=os.environ.get("TRACEDB_STORE"))
    ap.add_argument("--prefix", action="append", required=True, help="store prefix to scan (repeatable)")
    ap.add_argument("--exclude", action="append", default=[], help="prefix to skip (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4, help="processes (at most 8)")
    a = ap.parse_args(argv)
    if not a.store:
        ap.error("--store or $TRACEDB_STORE required")
    from .store import open_store
    st = open_store(a.store, workers=16)
    t0 = time.time()
    rows = build(st, a.prefix, a.exclude, jobs=min(max(a.jobs, 1), 8), spec=a.store,
                 log=lambda m: print(m, file=sys.stderr, flush=True))
    write_parquet(rows, a.out)
    print(json.dumps({"rows": len(rows), "out": a.out, "seconds": round(time.time() - t0, 1), "v": V}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
