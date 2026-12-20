"""Profiler traces in the store -> zstd Parquet tables, so "where does the GPU time go" is one DuckDB query.

    python -m tracedb.prof --out DIR [--jobs N] [--prefix traces/] [--exclude P ...] [--store SPEC] [--cache-dir D]

Sources (picked by path pattern, then confirmed by content):
  torch   *trace.json*, *trace*.json.gz, *prof*.json.gz   Chrome/torch profiler JSON (plain or .gz), streamed with ijson when available
  nsys    *.nsys-rep, *nsys*.sqlite     reports are exported to SQLite with `nsys export` (--nsys or $TRACEDB_NSYS)
  csv     *kern*.csv, *cuda_gpu_kern*   nsys kernel summaries, rocprof kernel stats, ncu raw exports, per-step tables
  requests *request*.jsonl, *per_req*   one row per request from serving / benchmark client logs

Tables written to DIR:
  kernels.parquet   one row per (source file, cat, kernel name), aggregated
  requests.parquet  one row per request line that carries at least one latency metric
  sources.parquet   one row per candidate file: status ok | skipped | error, with the reason
    Host-only torch traces retain the longest Trace span in microseconds and counts of timed
    Python and runtime calls. They remain skipped for kernel output.

Units. Kernel times are microseconds. Request latencies are milliseconds: a key ending in _s is seconds, _ms is ms,
_us is microseconds; the bare keys ttft, lat, latency, e2e and elapsed_seconds are seconds. A bare ttft above 1e6 is
an absolute timestamp and becomes first - start. t_start stays in seconds as logged: epoch seconds when > 1e9
(epoch ms are divided by 1000), otherwise a relative or monotonic clock.

Every file is processed once per content hash; other paths with the same content are skipped as duplicates. Per-file
results land in DIR/_parts with a journal, so an interrupted run resumes where it stopped.
When a request log changes, a remaining copy of the old content becomes its own source.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Iterable, Iterator, Optional

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    import ijson  # optional: streams multi-GB JSON with bounded memory
except ImportError:  # pragma: no cover - depends on the environment
    ijson = None

NAME_MAX = 300
MAX_KERNEL_NS = 60 * 10**9  # a longer GPU record (kernel, memcpy, memset) is a capture artifact (in flight at stop,
# clock jump); dropped and counted in sources.rows_dropped. Host-side runtime calls are not capped.
LONG_STR = 200
EXTRA_MAX = 4000

# --------------------------------------------------------------------------------------------- schemas
KERNEL_SCHEMA = pa.schema([
    ("run", pa.string()), ("src", pa.string()), ("src_kind", pa.string()), ("lane", pa.string()),
    ("cat", pa.string()), ("kernel", pa.string()), ("kernel_class", pa.string()),
    ("calls", pa.int64()), ("total_us", pa.float64()), ("mean_us", pa.float64()), ("max_us", pa.float64()),
    ("share", pa.float64()), ("basis", pa.string()),
    ("model", pa.string()), ("chip", pa.string()), ("engine", pa.string()),
])
REQUEST_SCHEMA = pa.schema([
    ("run", pa.string()), ("src", pa.string()), ("lane", pa.string()), ("req_idx", pa.int64()),
    ("ttft_ms", pa.float64()), ("tpot_ms", pa.float64()), ("tpot_src", pa.string()), ("e2e_ms", pa.float64()),
    ("input_tokens", pa.float64()), ("output_tokens", pa.float64()), ("status", pa.string()), ("ok", pa.bool_()),
    ("t_start", pa.float64()), ("model", pa.string()), ("chip", pa.string()), ("engine", pa.string()),
    ("extra", pa.string()),
])
SOURCE_SCHEMA = pa.schema([
    ("path", pa.string()), ("kind", pa.string()), ("status", pa.string()), ("reason", pa.string()),
    ("rows_out", pa.int64()), ("rows_dropped", pa.int64()), ("sha", pa.string()), ("size", pa.int64()),
    ("seconds", pa.float64()),
    ("trace_max_us", pa.float64()), ("python_calls", pa.int64()), ("runtime_calls", pa.int64()),
])

# --------------------------------------------------------------------------------------------- path facts
CANDIDATE_LIKE = ["%trace.json%", "%.nsys-rep", "%nsys%.sqlite", "%requests.jsonl", "%request%.jsonl",
                  "%per_req%", "%kern%.csv", "%cuda_gpu_kern%"]

_CHIP = re.compile(r"(?<![a-wyz])(rtx ?pro ?6000|rtx ?\d{4}|gb200|gb300|b200|b300|h100|h200|a100|a10g|l40s|"
                   r"mi300x|mi325x|mi350x|mi355x|(?<![0-9])(?:5090|4090|3090|3060)(?![0-9]))(?!\d)", re.I)
_ENGINE = re.compile(r"(?<![a-z])(vllm|async_llm|sglang|trtllm|tensorrt[-_]?llm|lmdeploy)", re.I)
_FAMILY = (r"qwen|llama|deepseek|gpt-oss|gemma|phi|glm|mistral|mixtral|kimi|falcon|olmo|minimax|nemotron|granite|"
           r"smollm|sdxl|flux|hunyuan|whisper|kokoro")
_MODEL = re.compile(r"(?<![a-z])((?:%s)[a-z0-9.]*(?:-(?:\d+(?:\.\d+)?[bm]|a\d+(?:\.\d+)?b|instruct|it|chat|base|"
                    r"fp8|fp4|nvfp4|awq|gptq|v\d[a-z0-9.]*|\d+[a-z0-9.]*))*)" % _FAMILY, re.I)


def lane_of(path: str) -> Optional[str]:
    parts = path.split("/")
    if parts[0] == "traces" and len(parts) > 2:
        return parts[1]
    return parts[0] if len(parts) > 1 else None


def chip_of(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    m = _CHIP.search(text)
    if not m:
        return None
    c = re.sub(r"\s", "", m.group(1).lower())
    return "rtx" + c if c.isdigit() else c


def engine_of(text: str) -> Optional[str]:
    m = _ENGINE.search(text)
    if not m:
        return None
    e = m.group(1).lower()
    return {"async_llm": "vllm"}.get(e, "trtllm" if e.startswith("tensorrt") else e)


def model_of(path: str) -> Optional[str]:
    for seg in reversed(path.split("/")[:-1] + [os.path.splitext(path.split("/")[-1])[0]]):
        m = _MODEL.search(seg)
        if m:
            return m.group(1).lower()
    return None


def path_facts(path: str) -> dict:
    return {"run": os.path.dirname(path), "src": path, "lane": lane_of(path),
            "model": model_of(path), "chip": chip_of(path), "engine": engine_of(path)}


def kind_of(path: str) -> str:
    low = path.lower()
    base = low.rsplit("/", 1)[-1]
    if base.endswith(".nsys-rep") or ("nsys" in low and base.endswith(".sqlite")):
        return "nsys"
    if (base.endswith(".csv") and "kern" in low) or "cuda_gpu_kern" in low:
        return "csv"
    if "per_req" in low or (base.endswith(".jsonl") and "request" in low):
        return "requests"
    return "torch"


# --------------------------------------------------------------------------------------------- kernel classes
_CLASSES = [
    ("comm", re.compile(r"nccl|all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|cross_device|custom_ar|deepep|"
                        r"rccl|nvshmem|mscclpp|ar_fusion|allreduce|symmetric_memory", re.I)),
    ("memcpy", re.compile(r"^memcpy|^memset|memcpy[a-z]*to[a-z]*|\bmemset\b", re.I)),
    ("moe", re.compile(r"moe|fused_experts|expert|topk_softmax|grouped_?gemm|group_gemm|routing", re.I)),
    ("norm", re.compile(r"norm(?!al)|rms", re.I)),
    # linear attention / state-space mixers (gated delta net, KDA, mamba, short conv): after norm (a gated GDN rms
    # norm is a norm), before attention/gemm/elementwise so "flash_kda_fwd" or "precopy_mamba_align" stay here
    ("linear_attn", re.compile(r"gated_delta|delta_rule|gdn_|causal_conv1d|mamba|selective_scan|recurrent_kda|kda_|"
                               r"chunk_scan|state_passing", re.I)),
    ("attention", re.compile(r"attn|attention|flash|fmha|\bmha|mla|paged|flashinfer|batchprefill|batchdecode|xqa|"
                             r"reshape_and_cache|concat_and_cache|kv_?cache|gqa_d\d", re.I)),
    ("gemm", re.compile(r"gemm|gemv|matmul|cutlass|cublas|nvjet|xmma|wgmma|bmm|cijk_|hipblaslt|scaled_mm|marlin|"
                        r"machete|deep_gemm|triton_tem_fused_mm|mfma|sm\d+_xmma|ampere_|hopper_|wvsplitk", re.I)),
    ("sampling", re.compile(r"sampl|topk|top_k|top_p|argmax|multinomial|gumbel|penalt|logit", re.I)),
    ("elementwise", re.compile(r"elementwise|vectorized|act_and_mul|silu|gelu|swiglu|activation|copy|fill|cast|"
                               r"convert|reduce_kernel|index|rotary|rope|triton_poi|triton_red|softmax|quant|"
                               r"sigmoid|cvt_", re.I)),
]


def kernel_class(name: str, cat: str = "kernel") -> str:
    if cat == "cuda_runtime":
        return "cuda_runtime"
    if cat in ("memcpy", "memset"):
        return "memcpy"
    for cls, rx in _CLASSES:
        if rx.search(name):
            return cls
    return "other"


def _cat(raw: str) -> Optional[str]:
    c = raw.lower()
    if c == "kernel":
        return "kernel"
    if c in ("gpu_memcpy", "memcpy"):
        return "memcpy"
    if c in ("gpu_memset", "memset"):
        return "memset"
    if c in ("cuda_runtime", "runtime", "cuda_driver", "hip_runtime"):
        return "cuda_runtime"
    return None


class KernelAgg:
    """(cat, name) -> calls, total, max; rows() adds class and share of the file's GPU time."""

    def __init__(self):
        self.d: dict = {}

    def add(self, cat: str, name: str, dur_us: float, calls: int = 1, mx: Optional[float] = None):
        k = (cat, (name or "")[:NAME_MAX])
        r = self.d.get(k)
        mx = dur_us if mx is None else mx
        if r is None:
            self.d[k] = [calls, dur_us, mx]
        else:
            r[0] += calls
            r[1] += dur_us
            if mx is not None and (r[2] is None or mx > r[2]):
                r[2] = mx

    def rows(self, facts: dict, src_kind: str, basis: str = "total") -> list[dict]:
        gpu = sum(v[1] for (c, _), v in self.d.items() if c != "cuda_runtime")
        out = []
        for (cat, name), (calls, tot, mx) in self.d.items():
            out.append({
                "run": facts["run"], "src": facts["src"], "src_kind": src_kind, "lane": facts["lane"],
                "cat": cat, "kernel": name, "kernel_class": kernel_class(name, cat),
                "calls": int(calls), "total_us": float(tot), "mean_us": float(tot) / calls if calls else None,
                "max_us": None if mx is None else float(mx),
                "share": (float(tot) / gpu if gpu > 0 else None) if cat != "cuda_runtime" else None,
                "basis": basis, "model": facts["model"], "chip": facts["chip"], "engine": facts["engine"],
            })
        return out


class Skip(Exception):
    """The file is not a source of this kind (reason in the message); dropped: records discarded before giving up."""

    def __init__(self, reason: str, dropped: int = 0, *, summary=None):
        super().__init__(reason)
        self.dropped = dropped
        self.summary = summary


# --------------------------------------------------------------------------------------------- torch traces
def _open_maybe_gz(path: str):
    with open(path, "rb") as f:
        magic = f.read(2)
    return gzip.open(path, "rb") if magic == b"\x1f\x8b" else open(path, "rb")


def _first_char(fh) -> bytes:
    while True:
        b = fh.read(1)
        if not b:
            return b""
        if not b.isspace():
            return b


def _json_array_after(text: str, key: str):
    m = re.search(r'"%s"\s*:\s*\[' % re.escape(key), text)
    if not m:
        return None
    try:
        return json.JSONDecoder().raw_decode(text, m.end() - 1)[0]
    except ValueError:
        return None


def _torch_events(local: str) -> Iterator[dict]:
    with _open_maybe_gz(local) as fh:
        c = _first_char(fh)
    if c not in (b"{", b"["):
        raise Skip("not JSON")
    prefix = "traceEvents.item" if c == b"{" else "item"
    with _open_maybe_gz(local) as fh:
        if ijson is not None:
            yield from ijson.items(fh, prefix, use_float=True)
            return
        doc = json.load(fh)
    yield from (doc.get("traceEvents", []) if isinstance(doc, dict) else doc)


def _torch_devices(local: str) -> list[str]:
    """Device names from deviceProperties, looked for in the first and (uncompressed only) last 4 MB."""
    chunks = []
    with _open_maybe_gz(local) as fh:
        chunks.append(fh.read(4 << 20).decode("utf-8", "replace"))
    with open(local, "rb") as f:
        if f.read(2) != b"\x1f\x8b":
            f.seek(0, 2)
            n = f.tell()
            if n > 4 << 20:
                f.seek(n - (4 << 20))
                chunks.append(f.read().decode("utf-8", "replace"))
    for t in chunks:
        props = _json_array_after(t, "deviceProperties")
        if props:
            return [p.get("name", "") for p in props if isinstance(p, dict)]
    return []


def parse_torch(local: str, facts: dict) -> tuple[list[dict], dict]:
    agg = KernelAgg()
    n = dropped = 0
    trace_max = None
    python_calls = 0
    try:
        for ev in _torch_events(local):
            n += 1
            if not isinstance(ev, dict) or ev.get("ph") != "X":
                continue
            raw = ev.get("cat")
            dur = ev.get("dur")
            if raw in ("Trace", "python_function"):
                us = _num(dur)
                if us is not None and us >= 0:
                    if raw == "Trace":
                        trace_max = us if trace_max is None else max(trace_max, us)
                    else:
                        python_calls += 1
                continue
            cat = _cat(str(raw))
            if cat is None or not isinstance(dur, (int, float)):
                continue
            if cat == "cuda_runtime" and (_num(dur) is None or dur < 0):
                continue
            if cat != "cuda_runtime" and not 0 <= dur * 1e3 <= MAX_KERNEL_NS:
                dropped += 1
                continue
            agg.add(cat, str(ev.get("name", "")), float(dur))
    except Skip:
        raise
    except Exception as e:  # ijson / json errors: truncated or not a trace
        if not any(c != "cuda_runtime" for c, _ in agg.d):
            raise Skip("unparseable JSON: %s" % type(e).__name__)
        facts = dict(facts, note="truncated after %d events" % n)
    if not any(c != "cuda_runtime" for c, _ in agg.d):
        if dropped:
            raise Skip("all %d GPU records outside 0-60 s" % dropped, dropped)
        if not n:
            raise Skip("no trace events")
        # Only runtime events can remain here. Do not sum nested Python durations.
        raise Skip("no GPU kernel events", summary={
            "trace_max_us": trace_max, "python_calls": python_calls,
            "runtime_calls": sum(v[0] for v in agg.d.values()),
        })
    devs = _torch_devices(local)
    chip = next((c for c in map(chip_of, devs) if c), None)
    if chip:
        facts = dict(facts, chip=chip)
    return agg.rows(facts, "torch"), {"note": facts.get("note"), "dropped": dropped}


# --------------------------------------------------------------------------------------------- nsys
def nsys_export(nsys: str, rep: str, out: str, timeout: int = 1800) -> None:
    r = subprocess.run([nsys, "export", "--type", "sqlite", "--force-overwrite", "true", "--output", out, rep],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if r.returncode != 0 or not os.path.exists(out):
        msg = (r.stderr or r.stdout).decode("utf-8", "replace")
        lines = [ln.strip() for ln in msg.splitlines() if ln.strip() and "%" not in ln[:6]]
        err = next((ln for ln in lines if re.search(r"error|unsupported|version|invalid|corrupt", ln, re.I)),
                   lines[-1] if lines else "exit %d" % r.returncode)
        raise Skip("nsys export failed: " + err[:200])


def _cols(db, table: str) -> list[str]:
    return [r[1] for r in db.execute("PRAGMA table_info(%s)" % table)]


def parse_nsys_sqlite(local: str, facts: dict) -> tuple[list[dict], dict]:
    db = sqlite3.connect("file:%s?mode=ro" % local, uri=True)
    try:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
            raise Skip("no CUDA kernel activity in report")
        kc = _cols(db, "CUPTI_ACTIVITY_KIND_KERNEL")
        name_col = next((c for c in ("demangledName", "shortName", "name") if c in kc), None)
        if name_col is None or "StringIds" not in tables:
            raise Skip("kernel table without a name column")
        agg = KernelAgg()
        ok = "k.end-k.start BETWEEN 0 AND %d" % MAX_KERNEL_NS
        q = ("SELECT substr(s.value,1,%d), count(*), sum(k.end-k.start), max(k.end-k.start) "
             "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.%s WHERE %s GROUP BY 1"
             % (NAME_MAX, name_col, ok))
        capped = [t for t in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET")
                  if t in tables]
        dropped = sum(db.execute("SELECT count(*) FROM %s k WHERE NOT (%s)" % (t, ok)).fetchone()[0] for t in capped)
        for name, calls, tot, mx in db.execute(q):
            agg.add("kernel", name, (tot or 0) / 1e3, calls, (mx or 0) / 1e3)
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            label = "'Memcpy ' || k.copyKind"
            join = ""
            if "ENUM_CUDA_MEMCPY_OPER" in tables:
                label, join = "'Memcpy ' || coalesce(e.label, k.copyKind)", \
                    "LEFT JOIN ENUM_CUDA_MEMCPY_OPER e ON e.id=k.copyKind"
            for name, calls, tot, mx in db.execute(
                    "SELECT %s, count(*), sum(k.end-k.start), max(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_MEMCPY k "
                    "%s WHERE %s GROUP BY 1" % (label, join, ok)):
                agg.add("memcpy", name, (tot or 0) / 1e3, calls, (mx or 0) / 1e3)
        if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
            for calls, tot, mx in db.execute("SELECT count(*), sum(end-start), max(end-start) "
                                             "FROM CUPTI_ACTIVITY_KIND_MEMSET k WHERE %s" % ok):
                if calls:
                    agg.add("memset", "Memset", (tot or 0) / 1e3, calls, (mx or 0) / 1e3)
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables and "nameId" in _cols(db, "CUPTI_ACTIVITY_KIND_RUNTIME"):
            for name, calls, tot, mx in db.execute(
                    "SELECT substr(s.value,1,%d), count(*), sum(r.end-r.start), max(r.end-r.start) "
                    "FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId GROUP BY 1" % NAME_MAX):
                agg.add("cuda_runtime", name, (tot or 0) / 1e3, calls, (mx or 0) / 1e3)
        if not agg.d:
            raise Skip("all %d GPU records outside 0-60 s" % dropped if dropped
                       else "no CUDA kernel activity in report", dropped)
        if "TARGET_INFO_GPU" in tables and "name" in _cols(db, "TARGET_INFO_GPU"):
            chip = next((c for (n,) in db.execute("SELECT DISTINCT name FROM TARGET_INFO_GPU") if (c := chip_of(n))),
                        None)
            if chip:
                facts = dict(facts, chip=chip)
        return agg.rows(facts, "nsys"), {"dropped": dropped}
    except sqlite3.DatabaseError as e:
        raise Skip("unreadable sqlite: %s" % e)
    finally:
        db.close()


# --------------------------------------------------------------------------------------------- csv
def _num(v) -> Optional[float]:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v) if isinstance(v, (int, float)) else float(str(v).strip().replace(",", ""))
    except (ValueError, OverflowError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def _norm_header(h: str) -> str:
    return re.sub(r"[^a-z0-9%]", "", h.lower())


def parse_csv(local: str, facts: dict) -> tuple[list[dict], dict]:
    with open(local, "r", encoding="utf-8", errors="replace", newline="") as f:
        lines = f.read().splitlines()
    start = next((i for i, ln in enumerate(lines[:50]) if "," in ln and not ln.startswith("==")), None)
    if start is None:
        raise Skip("no CSV header")
    rows = list(csv.reader(lines[start:]))
    head = [_norm_header(h) for h in rows[0]]
    idx = {h: i for i, h in enumerate(head)}
    body = rows[1:]
    agg = KernelAgg()
    basis = "total"

    def col(r, k):
        i = idx.get(k)
        return r[i] if i is not None and i < len(r) else None

    if {"totaltimens", "instances", "name"} <= idx.keys():          # nsys cuda_gpu_kern_sum
        for r in body:
            tot, n = _num(col(r, "totaltimens")), _num(col(r, "instances"))
            if tot is None or not n:
                continue
            mx = _num(col(r, "maxns"))
            agg.add("kernel", col(r, "name") or "", tot / 1e3, int(n), None if mx is None else mx / 1e3)
    elif {"totaldurationns", "calls", "name"} <= idx.keys():        # rocprof kernel stats
        for r in body:
            tot, n = _num(col(r, "totaldurationns")), _num(col(r, "calls"))
            if tot is None or not n:
                continue
            mx = _num(col(r, "maxns"))
            agg.add("kernel", col(r, "name") or "", tot / 1e3, int(n), None if mx is None else mx / 1e3)
    elif {"usperstep", "callsperstep", "kernel"} <= idx.keys():     # per-decode-step table
        basis = "per_step"
        for r in body:
            tot, n = _num(col(r, "usperstep")), _num(col(r, "callsperstep"))
            if tot is None or n is None:
                continue
            agg.add("kernel", col(r, "kernel") or "", tot, max(int(round(n)), 1), _num(col(r, "uspercall")))
    elif {"kernelname", "gputimedurationsum"} <= idx.keys():       # ncu raw export, one row per launch
        unit_row = body[0] if body and not _num(col(body[0], "gputimedurationsum")) else None
        unit = (col(unit_row, "gputimedurationsum") or "ns").lower() if unit_row else "ns"
        scale = {"ns": 1e-3, "nsecond": 1e-3, "us": 1.0, "usecond": 1.0, "ms": 1e3, "msecond": 1e3}.get(unit, 1e-3)
        for r in body[1 if unit_row else 0:]:
            d = _num(col(r, "gputimedurationsum"))
            if d is not None:
                agg.add("kernel", col(r, "kernelname") or "", d * scale)
    elif {"kernelname", "beginns", "endns"} <= idx.keys():          # rocprof per-dispatch trace
        for r in body:
            b, e = _num(col(r, "beginns")), _num(col(r, "endns"))
            if b is not None and e is not None:
                agg.add("kernel", col(r, "kernelname") or "", (e - b) / 1e3)
    elif {"kernelid", "us", "kernelname"} <= idx.keys() or {"m", "n", "k"} <= idx.keys():
        raise Skip("GEMM tuning table, not a profile")
    else:
        raise Skip("unknown CSV header: " + ",".join(rows[0][:6])[:120])
    if not agg.d:
        raise Skip("no kernel rows")
    return agg.rows(facts, "csv", basis), {}


# --------------------------------------------------------------------------------------------- requests
_CONSUMED_SIMPLE = {
    "lat_s", "lat_ms", "mean_itl_ms", "ttft_dispatch_ms",
    "ttft_ms", "ttft_s", "ttft_us", "ttft", "tpot_ms", "tpot_s", "itl_ms", "itl_s", "e2e_ms", "e2e_s", "e2e",
    "lat", "latency", "latency_s", "latency_ms", "elapsed_seconds", "elapsed_s", "elapsed_ms",
    "input_tokens", "input_len", "isl", "prompt_tokens", "prompt_len", "output_tokens", "output_len", "osl",
    "out_tokens", "completion_tokens", "len", "tokens", "status", "http_status", "http", "ok", "err", "error",
    "t", "start", "t_send", "started_at", "t0", "t_start", "timestamp", "end", "t_end", "t1", "first",
    "t_first_token",
}
_OK_WORDS = {"ok", "completed", "complete", "success", "succeeded", "done", "full", "true"}
_BAD_WORDS = {"error", "failed", "fail", "timeout", "cancelled", "canceled", "aborted", "false"}


def _get(o: dict, *keys):
    for k in keys:
        if "." in k:
            a, b = k.split(".", 1)
            sub = o.get(a)
            v = _num(sub.get(b)) if isinstance(sub, dict) else None
        else:
            v = _num(o.get(k))
        if v is not None:
            return v
    return None


def _shrink(v):
    if isinstance(v, str) and len(v) > LONG_STR:
        return "<str len=%d>" % len(v)
    if isinstance(v, (dict, list)):
        s = json.dumps(v, default=str)
        if len(s) > LONG_STR * 4:
            return "<%s len=%d>" % (type(v).__name__, len(s))
    return v


# Streaming bodies can fail after HTTP 200. Also repair immutable cached parts.
_REQUEST_FAILURE = r"(?i)^(error|bad):"


def norm_request(o) -> Optional[dict]:
    """One log line -> the request columns, or None when it carries no latency metric (markers, phases)."""
    if not isinstance(o, dict):
        return None
    t_start = _get(o, "t_start", "start", "t_send", "started_at", "t0", "t", "timestamp")
    if t_start is not None and t_start > 1e12:
        t_start /= 1e3
    end = _get(o, "t_end", "end", "t1")
    first = _get(o, "t_first_token", "first")

    ttft = None
    for k, mul in (("ttft_ms", 1.0), ("ttft_s", 1e3), ("ttft_us", 1e-3), ("ttft_dispatch_ms", 1.0)):
        v = _num(o.get(k))
        if v is not None:
            ttft = v * mul
            break
    if ttft is None and (v := _num(o.get("ttft"))) is not None:
        ttft = (v - t_start) * 1e3 if v > 1e6 and t_start is not None else (None if v > 1e6 else v * 1e3)
    if ttft is None and first is not None and t_start is not None:
        ttft = (first - t_start) * 1e3

    e2e = None
    for k, mul in (("e2e_ms", 1.0), ("latency_ms", 1.0), ("elapsed_ms", 1.0), ("lat_ms", 1.0),
                   ("e2e_s", 1e3), ("latency_s", 1e3), ("lat_s", 1e3),
                   ("elapsed_seconds", 1e3), ("elapsed_s", 1e3), ("e2e", 1e3), ("lat", 1e3), ("latency", 1e3)):
        v = _num(o.get(k))
        if v is not None:
            e2e = v * mul
            break
    if e2e is None and end is not None and t_start is not None:
        e2e = (end - t_start) * 1e3

    inp = _get(o, "usage.prompt_tokens", "prompt_tokens", "input_tokens", "input_len", "prompt_len", "isl")
    out = _get(o, "usage.completion_tokens", "completion_tokens", "output_tokens", "output_len", "out_tokens", "len",
               "tokens", "osl")

    tpot, tpot_src = None, None
    for k, mul in (("tpot_ms", 1.0), ("itl_ms", 1.0), ("tpot_s", 1e3), ("itl_s", 1e3), ("mean_itl_ms", 1.0)):
        v = _num(o.get(k))
        if v is not None:
            tpot, tpot_src = v * mul, "logged"
            break
    if tpot is None and e2e is not None and ttft is not None and out is not None and out > 1:
        tpot, tpot_src = (e2e - ttft) / (out - 1), "derived"

    if ttft is None and e2e is None and tpot is None:
        # Only completion envelopes identify wall time as a single request.
        wall = _num(o.get("wall_s"))
        response = o.get("response")
        if wall is None or wall < 0 or not isinstance(response, dict):
            return None
        e2e = _num(wall * 1e3)
        predicted = _get(response, "timings.predicted_ms")
        out = response.get("tokens_predicted")
        inp = response.get("tokens_evaluated")
        if e2e is None or predicted is None or predicted < 0 or out is None:
            return None
        # Counts must be exact in the floating-point output columns.
        for count in (out, inp):
            if count is not None and (type(count) not in (int, float)
                                      or not 0 <= count < 2**53 or int(count) != count):
                return None

    status = next((str(o[k]) for k in ("status", "http_status", "http", "job_state", "outcome")
                   if o.get(k) not in (None, "")), None)
    ok = o.get("ok") if isinstance(o.get("ok"), bool) else None
    if status and re.match(_REQUEST_FAILURE, status.lstrip()):
        ok = False
    if ok is None:
        err = o.get("err", o.get("error"))
        if err not in (None, "", False, "None"):
            ok = False
        else:
            codes = [_num(o.get(k)) for k in ("http_status", "http", "status")]
            words = [str(o.get(k)).lower() for k in ("status", "job_state", "outcome") if isinstance(o.get(k), str)]
            if any(w in _BAD_WORDS for w in words) or any(c is not None and not 200 <= c < 300 for c in codes):
                ok = False
            elif any(w in _OK_WORDS for w in words) or any(c is not None for c in codes):
                ok = True
    if "wall_s" in o and "response" in o:
        # Keep the warmup flag without copying prompts or generated text.
        warmup = o.get("discarded_warmup")
        extra = {"discarded_warmup": warmup} if isinstance(warmup, bool) else {}
    else:
        extra = {k: _shrink(v) for k, v in o.items() if k not in _CONSUMED_SIMPLE and k != "usage"}
        if isinstance(o.get("usage"), dict):
            rest = {k: v for k, v in o["usage"].items() if k not in ("prompt_tokens", "completion_tokens")}
            if rest:
                extra["usage"] = _shrink(rest)
    ex = json.dumps(extra, default=str, separators=(",", ":")) if extra else None
    if ex and len(ex) > EXTRA_MAX:
        ex = json.dumps({"truncated": True, "keys": sorted(extra)[:200]})
    return {"ttft_ms": ttft, "tpot_ms": tpot, "tpot_src": tpot_src, "e2e_ms": e2e, "input_tokens": inp,
            "output_tokens": out, "status": status, "ok": ok, "t_start": t_start, "extra": ex}


def _legacy_request_skip(reason):
    return re.fullmatch(r"no request lines with a latency metric \([0-9]+ lines, [0-9]+ not JSON\)", str(reason)) is not None


def parse_requests(local: str, facts: dict, sink) -> tuple[int, int]:
    """Streams lines into sink(batch); returns (rows_out, rows_dropped)."""
    kept = dropped = bad = 0
    batch = []
    with _open_maybe_gz(local) as fh, io.TextIOWrapper(fh, encoding="utf-8", errors="replace") as text:
        for i, raw in enumerate(text):
            raw = raw.strip()
            if not raw:
                continue
            try:
                o = json.loads(raw)
            except ValueError:
                bad += 1
                dropped += 1
                continue
            r = norm_request(o)
            if r is None:
                dropped += 1
                continue
            r.update(run=facts["run"], src=facts["src"], lane=facts["lane"], req_idx=i, model=facts["model"],
                     chip=facts["chip"], engine=facts["engine"])
            batch.append(r)
            kept += 1
            if len(batch) >= 50000:
                sink(batch)
                batch = []
    if batch:
        sink(batch)
    if kept == 0:
        raise Skip("no request lines with a latency metric (%d lines, %d not JSON)" % (dropped, bad), dropped)
    return kept, dropped


# --------------------------------------------------------------------------------------------- per-file driver
_W: dict = {}


def _init_worker(spec: str, cache_dir: Optional[str], name: Optional[str], tmp: str, parts: str, nsys: Optional[str]):
    from .store import open_store
    _W.update(store=open_store(spec, name=name, cache_dir=cache_dir), tmp=tmp, parts=parts, nsys=nsys)


def _part(parts: str, table: str, sha: str) -> str:
    d = os.path.join(parts, table)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, sha[:32] + ".parquet")


def _write_part(path: str, rows: list[dict], schema: pa.Schema) -> None:
    tmp = path + ".tmp"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), tmp, compression="zstd")
    os.replace(tmp, path)


def process_one(item: tuple) -> dict:
    path, sha, size, kind = item
    st, tmp, parts, nsys = _W["store"], _W["tmp"], _W["parts"], _W["nsys"]
    t0 = time.time()
    res = {"path": path, "kind": kind, "status": "ok", "reason": None, "rows_out": 0, "rows_dropped": 0,
           "sha": sha, "size": size}
    work = tempfile.mkdtemp(prefix="prof-", dir=tmp)
    facts = path_facts(path)
    try:
        base = path.rsplit("/", 1)[-1].lower()
        if kind == "requests" and not (base.endswith(".jsonl") or base.endswith(".jsonl.gz")):
            raise Skip("not a JSONL request log")
        if kind == "torch" and (base.endswith(".jsonl") or base.endswith(".jsonl.gz")):
            raise Skip("JSONL, not a profiler trace")
        if kind == "nsys" and base.endswith(".nsys-rep") and not nsys:
            raise Skip("nsys binary not available")
        if size < 16:
            raise Skip("empty or truncated (%d bytes)" % size)
        local = os.path.join(work, "src" + (".gz" if base.endswith(".gz") else ""))
        st.read_to_file(path, local)
        if kind == "requests":
            out = _part(parts, "requests", sha)
            writer = [None]

            def sink(batch):
                if writer[0] is None:
                    writer[0] = pq.ParquetWriter(out + ".tmp", REQUEST_SCHEMA, compression="zstd")
                writer[0].write_table(pa.Table.from_pylist(batch, schema=REQUEST_SCHEMA))
            try:
                res["rows_out"], res["rows_dropped"] = parse_requests(local, facts, sink)
            finally:
                if writer[0] is not None:
                    writer[0].close()
            if res["rows_out"]:
                os.replace(out + ".tmp", out)
        else:
            if kind == "torch":
                rows, info = parse_torch(local, facts)
                res["reason"] = info.get("note")
                res["rows_dropped"] = info["dropped"]
            elif kind == "csv":
                rows, _ = parse_csv(local, facts)
            elif base.endswith(".nsys-rep"):
                exp = os.path.join(work, "export.sqlite")
                nsys_export(nsys, local, exp)
                os.unlink(local)
                rows, info = parse_nsys_sqlite(exp, facts)
                res["rows_dropped"] = info["dropped"]
            else:
                rows, info = parse_nsys_sqlite(local, facts)
                res["rows_dropped"] = info["dropped"]
            _write_part(_part(parts, "kernels", sha), rows, KERNEL_SCHEMA)
            res["rows_out"] = len(rows)
    except Skip as e:
        if e.summary is not None:
            res.update(e.summary)
        if kind == "requests":
            res["request_aliases"] = True
            res["request_wall"] = True
        res.update(status="skipped", reason=str(e)[:300], rows_dropped=e.dropped)
    except subprocess.TimeoutExpired:
        res.update(status="error", reason="nsys export timed out")
    except Exception as e:  # one bad file never stops the run; it is listed in sources with the error
        res.update(status="error", reason=("%s: %s" % (type(e).__name__, e))[:300])
    finally:
        shutil.rmtree(work, ignore_errors=True)
    res["seconds"] = round(time.time() - t0, 3)
    return res


# --------------------------------------------------------------------------------------------- orchestration
def candidates(db, prefix: str, exclude: Iterable[str]) -> list[tuple[str, str, int]]:
    like = " OR ".join("path LIKE ?" for _ in CANDIDATE_LIKE)
    # Match compressed profiles on the basename only. The directory name
    # "traces/" would otherwise match every gzip JSON object in the store.
    q = ("SELECT path, sha, size, (%s) AS known FROM entries WHERE path LIKE ? "
         "AND (known OR path LIKE '%%.json.gz')") % like
    pat = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    q = q.replace("path LIKE ? AND", "path LIKE ? ESCAPE '\\' AND", 1)
    rows = db.execute(q, CANDIDATE_LIKE + [pat]).fetchall()
    ex = tuple(exclude)
    return sorted((p, s, z) for p, s, z, known in rows
                  if (known or re.search("trace|prof", os.path.basename(p), re.I))
                  and not p.startswith(ex))


def _read_journal(path: str, *, repair=False) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    # Only the writer may repair the unterminated suffix. A retry must
    # start on its own line, without altering any committed prefix bytes.
    with open(path, "r+b" if repair else "rb") as f:
        for ln in f:
            try:
                out.append(json.loads(ln))
            except ValueError:
                if repair and not ln.endswith(b"\n"):
                    f.truncate(f.tell() - len(ln))
                continue
            if repair and not ln.endswith(b"\n"):
                f.write(b"\n")
    return out


def _reclass(t: pa.Table) -> pa.Table:
    """kernel_class recomputed from (kernel, cat): parts written by an older classifier get the current classes."""
    cls = [kernel_class(k, c) for k, c in zip(t["kernel"].to_pylist(), t["cat"].to_pylist())]
    return t.set_column(t.schema.get_field_index("kernel_class"), "kernel_class", pa.array(cls, pa.string()))


def _parts_in(directory):
    if not os.path.isdir(directory):
        return []
    return sorted(os.path.join(directory, f) for f in os.listdir(directory) if f.endswith(".parquet"))


def _concat(parts_dir: str, out: str, schema: pa.Schema, fix=None, extra=(), selected=None) -> int:
    files = sorted(selected) if selected is not None else _parts_in(parts_dir)
    files.extend(extra)
    n = 0
    tmp = out + ".tmp"
    with pq.ParquetWriter(tmp, schema, compression="zstd", compression_level=6) as w:
        buf, rows = [], 0
        for f in files:
            t = pq.read_table(f, schema=schema)
            if schema is REQUEST_SCHEMA:
                status = pc.utf8_ltrim_whitespace(t["status"])
                failed = pc.fill_null(pc.match_substring_regex(status, _REQUEST_FAILURE), False)
                if pc.any(failed).as_py():
                    t = t.set_column(schema.get_field_index("ok"), schema.field("ok"),
                                     pc.if_else(failed, False, t["ok"]))
            # Older builds sometimes indexed a truncated first member alone.
            if fix is _reclass and f not in extra:
                t = t.filter(pa.array([not _SPLIT.fullmatch(src) for src in t["src"].to_pylist()],
                                      type=pa.bool_()))
            buf.append(fix(t) if fix else t)
            rows += t.num_rows
            if rows >= 500000:
                w.write_table(pa.concat_tables(buf))
                n += rows
                buf, rows = [], 0
        if buf:
            w.write_table(pa.concat_tables(buf))
            n += rows
    os.replace(tmp, out)
    return n


def _request_stamp(parts_dir: str, out: str, selected=None) -> str:
    """Identify the exact input and output files in this local, single-writer cache."""
    def identity(path):
        st = os.stat(path)
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    files = selected if selected is not None else _parts_in(parts_dir)
    parts = sorted((os.path.basename(path), identity(path)) for path in files)
    digest = hashlib.sha256(REQUEST_SCHEMA.serialize())
    digest.update(_REQUEST_FAILURE.encode())
    digest.update(json.dumps([parts, identity(out)]).encode())
    return digest.hexdigest()


def _requests(parts_dir: str, out: str, selected=None) -> int:
    """Skip recompression when only kernel traces or skipped inputs changed."""
    os.makedirs(parts_dir, exist_ok=True)
    stamp = out + ".stamp"
    try:
        with open(stamp, encoding="ascii") as f:
            if f.read() == _request_stamp(parts_dir, out, selected):
                return pq.read_metadata(out).num_rows
    except (OSError, ValueError):
        pass  # absent, interrupted or unreadable cache
    count = (_concat(parts_dir, out, REQUEST_SCHEMA) if selected is None else
             _concat(parts_dir, out, REQUEST_SCHEMA, selected=selected))
    with open(stamp + ".tmp", "w", encoding="ascii") as f:
        f.write(_request_stamp(parts_dir, out, selected))
    os.replace(stamp + ".tmp", stamp)
    return count


_SPLIT = re.compile(r"(.+\.trace\.part)([0-9]{2,6})\.json\.gz", re.I)


def _split_profiles(store, manifest, done, parts, tmp, record, limit):
    """Reassemble independently compressed byte ranges before parsing the JSON document."""
    groups = {}
    ordinary = []
    for path, sha, size in manifest:
        m = _SPLIT.fullmatch(path)
        if m:
            groups.setdefault(m[1], []).append((int(m[2]), path, sha, size))
        else:
            ordinary.append((path, sha, size))
    active = []
    current = set()
    # Prefer an existing owner when another copy appears earlier in the catalog.
    owners = {}
    for members in groups.values():
        members.sort()

    def priority(group):
        return done.get(group[0][1], {}).get("status") != "ok"

    for members in sorted(groups.values(), key=priority):
        first = members[0][1]
        paths = {p for _, p, _, _ in members}
        token = hashlib.sha256(json.dumps(members).encode()).hexdigest()
        # Individual compressed ranges may be shared by different profiles.
        # Deduplicate only when the entire ordered sequence matches.
        identity = tuple((i, sha, size) for i, _, sha, size in members)
        if identity in owners:
            current.update(paths)
            for (_, path, sha, size), owner in zip(members, owners[identity]):
                row = dict(path=path, kind="torch", sha=sha, size=size, split=token,
                           status="skipped", reason="duplicate of " + owner[1],
                           rows_out=0, rows_dropped=0, seconds=0.0)
                if done.get(path) != row:
                    record(row)
            continue
        target = _part(parts, "split", token)
        previous = [done.get(p, {}) for _, p, _, _ in members]
        if all(r.get("split") == token for r in previous):
            if previous[0].get("status") == "ok" and os.path.isfile(target):
                active.append(target)
                owners[identity] = members
                current.update(paths)
                continue
            # Bounded passes must progress past unchanged failures. An
            # unrestricted pass retries them, as does a changed part list.
            leader = previous[0]
            if (limit is not None and leader["status"] != "ok"
                    and not str(leader["reason"]).startswith("duplicate of ")):
                owners[identity] = members
                current.update(paths)
                continue
        if limit is not None:
            if limit < len(members):
                continue
            limit -= len(members)
        owners[identity] = members
        # A deferred group contributes no kernels, even if an earlier
        # journal entry recorded success for the same paths.
        current.update(paths)
        start = time.time()
        try:
            if [i for i, *_ in members] != list(range(len(members))):
                raise Skip("missing or repeated trace part")
            with tempfile.TemporaryDirectory(dir=tmp) as work:
                joined = os.path.join(work, "trace.json.gz")
                piece = os.path.join(work, "piece")
                with open(joined, "wb") as out:
                    for _, path, sha, size in members:
                        store.read_to_file(path, piece)
                        digest = hashlib.sha256()
                        with open(piece, "rb") as f:
                            if f.read(2) != b"\x1f\x8b":
                                raise Skip("expected gzip trace part")
                            f.seek(0)
                            for buf in iter(lambda: f.read(shutil.COPY_BUFSIZE), b""):
                                digest.update(buf)
                                out.write(buf)
                        if digest.hexdigest() != sha or os.path.getsize(piece) != size:
                            raise ValueError("trace part changed while reading")
                rows, info = parse_torch(joined, path_facts(first))
                if info["note"]:
                    raise Skip("incomplete split trace")
                _write_part(target, rows, KERNEL_SCHEMA)
            active.append(target)
            status, reason, count, dropped = "ok", None, len(rows), info["dropped"]
        except Skip as exc:
            status, reason, count, dropped = "skipped", str(exc), 0, exc.dropped
        except Exception as exc:
            status, reason, count, dropped = "error", type(exc).__name__, 0, 0
        for _, path, sha, size in members:
            row = dict(path=path, kind="torch", sha=sha, size=size, split=token,
                       status=status, reason=reason, rows_out=count, rows_dropped=dropped,
                       seconds=round(time.time() - start, 3))
            if path != first and status == "ok":
                row.update(status="skipped", reason="part of " + first, rows_out=0, rows_dropped=0)
            if any(done.get(path, {}).get(k) != v for k, v in row.items() if k != "seconds"):
                record(row)
    return ordinary, active, limit, current


def _owns_content(row):
    """Keep read failures for diagnostics, never as the source of a duplicate."""
    if row["status"] == "error":
        return False
    return not (row["status"] == "skipped" and (row.get("reason") or "").startswith("duplicate of"))


def _invalidate_requests(done, ordinary, journal):
    """Forget obsolete owners before reusing their SHA-keyed parts for a different source."""
    live = {path: sha for path, sha, _ in ordinary}
    stale = {path for path, row in done.items() if row["kind"] == "requests"
             and live.get(path, row["sha"] if row["status"] == "error" else None) != row["sha"]}
    # Older bounded passes could journal an alias before processing its owner.
    owners = {("duplicate of " + p, r["sha"]) for p, r in done.items()
              if p not in stale and _owns_content(r)}
    aliases = {p for p, r in done.items() if r["kind"] == "requests" and r["status"] == "skipped"
               and (r.get("reason") or "").startswith("duplicate of ")
               and (r["reason"], r["sha"]) not in owners}
    # Retire links before owners so an interrupted pass can repeat the cleanup.
    # Keep the exact journal prefix for consumers with durable checkpoints.
    with open(journal, "a") as stream:
        for path in sorted(aliases) + sorted(stale - aliases):
            row = done.pop(path)
            stream.write(json.dumps(dict(row, status="retired")) + "\n")


def run(store, out: str, jobs: int = 4, prefix: str = "traces/", exclude: Iterable[str] = (),
        spec: Optional[str] = None, cache_dir: Optional[str] = None, name: Optional[str] = None,
        nsys: Optional[str] = None, limit: Optional[int] = None, log=print) -> dict:
    parts = os.path.join(out, "_parts")
    tmp = os.path.join(out, "_tmp")
    os.makedirs(parts, exist_ok=True)
    os.makedirs(tmp, exist_ok=True)
    journal = os.path.join(parts, "journal.jsonl")
    latest = {r["path"]: r for r in _read_journal(journal, repair=True)}
    done = {p: r for p, r in latest.items() if r["status"] != "retired"}
    def record(r):
        done[r["path"]] = r
        with open(journal, "a") as f:
            f.write(json.dumps(r) + "\n")

    t0 = time.time()
    manifest = candidates(store.db, prefix, exclude)
    ordinary, split_files, limit, current = _split_profiles(store, manifest, done, parts, tmp, record, limit)
    _invalidate_requests(done, ordinary, journal)
    individual = (r for r in done.values() if "split" not in r)
    seen_sha = {r["sha"]: r["path"] for r in individual if _owns_content(r)}
    todo, aliases = [], []
    for path, sha, size in ordinary:
        prior = done.get(path)
        if prior:
            # Retry legacy no-latency skips once, preserving existing duplicate links.
            if (prior["sha"] == sha and prior.get("status") == "skipped"
                    and _legacy_request_skip(prior.get("reason"))
                    and not prior.get("request_wall")):
                todo.append((path, sha, size, "requests"))
            elif (prior["sha"] == sha and prior.get("status") == "skipped"
                  and prior.get("reason") == "no GPU kernel events" and "python_calls" not in prior):
                todo.append((path, sha, size, "torch"))
            continue
        if sha in seen_sha:
            aliases.append((path, sha, size, seen_sha[sha]))
            continue
        seen_sha[sha] = path
        todo.append((path, sha, size, kind_of(path)))
    todo = todo[:limit]
    todo.sort(key=lambda x: -x[2])  # biggest first so one huge file does not finish alone at the end
    log("prof: %d to process, %d already in the journal" % (len(todo), len(done)))

    k = 0
    if jobs <= 1:
        _W.update(store=store, tmp=tmp, parts=parts, nsys=nsys)
        for it in todo:
            record(process_one(it))
            k += 1
            if k % 200 == 0:
                log("prof: %d/%d" % (k, len(todo)))
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(jobs, _init_worker, (spec, cache_dir, name, tmp, parts, nsys)) as pool:
            for r in pool.imap_unordered(process_one, todo, chunksize=1):
                record(r)
                k += 1
                if k % 200 == 0:
                    log("prof: %d/%d (%.0f s)" % (k, len(todo), time.time() - t0))
    # A bounded run may leave an owner for the next pass. Never commit a
    # duplicate link until its owner has a durable journal entry.
    for path, sha, size, owner in aliases:
        entry = done.get(owner)
        if entry and _owns_content(entry):
            record({"path": path, "kind": kind_of(path), "status": "skipped",
                    "reason": "duplicate of " + owner, "rows_out": 0, "rows_dropped": 0,
                    "sha": sha, "size": size, "seconds": 0.0})
    shutil.rmtree(tmp, ignore_errors=True)

    nk = _concat(os.path.join(parts, "kernels"), os.path.join(out, "kernels.parquet"), KERNEL_SCHEMA, _reclass, extra=split_files)
    active = {_part(parts, "requests", r["sha"]) for r in done.values()
              if r["kind"] == "requests" and r["status"] == "ok" and r["rows_out"]}
    nr = _requests(os.path.join(parts, "requests"), os.path.join(out, "requests.parquet"), active)
    src = sorted((r for r in done.values() if not _SPLIT.fullmatch(r["path"]) or r["path"] in current),
                 key=lambda r: r["path"])
    pq.write_table(pa.Table.from_pylist([{f.name: r.get(f.name) for f in SOURCE_SCHEMA} for r in src],
                                        schema=SOURCE_SCHEMA), os.path.join(out, "sources.parquet"),
                   compression="zstd")
    return {"kernels": nk, "requests": nr, "sources": len(src), "seconds": round(time.time() - t0, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tracedb.prof", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--jobs", type=int, default=4, help="worker processes (1 = in-process)")
    ap.add_argument("--prefix", default="traces/", help="store path prefix to scan")
    ap.add_argument("--exclude", action="append", default=[], help="path prefix to leave out (repeatable)")
    ap.add_argument("--store", default=os.environ.get("TRACEDB_STORE"), help="store spec (default $TRACEDB_STORE)")
    ap.add_argument("--cache-dir", default=None,
                    help="catalog + block cache root (default $TRACEDB_CACHE or ~/.cache/tracedb); point it at a "
                         "private copy of the catalog to keep the shared cache untouched")
    ap.add_argument("--name", default=None, help="catalog name inside the cache dir (default derived from the spec)")
    ap.add_argument("--nsys", default=os.environ.get("TRACEDB_NSYS") or shutil.which("nsys"),
                    help="nsys binary used to export .nsys-rep reports (default $TRACEDB_NSYS or nsys on PATH)")
    ap.add_argument("--limit", type=int, default=None, help="process at most N new files (for a trial run)")
    a = ap.parse_args(argv)
    if not a.store:
        ap.error("--store or TRACEDB_STORE is required")
    from .store import open_store
    st = open_store(a.store, name=a.name, cache_dir=a.cache_dir)
    r = run(st, a.out, a.jobs, a.prefix, a.exclude, spec=a.store, cache_dir=a.cache_dir, name=st.name,
            nsys=a.nsys, limit=a.limit, log=lambda m: print(m, file=sys.stderr, flush=True))
    print(json.dumps(r))


if __name__ == "__main__":
    main()
