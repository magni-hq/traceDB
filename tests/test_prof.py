import hashlib
from pathlib import Path
import gzip
import json
import os
import sqlite3

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tracedb import prof
from tracedb.backend import LocalBackend
from tracedb.store import Store

TORCH = {
    "traceEvents": [
        {"ph": "X", "cat": "kernel", "name": "ampere_bf16_s16816gemm_128x128", "ts": 0, "dur": 30.0},
        {"ph": "X", "cat": "kernel", "name": "ampere_bf16_s16816gemm_128x128", "ts": 40, "dur": 10.0},
        {"ph": "X", "cat": "kernel", "name": "flash_fwd_kernel", "ts": 60, "dur": 40.0},
        {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pageable -> Device)", "ts": 70, "dur": 20.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 0, "dur": 5.0},
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "ts": 0, "dur": 99.0},
        {"ph": "i", "cat": "kernel", "name": "marker", "ts": 1},
    ],
    "deviceProperties": [{"id": 0, "name": "NVIDIA H100 80GB HBM3"}],
}

KERN_SUM = ('"Time (%)","Total Time (ns)","Instances","Avg (ns)","Med (ns)","Min (ns)","Max (ns)","StdDev (ns)","Name"\n'
            '60.0,6000,3,2000,2000,1000,3000,10,"ncclDevKernel_AllReduce_Sum_bf16_RING_LL"\n'
            '40.0,4000,2,2000,2000,1500,2500,10,"rms_norm_kernel"\n')
PER_STEP = ("class,us_per_step,calls_per_step,us_per_call,pct_busy,kernel\n"
            "gemm,120.5,4,30.1,50,nvjet_tst_128x64\n"
            "attention,80,2,40,30,paged_attention_v2\n")
TUNING = "gfx,cu_num,M,N,K,kernelId,splitK,us,kernelName\ngfx942,304,1,2,3,4,0,5.5,k\n"
REQS = "\n".join(json.dumps(o) for o in [
    {"i": 0, "isl": 100, "osl": 11, "t_send": 1765400000.0, "ttft_s": 0.05, "e2e_s": 0.55, "ok": True},
    {"phase": "warmup", "t": 1765400000.0},
    {"start": 10.0, "ttft": 0.2, "lat": 1.2, "isl": 50, "osl": 6, "err": "boom"},
    {"request_id": "r", "started_at": 1765400001.5, "http_status": 200, "status": "completed",
     "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}, "elapsed_seconds": 2.0},
    "not json {",
]) + "\nnot json {\n"


def fake_nsys_sqlite(path):
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, deviceId INT, demangledName INT,
                                                 shortName INT, mangledName INT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, bytes INT, copyKind INT);
        CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id INT, name TEXT, label TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INT, end INT, nameId INT);
        CREATE TABLE TARGET_INFO_GPU (id INT, name TEXT);
        INSERT INTO StringIds VALUES (1, 'void fused_moe_kernel<bf16>(int)'), (2, 'fused_moe_kernel'),
                                     (3, 'cudaLaunchKernel'), (4, 'void silu_and_mul_kernel(float)');
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 3000, 0, 1, 2, 2), (5000, 6000, 0, 1, 2, 2),
                                                      (7000, 8000, 0, 4, 4, 4), (9000, 90000000009000, 0, 4, 4, 4);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (0, 1000, 64, 1);
        INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (1, 'CUDA_MEMCPY_KIND_HTOD', 'Host-to-Device');
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (0, 500, 3);
        INSERT INTO TARGET_INFO_GPU VALUES (0, 'NVIDIA B200');
    """)
    db.commit()
    db.close()
    with open(path, "rb") as f:
        return f.read()


@pytest.fixture
def store(tmp_path):
    st = Store(LocalBackend(str(tmp_path / "backend")), cache_dir=str(tmp_path / "cache"), name="t")
    nsys_bytes = fake_nsys_sqlite(str(tmp_path / "n.sqlite"))
    torch_bytes = json.dumps(TORCH).encode()
    st.put([
        ("traces/laneA/qwen3-8b-h100-vllm/trace.json", torch_bytes, None),
        ("traces/laneA/qwen3-8b-h100-vllm/copy/trace.json", torch_bytes, None),  # same content: duplicate
        ("traces/laneA/gz/rank0.trace.json.gz", gzip.compress(json.dumps(TORCH["traceEvents"]).encode()), None),
        ("traces/laneB/llama-3.1-70b-sglang/cuda_gpu_kern_sum.csv", KERN_SUM.encode(), None),
        ("traces/laneB/run/kern_per_step.csv", PER_STEP.encode(), None),
        ("traces/laneB/run/kern_tuned.csv", TUNING.encode(), None),
        ("traces/laneC/deepseek-v3-b200/out/nsys-1.sqlite", nsys_bytes, None),
        ("traces/laneD/bench/requests.jsonl", REQS.encode(), None),
        ("traces/laneD/bench/per_req_summary.json", b'{"mean": 1}', None),
        ("traces/laneD/bench/markers_requests.jsonl", b'{"phase": "start"}\n', None),
        ("traces/cold/x/trace.json", torch_bytes + b" ", None),
        ("other/trace.json", torch_bytes + b"  ", None),
    ])
    return st


def test_end_to_end(store, tmp_path):
    out = str(tmp_path / "out")
    r = prof.run(store, out, jobs=1, exclude=["traces/cold/"], log=lambda m: None)
    src = {row["path"]: row for row in pq.read_table(os.path.join(out, "sources.parquet")).to_pylist()}
    assert not any(p.startswith("traces/cold/") or p.startswith("other/") for p in src)
    st = {p: (row["status"], row["reason"]) for p, row in src.items()}
    # the first path in sort order is canonical; the other copy is skipped
    assert st["traces/laneA/qwen3-8b-h100-vllm/copy/trace.json"] == ("ok", None)
    assert st["traces/laneA/qwen3-8b-h100-vllm/trace.json"] == (
        "skipped", "duplicate of traces/laneA/qwen3-8b-h100-vllm/copy/trace.json")
    assert st["traces/laneB/run/kern_tuned.csv"] == ("skipped", "GEMM tuning table, not a profile")
    assert st["traces/laneD/bench/per_req_summary.json"] == ("skipped", "not a JSONL request log")
    assert st["traces/laneD/bench/markers_requests.jsonl"][0] == "skipped"
    assert src["traces/laneD/bench/markers_requests.jsonl"]["rows_dropped"] == 1
    for p in ("traces/laneA/gz/rank0.trace.json.gz", "traces/laneB/llama-3.1-70b-sglang/cuda_gpu_kern_sum.csv",
              "traces/laneB/run/kern_per_step.csv", "traces/laneC/deepseek-v3-b200/out/nsys-1.sqlite",
              "traces/laneD/bench/requests.jsonl"):
        assert st[p][0] == "ok", (p, st[p])
    assert r["sources"] == len(src) == 10

    import duckdb
    k = duckdb.connect()
    kp = os.path.join(out, "kernels.parquet")
    rows = k.execute(f"SELECT src, kernel, kernel_class, cat, calls, total_us, share, chip, model, engine, lane, basis "
                     f"FROM '{kp}' ORDER BY src, kernel").fetchall()
    torch = [x for x in rows if x[0] == "traces/laneA/qwen3-8b-h100-vllm/copy/trace.json"]
    assert {x[1]: (x[2], x[4], x[5]) for x in torch} == {
        "ampere_bf16_s16816gemm_128x128": ("gemm", 2, 40.0),
        "flash_fwd_kernel": ("attention", 1, 40.0),
        "Memcpy HtoD (Pageable -> Device)": ("memcpy", 1, 20.0),
        "cudaLaunchKernel": ("cuda_runtime", 1, 5.0),
    }
    t = torch[0]
    assert (t[7], t[8], t[9], t[10]) == ("h100", "qwen3-8b", "vllm", "laneA")
    assert sum(x[6] for x in torch if x[6] is not None) == pytest.approx(1.0)
    assert [x[6] for x in torch if x[3] == "cuda_runtime"] == [None]

    nsys = {x[1]: x for x in rows if x[0].endswith("nsys-1.sqlite")}
    assert nsys["void fused_moe_kernel<bf16>(int)"][2:6] == ("moe", "kernel", 2, 4.0)
    assert nsys["void silu_and_mul_kernel(float)"][2] == "elementwise"
    assert nsys["Memcpy Host-to-Device"][2:6] == ("memcpy", "memcpy", 1, 1.0)
    assert nsys["cudaLaunchKernel"][2] == "cuda_runtime"
    assert nsys["cudaLaunchKernel"][7:9] == ("b200", "deepseek-v3")

    csvs = {x[1]: x for x in rows if x[0].endswith(".csv")}
    assert csvs["ncclDevKernel_AllReduce_Sum_bf16_RING_LL"][2:7] == ("comm", "kernel", 3, 6.0, 0.6)
    assert csvs["rms_norm_kernel"][2] == "norm"
    assert csvs["nvjet_tst_128x64"][2:6] == ("gemm", "kernel", 4, 120.5)
    assert csvs["nvjet_tst_128x64"][11] == "per_step"
    assert csvs["paged_attention_v2"][2] == "attention"

    rp = os.path.join(out, "requests.parquet")
    req = k.execute(f"SELECT req_idx, ttft_ms, e2e_ms, tpot_ms, tpot_src, input_tokens, output_tokens, ok, status, "
                    f"t_start, extra FROM '{rp}' ORDER BY req_idx").fetchall()
    assert len(req) == 3
    a, b, c = req
    assert a[1:8] == (pytest.approx(50.0), pytest.approx(550.0), pytest.approx(50.0), "derived", 100, 11, True)
    assert json.loads(a[10]) == {"i": 0}
    assert b[1:8] == (pytest.approx(200.0), pytest.approx(1200.0), pytest.approx(200.0), "derived", 50, 6, False)
    assert b[9] == 10.0
    assert (c[2], c[5], c[6], c[7], c[8], c[9]) == (2000.0, 7, 3, True, "completed", 1765400001.5)
    assert json.loads(c[10]) == {"request_id": "r", "usage": {"total_tokens": 10}}
    assert src["traces/laneD/bench/requests.jsonl"]["rows_dropped"] == 3
    assert src["traces/laneC/deepseek-v3-b200/out/nsys-1.sqlite"]["rows_dropped"] == 1  # 90 000 s kernel record


def test_resume_skips_journaled_request_cache(store, tmp_path):
    out = str(tmp_path / "out")
    prof.run(store, out, jobs=1, exclude=["traces/cold/"], limit=2, log=lambda m: None)
    first = len(pq.read_table(os.path.join(out, "sources.parquet")))
    msgs = []
    r = prof.run(store, out, jobs=1, exclude=["traces/cold/"], log=msgs.append)
    assert first < r["sources"] == 10
    assert r["requests"] == pq.read_metadata(tmp_path / "out" / "requests.parquet").num_rows > 1
    assert "already in the journal" in msgs[0]
    request_file = tmp_path / "out" / "requests.parquet"
    # A metadata read may advance atime without rewriting the cache.
    def cache_identity():
        st = request_file.stat()
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    previous = cache_identity()
    again = []
    prof.run(store, out, jobs=1, exclude=["traces/cold/"], log=again.append)
    assert again[0].startswith("prof: 0 to process")
    assert cache_identity() == previous


def test_rerun_relabels_parts_from_an_older_classifier(store, tmp_path):
    out = str(tmp_path / "out")
    prof.run(store, out, jobs=1, exclude=["traces/cold/"], log=lambda m: None)
    pd = os.path.join(out, "_parts", "kernels")
    for f in os.listdir(pd):
        t = pq.read_table(os.path.join(pd, f))
        t = t.set_column(t.schema.get_field_index("kernel_class"), "kernel_class", pa.array(["stale"] * t.num_rows))
        pq.write_table(t, os.path.join(pd, f))
    msgs = []
    prof.run(store, out, jobs=1, exclude=["traces/cold/"], log=msgs.append)
    assert msgs[0].startswith("prof: 0 to process")
    rows = pq.read_table(os.path.join(out, "kernels.parquet")).to_pylist()
    assert rows and all(r["kernel_class"] == prof.kernel_class(r["kernel"], r["cat"]) for r in rows)
    assert {r["kernel_class"] for r in rows} >= {"gemm", "attention"}


def test_nsys_rep_without_binary_is_skipped(tmp_path):
    st = Store(LocalBackend(str(tmp_path / "b")), cache_dir=str(tmp_path / "c"), name="t")
    st.put([("traces/l/r/profile.nsys-rep", b"x" * 64, None)])
    out = str(tmp_path / "o")
    prof.run(st, out, jobs=1, nsys=None, log=lambda m: None)
    row = pq.read_table(os.path.join(out, "sources.parquet")).to_pylist()[0]
    assert (row["kind"], row["status"], row["reason"]) == ("nsys", "skipped", "nsys binary not available")


def test_host_spans_skip_contract():
    assert prof.Skip("empty").summary is None
    assert prof.Skip("empty").dropped == 0
    assert prof.Skip(reason="range", dropped=7).dropped == 7
    with pytest.raises(TypeError):
        prof.Skip("invalid", 0, {})


def test_host_spans(tmp_path):
    st = Store(LocalBackend(str(tmp_path / "b")), cache_dir=str(tmp_path / "c"), name="t")
    events = [{"ph": "X", "cat": cat, "dur": duration} for cat, duration in (
        ("Trace", 0), ("Trace", 1.5), ("Trace", 86.75), ("Trace", 10), ("Trace", -100),
        ("python_function", 3), ("python_function", 0), ("python_function", None),
        ("python_function", -1), ("python_function", True), ("python_function", "nan"),
        ("cuda_runtime", 4), ("cuda_runtime", 2), ("cuda_driver", 3), ("cpu_op", 12))]
    events.extend({"ph": "X", "cat": "cuda_runtime", "name": "launch", "dur": d}
                  for d in (0, 3, -1, False, True))
    events.append({"ph": "i", "cat": "Trace", "dur": 1000})
    out = tmp_path / "out"
    try:
        st.put([("traces/a/trace.json.gz", gzip.compress(json.dumps(events).encode()), None),
                ("traces/b/trace.json", json.dumps({"traceEvents": []}).encode(), None),
                ("traces/c/trace.json", json.dumps(TORCH).encode(), None),
                ("traces/d/trace.json", json.dumps(events[4:6]).encode(), None),
                ("traces/e/trace.json", json.dumps(events[:1]).encode(), None)])
        prof.run(st, str(out), jobs=1)
        table = pq.read_table(out / "sources.parquet")
        assert table.schema.field("python_calls").type == pa.int64()
        assert table.schema.field("runtime_calls").type == pa.int64()
        assert table.schema.field("trace_max_us").type == pa.float64()
        a, b, c, d, e = table.to_pylist()
        assert (a["status"], a["reason"], a["rows_out"]) == ("skipped", "no GPU kernel events", 0)
        assert (a["trace_max_us"], a["python_calls"], a["runtime_calls"]) == (86.75, 2, 5)
        assert b["reason"] == "no trace events"
        assert c["status"] == "ok"
        assert {r["src"] for r in pq.read_table(out / "kernels.parquet").to_pylist()} == {c["path"]}
        for r in (b, c):
            assert (r["trace_max_us"], r["python_calls"], r["runtime_calls"]) == (None, None, None)
        assert (d["trace_max_us"], d["python_calls"], d["runtime_calls"]) == (None, 1, 0)
        assert (e["trace_max_us"], e["python_calls"], e["runtime_calls"]) == (0, 0, 0)
    finally:
        st.close()


def test_host_spans_huge_duration_preserves_kernel(tmp_path, monkeypatch):
    monkeypatch.setattr(prof, "ijson", None)
    p = tmp_path / "trace.json"
    events = [{"ph": "X", "cat": cat, "dur": 10**400}
              for cat in ("Trace", "python_function", "cuda_runtime")]
    events.append({"ph": "X", "cat": "kernel", "name": "matrix", "dur": 7})
    p.write_text(json.dumps(events))
    rows, info = prof.parse_torch(str(p), prof.path_facts("traces/l/r/trace.json"))
    assert [(r["kernel"], r["calls"], r["total_us"]) for r in rows] == [("matrix", 1, 7.)]
    assert info == {"note": None, "dropped": 0}
    assert prof._num(10**400) is None
    assert prof._num("1,024.5") == 1024.5
    assert prof._num("invalid") is None


def test_host_spans_negative_gpu_duration_still_counts_as_dropped(tmp_path):
    p = tmp_path / "trace.json"
    p.write_text(json.dumps([{"ph": "X", "cat": cat, "dur": dur, "name": "sample"}
                             for cat, dur in (("kernel", -2), ("cuda_runtime", -1), ("kernel", 6))]))
    rows, info = prof.parse_torch(str(p), prof.path_facts("traces/l/r/trace.json"))
    assert info == {"note": None, "dropped": 1}
    assert [(r["cat"], r["calls"], r["total_us"]) for r in rows] == [("kernel", 1, 6.)]


def test_host_spans_incomplete_runtime_stream(monkeypatch):
    def events(local):
        yield {"ph": "X", "cat": "Trace", "dur": 20}
        yield {"ph": "X", "cat": "cuda_runtime", "dur": 1}
        raise ValueError("incomplete JSON")

    monkeypatch.setattr(prof, "_torch_events", events)
    with pytest.raises(prof.Skip, match="unparseable JSON: ValueError") as caught:
        prof.parse_torch("unused", {})
    assert caught.value.summary is None


def test_host_spans_backfill_once(tmp_path):
    st = Store(LocalBackend(str(tmp_path / "b")), cache_dir=str(tmp_path / "c"), name="t")
    out = tmp_path / "out"
    journal = out / "_parts" / "journal.jsonl"
    journal.parent.mkdir(parents=True)
    try:
        st.put([(f"traces/{i}/trace.json", json.dumps([{"cat": "Trace", "ph": "X", "dur": i}]).encode(), None)
                for i in range(1, 7)])
        rows = [dict(path=p, sha=h, kind="torch", status="skipped", reason="no GPU kernel events")
                for p, h, _ in prof.candidates(st.db, "traces/", [])]
        assert len(rows) == 6
        rows[2]["sha"] = "previous"
        rows[3]["status"] = "error"
        rows[4]["reason"] = "duplicate of " + rows[1]["path"]
        rows[5]["python_calls"] = 0
        journal.write_text("".join(json.dumps(r) + "\n" for r in rows))
        for n in (1, 2, 2):
            prof.run(st, str(out), jobs=1, limit=1)
            added = prof._read_journal(str(journal))[6:]
            assert len(added) == n
            assert {r["path"] for r in added} <= {r["path"] for r in rows[:2]}
            assert len({r["path"] for r in added}) == n
            for r in added:
                assert r["trace_max_us"] == int(r["path"].split("/")[1])
                assert r["python_calls"] == r["runtime_calls"] == 0
    finally:
        st.close()


def test_truncated_torch_trace_is_skipped(tmp_path):
    st = Store(LocalBackend(str(tmp_path / "b")), cache_dir=str(tmp_path / "c"), name="t")
    st.put([("traces/l/r/trace.json", b'{"traceEvents": [{"ph": "X", "cat": "cpu_op"', None)])
    out = str(tmp_path / "o")
    prof.run(st, out, jobs=1, log=lambda m: None)
    row = pq.read_table(os.path.join(out, "sources.parquet")).to_pylist()[0]
    assert row["status"] == "skipped" and row["reason"].startswith("unparseable JSON")


@pytest.mark.parametrize("name,cat,cls", [
    ("ncclKernel_AllGather_RING_LL_Sum_int8_t", "kernel", "comm"),
    ("cross_device_reduce_1stage<bf16, 8>", "kernel", "comm"),
    ("fused_moe_kernel", "kernel", "moe"),
    ("flashinfer::BatchDecodeWithPagedKVCacheKernel", "kernel", "attention"),
    ("sm90_xmma_gemm_bf16bf16_bf16f32", "kernel", "gemm"),
    ("Cijk_Alik_Bljk_BBS_BH", "kernel", "gemm"),
    ("triton_poi_fused_add_0", "kernel", "elementwise"),
    ("fused_add_rms_norm_kernel", "kernel", "norm"),
    ("kernel_cutlass_kernel_flashinfernormkernelsfused_add_rmsnorm", "kernel", "norm"),
    ("void deep_gemm::fp8_gemm_kernel<4096, deep_gemm::NormalScheduler<128>>", "kernel", "gemm"),
    ("topKPerRow", "kernel", "sampling"),
    ("fused_recurrent_gated_delta_rule_packed_decode_kernel", "kernel", "linear_attn"),
    ("_fused_qkvzba_causal_conv1d_update_contiguous_kernel", "kernel", "linear_attn"),
    ("(anonymous namespace)::gdn_convpost_kernel(__nv_bfloat16 const*)", "kernel", "linear_attn"),
    ("fused_sigmoid_gating_delta_rule_update_kernel", "kernel", "linear_attn"),
    ("track_mamba_state_if_needed_kernel", "kernel", "linear_attn"),
    ("kda_colreg_conv_9k_kernel", "kernel", "linear_attn"),
    ("persist_recurrent_kda_kernel", "kernel", "linear_attn"),
    ("_fused_sigmoid_gate_mul_kernel", "kernel", "elementwise"),
    ("_fused_gdn_gated_rms_norm_kernel", "kernel", "norm"),
    ("_rope_kernel_cached_thd_2c_gqa_onehead_fwd", "kernel", "elementwise"),
    ("_Z25_flash_kda_fwd_recurrenceIN4cute9TiledCopy", "kernel", "linear_attn"),
    ("void vllm::cvt_fp16_to_fp4_sf_major<__nv_bfloat16, false>", "kernel", "elementwise"),
    ("void gqa_d192_v128_kernel<opus_gqa_d192_traits<32, 64, 8, true> >", "kernel", "attention"),
    ("void wvSplitK_hf_sml_<__hip_bfloat16, 64, 2, 16, 8, 2, 4>", "kernel", "gemm"),
    ("c10d::symmetric_memory::barrier_kernel(unsigned int**, int)", "kernel", "comm"),
    ("selective_scan_fwd_kernel<Selective_Scan_fwd_kernel_traits<32, 4>>", "kernel", "linear_attn"),
    ("_chunk_scan_fwd_kernel", "kernel", "linear_attn"),
    ("_state_passing_fwd_kernel", "kernel", "linear_attn"),
    ("something_else", "kernel", "other"),
    ("Memset", "memset", "memcpy"),
    ("cudaStreamSynchronize", "cuda_runtime", "cuda_runtime"),
])
def test_kernel_class(name, cat, cls):
    assert prof.kernel_class(name, cat) == cls


@pytest.mark.parametrize("path,chip,model,engine", [
    ("traces/x/gpt-oss-120b-b200-trtllm/trace.json", "b200", "gpt-oss-120b", "trtllm"),
    ("traces/x/Qwen3-30B-A3B-Instruct-2507_5090/kern.csv", "rtx5090", "qwen3-30b-a3b-instruct-2507", None),
    ("traces/x/mi300x_sglang_llama-3.1-8b/requests.jsonl", "mi300x", "llama-3.1-8b", "sglang"),
    ("traces/x/rtx pro 6000/run/requests.jsonl", "rtxpro6000", None, None),
    ("traces/x/plain/requests.jsonl", None, None, None),
])
def test_path_facts(path, chip, model, engine):
    f = prof.path_facts(path)
    assert (f["chip"], f["model"], f["engine"]) == (chip, model, engine)


def test_kind_of():
    assert prof.kind_of("a/b.nsys-rep") == "nsys"
    assert prof.kind_of("a/out/nsys-1.sqlite") == "nsys"
    assert prof.kind_of("a/cuda_gpu_kern_sum.csv") == "csv"
    assert prof.kind_of("a/per_req/x.jsonl") == "requests"
    assert prof.kind_of("a/rank0.trace.json.gz") == "torch"


def test_truncated_torch_trace_with_kernels_keeps_them_with_a_note(tmp_path, monkeypatch):
    # the stream breaks after two complete kernel events (what ijson does on a cut file)
    def events(local):
        yield {"ph": "X", "cat": "kernel", "name": "fused_moe_kernel", "dur": 7.0}
        yield {"ph": "X", "cat": "kernel", "name": "fused_moe_kernel", "dur": 3.0}
        raise ValueError("incomplete JSON")
    monkeypatch.setattr(prof, "_torch_events", events)
    p = tmp_path / "trace.json"
    p.write_text("{}")
    rows, info = prof.parse_torch(str(p), prof.path_facts("traces/l/r/trace.json"))
    assert [(r["kernel"], r["calls"], r["total_us"], r["max_us"]) for r in rows] == [("fused_moe_kernel", 2, 10.0, 7.0)]
    assert info == {"note": "truncated after 2 events", "dropped": 0}


def test_truncated_torch_trace_without_kernels_is_skipped(tmp_path):
    p = tmp_path / "trace.json"
    p.write_text('{"traceEvents": [{"ph": "X", "ca')
    with pytest.raises(prof.Skip, match="unparseable JSON"):
        prof.parse_torch(str(p), prof.path_facts("traces/l/r/trace.json"))


def test_kernel_agg_keeps_the_largest_max_across_merged_rows():
    agg = prof.KernelAgg()
    agg.add("kernel", "k", 10.0, 2, 8.0)
    agg.add("kernel", "k", 5.0, 1, 5.0)
    agg.add("kernel", "k", 9.0, 1, 9.0)
    agg.add("kernel", "k", 1.0, 1, None)  # no max given: its own duration
    (r,) = agg.rows(prof.path_facts("traces/l/r/x.csv"), "csv")
    assert (r["calls"], r["total_us"], r["max_us"], r["mean_us"]) == (5, 25.0, 9.0, 5.0)


def test_request_alias_units_and_priority():
    line = dict(lat_s=1.375, mean_itl_ms=17.5, ttft_dispatch_ms=31.75)
    row = prof.norm_request(line)
    assert (row["e2e_ms"], row["ttft_ms"], row["tpot_ms"], row["tpot_src"], row["extra"]) == (
        1375, 31.75, 17.5, "logged", None)
    assert prof.norm_request(dict(lat_ms=27.5))["e2e_ms"] == 27.5
    assert prof.norm_request(dict(lat_ms=27.5))["extra"] is None
    row = prof.norm_request(dict(line, e2e_ms=88, ttft_ms=11, itl_ms=9))
    assert (row["e2e_ms"], row["ttft_ms"], row["tpot_ms"]) == (88, 11, 9)
    assert prof.norm_request({"visible_ttft_dispatch_ms": 17, "wall_s": 9}) is None


def test_request_alias_precedence():
    # Each earlier field wins even when the lower-priority key was inserted first.
    for column, fields in {
        "ttft_ms": ("ttft_ms", "ttft_s", "ttft_us", "ttft_dispatch_ms", "ttft"),
        "e2e_ms": ("e2e_ms", "latency_ms", "elapsed_ms", "lat_ms", "e2e_s", "latency_s",
                   "lat_s", "elapsed_seconds", "elapsed_s", "e2e", "lat", "latency"),
        "tpot_ms": ("tpot_ms", "itl_ms", "tpot_s", "itl_s", "mean_itl_ms"),
    }.items():
        for first, other in zip(fields, fields[1:]):
            expected = prof.norm_request({first: 25.75})[column]
            assert prof.norm_request({other: 8, first: 25.75})[column] == expected, (first, other)


def test_request_alias_complete_skip_message():
    import re
    message = "no request lines with a latency metric (2 lines, 0 not JSON)"
    assert prof._legacy_request_skip(message) is True
    for word in re.finditer(r"[A-Za-z]+ ?", message):
        partial = message[:word.start()] + message[word.end():]
        assert prof._legacy_request_skip(partial) is False, partial
    assert prof._legacy_request_skip(None) is False


@pytest.mark.parametrize("bad_reason", [
    "no request lines with a latency metric outside range",
    "no request lines with a latency metric (1 lines,",
    "no request lines with a latency metric (1 lines, 0 not JSON) extra",
    "no request lines with a latency metric (x lines, 0 not JSON)",
    "no request lines with a latency metric (1 lines, x not JSON)",
])
def test_request_alias_replay(store, tmp_path, bad_reason):
    prefix = "traces/alias/"
    raw = b'{"lat_s":1.25,"prompt_tokens":3}\n'
    store.put([(prefix + name + "/requests.jsonl", data, None) for name, data in [
        ("a", raw), ("b", raw), ("c", b'{"phase":"no latency"}\n'),
        ("d", b'{"phase":"unrelated"}\n'), ("e", b'{"phase":"changed"}\n'),
        ("f", b'{"phase":"exception"}\n'), ("g", b'{"phase":"partial reason"}\n'),
        ("h", b'{"phase":"nested reason"}\n')]])
    out = tmp_path / "replay"
    journal = out / "_parts" / "journal.jsonl"
    journal.parent.mkdir(parents=True)
    items = prof.candidates(store.db, prefix, [])
    assert len(items) == 8
    reason = "no request lines with a latency metric (1 lines, 0 not JSON)"
    with journal.open("w") as stream:
        for i, (path, sha, _) in enumerate(items):
            rec = dict(path=path, sha=sha, status="skipped", reason=reason, kind="requests")
            if i == 0:
                rec["reason"] = "no request lines with a latency metric (6119 lines, 10 not JSON)"
            if i == 1:
                rec["reason"] = "duplicate of " + items[0][0]
            if i == 3:
                rec["reason"] = "empty"
            if i == 4:
                rec["sha"] = "previous"
            if i == 5:
                rec["status"] = "error"
            if i == 6:
                rec["reason"] = bad_reason
            if i == 7:
                rec["reason"] = "unrelated: " + reason
            print(json.dumps(rec), file=stream)

    for _ in range(2):
        result = prof.run(store, str(out), prefix=prefix, jobs=1)
        assert (result["requests"], result["sources"]) == (1, 8)
        entries = prof._read_journal(str(journal))
        assert len(entries) == 12
        assert entries[8]["status"] == "retired"
        by_path = {r["path"]: r for r in entries[9:]}
        assert by_path[items[4][0]]["sha"] == items[4][1]
        assert by_path[items[0][0]]["status"] == "ok"
        assert by_path[items[2][0]]["request_aliases"] is True
        table = pq.read_table(out / "requests.parquet")
        assert table["e2e_ms"].to_pylist() == [1250.]
        assert table["src"].to_pylist() == [items[0][0]]


def test_request_alias_all_scales():
    for column, scales in {
        "ttft_ms": {1: ("ttft_ms", "ttft_dispatch_ms"), 1000: ("ttft_s", "ttft"), .001: ("ttft_us",)},
        "e2e_ms": {1: ("e2e_ms", "latency_ms", "elapsed_ms", "lat_ms"),
                   1000: ("e2e_s", "latency_s", "lat_s", "elapsed_seconds", "elapsed_s", "e2e", "lat", "latency")},
        "tpot_ms": {1: ("tpot_ms", "itl_ms", "mean_itl_ms"), 1000: ("tpot_s", "itl_s")},
    }.items():
        for scale, fields in scales.items():
            for field in fields:
                row = prof.norm_request({field: 25.75})
                assert row[column] == 25.75 * scale, field
                assert row["extra"] is None, field


def test_request_ms_epoch_start_becomes_seconds():
    r = prof.norm_request({"t_start": 1765500000123.0, "ttft_ms": 50.0})
    assert r["t_start"] == pytest.approx(1765500000.123)
    assert prof.norm_request({"t_start": 1765500000.5, "ttft_ms": 50.0})["t_start"] == 1765500000.5


def test_request_extra_over_the_cap_keeps_only_key_names():
    big = {"ttft_ms": 1.0, **{f"k{i:03d}": "x" * 100 for i in range(60)}}
    ex = json.loads(prof.norm_request(big)["extra"])
    assert ex["truncated"] is True and ex["keys"][:2] == ["k000", "k001"] and len(ex["keys"]) == 60
    small = json.loads(prof.norm_request({"ttft_ms": 1.0, "note": "x"})["extra"])
    assert small == {"note": "x"}


@pytest.mark.parametrize("code,ok", [(200, True), (204, True), (429, False), (500, False), (199, False)])
def test_request_http_code_sets_ok(code, ok):
    assert prof.norm_request({"ttft_ms": 1.0, "http_status": code})["ok"] is ok


def test_torch_gpu_records_over_60_s_are_dropped_and_counted(tmp_path):
    ev = [{"ph": "X", "cat": c, "name": n, "ts": 0, "dur": d} for c, n, d in [
        ("kernel", "gemm_kernel", 60e6),  # exactly 60 s: kept
        ("kernel", "gemm_kernel", 60e6 + 1),
        ("kernel", "gemm_kernel", -1.0),
        ("gpu_memcpy", "Memcpy DtoH", 61e6),
        ("gpu_memset", "Memset", 61e6),
        ("gpu_memcpy", "Memcpy DtoH", 2.0),
        ("cuda_runtime", "cudaStreamSynchronize", 70e6),  # host-side call: not capped
    ]]
    p = tmp_path / "trace.json"
    p.write_text(json.dumps({"traceEvents": ev}))
    rows, info = prof.parse_torch(str(p), prof.path_facts("traces/l/r/x"))
    got = {(r["cat"], r["kernel"]): (r["calls"], r["total_us"]) for r in rows}
    assert got == {("kernel", "gemm_kernel"): (1, 60e6), ("memcpy", "Memcpy DtoH"): (1, 2.0),
                   ("cuda_runtime", "cudaStreamSynchronize"): (1, 70e6)}
    assert info["dropped"] == 4


def test_nsys_memcpy_and_memset_over_60_s_are_dropped_and_counted(tmp_path):
    path = str(tmp_path / "n.sqlite")
    fake_nsys_sqlite(path)
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (start INT, end INT);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (0, 500), (0, 60000000001), (10, 5);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (0, 60000000000, 64, 1), (0, 61000000000, 64, 1);
    """)
    db.commit()
    db.close()
    rows, info = prof.parse_nsys_sqlite(path, prof.path_facts("traces/l/r/x"))
    got = {(r["cat"], r["kernel"]): (r["calls"], r["total_us"]) for r in rows}
    assert got[("memcpy", "Memcpy Host-to-Device")] == (2, 1.0 + 60e6)  # 1 us + exactly 60 s
    assert got[("memset", "Memset")] == (1, 0.5)
    assert info["dropped"] == 1 + 1 + 2  # the 90 000 s kernel, a 61 s memcpy, a 60 s + 1 ns and a negative memset


def test_run_records_dropped_torch_rows(store, tmp_path):
    long = dict(TORCH, traceEvents=TORCH["traceEvents"] + [
        {"ph": "X", "cat": "kernel", "name": "stuck_kernel", "ts": 0, "dur": 9e9}])
    store.put([("traces/laneE/long/trace.json", json.dumps(long).encode(), None)])
    out = str(tmp_path / "out")
    prof.run(store, out, jobs=1, exclude=["traces/cold/"], log=lambda m: None)
    src = {row["path"]: row for row in pq.read_table(os.path.join(out, "sources.parquet")).to_pylist()}
    assert (src["traces/laneE/long/trace.json"]["status"], src["traces/laneE/long/trace.json"]["rows_dropped"]) == \
        ("ok", 1)
    assert src["traces/laneA/qwen3-8b-h100-vllm/copy/trace.json"]["rows_dropped"] == 0


def test_file_with_every_gpu_record_dropped_is_skipped_with_the_count(store, tmp_path):
    ev = [{"ph": "X", "cat": "kernel", "name": "stuck", "ts": 0, "dur": 9e9},
          {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH", "ts": 0, "dur": -5.0},
          {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 0, "dur": 5.0}]
    db_path = str(tmp_path / "all.sqlite")
    fake_nsys_sqlite(db_path)
    db = sqlite3.connect(db_path)
    db.executescript("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end = start - 1; DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY;"
                     "DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME;")
    db.commit()
    db.close()
    store.put([("traces/laneE/all/trace.json", json.dumps({"traceEvents": ev}).encode(), None),
               ("traces/laneE/all/nsys-2.sqlite", (tmp_path / "all.sqlite").read_bytes(), None)])
    out = str(tmp_path / "out")
    prof.run(store, out, jobs=1, exclude=["traces/cold/"], log=lambda m: None)
    src = {row["path"]: row for row in pq.read_table(os.path.join(out, "sources.parquet")).to_pylist()}
    assert [(src[p]["status"], src[p]["reason"], src[p]["rows_dropped"]) for p in
            ("traces/laneE/all/trace.json", "traces/laneE/all/nsys-2.sqlite")] == [
        ("skipped", "all 2 GPU records outside 0-60 s", 2), ("skipped", "all 4 GPU records outside 0-60 s", 4)]


def test_request_cache(tmp_path, monkeypatch):
    import hashlib
    parts = tmp_path / "requests"
    out = tmp_path / "requests.parquet"
    stamp = tmp_path / "requests.parquet.stamp"
    writes = []
    concat = prof._concat
    def counted(*args):
        writes.append(args)
        return concat(*args)
    monkeypatch.setattr(prof, "_concat", counted)

    def check(values, rebuild=True):
        writes.clear()
        assert prof._requests(str(parts), str(out)) == len(values)
        assert writes == ([(str(parts), str(out), prof.REQUEST_SCHEMA)] if rebuild else [])
        assert pq.read_table(out)["src"].to_pylist() == values
        assert not (tmp_path / "requests.parquet.stamp.tmp").exists()

    def put(name, value):
        table = pa.Table.from_pylist([{"src": value}], schema=prof.REQUEST_SCHEMA)
        pq.write_table(table, parts / name)

    check([])
    check([], False)
    put("b.parquet", "two")
    check(["two"])
    put("a.parquet", "one")
    check(["one", "two"])
    (parts / "unfinished.tmp").write_bytes(b"partial")
    check(["one", "two"], False)
    def identity(path):
        st = path.stat()
        return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    files = [[name, identity(parts / name)] for name in ("a.parquet", "b.parquet")]
    digest = hashlib.sha256(prof.REQUEST_SCHEMA.serialize())
    digest.update(prof._REQUEST_FAILURE.encode())
    digest.update(json.dumps([files, identity(out)]).encode())
    assert stamp.read_text() == prof._request_stamp(str(parts), str(out)) == digest.hexdigest()
    # A replacement with identical size and mtime is still a new file.
    a = parts / "a.parquet"
    before = a.stat()
    put("replacement", "six")
    os.utime(parts / "replacement", ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(parts / "replacement", a)
    check(["six", "two"])
    a.unlink()
    check(["two"])
    out.write_bytes(b"damaged")
    check(["two"])
    stamp.write_bytes(b"\xff")
    check(["two"])
    out.unlink()
    check(["two"])
    check(["two"], False)
    monkeypatch.setattr(prof, "REQUEST_SCHEMA", prof.REQUEST_SCHEMA.append(pa.field("new", pa.string())))
    check(["two"])
    assert "new" in pq.read_schema(out).names


def test_request_cache_ignores_interrupted_and_lookalike_parts(tmp_path, monkeypatch):
    parts, out = tmp_path / "requests", tmp_path / "requests.parquet"
    parts.mkdir()
    for name in ("a.parquet", "b.parquet"):
        pq.write_table(pa.Table.from_pylist([{"src": name}] * 2, schema=prof.REQUEST_SCHEMA), parts / name)
    original = os.listdir
    reverse = False
    def listing(path):
        items = original(path)
        return sorted(items, reverse=reverse) if str(path) == str(parts) else items
    monkeypatch.setattr(os, "listdir", listing)
    assert prof._requests(str(parts), str(out)) == 4
    def unexpected_concat(*args):
        pytest.fail("invalidating unchanged request parts")
    monkeypatch.setattr(prof, "_concat", unexpected_concat)
    reverse = True
    assert prof._requests(str(parts), str(out)) == 4
    for name in ("unfinished.parquet.tmp", "notparquet", "c.PARQUET"):
        (parts / name).write_bytes(b"partial")
        assert prof._requests(str(parts), str(out)) == 4


@pytest.mark.filterwarnings("error")
def test_parse_requests_closes_its_file(tmp_path):
    import gc
    for name, data in (("requests.jsonl", REQS.encode()), ("requests.jsonl.gz", gzip.compress(REQS.encode()))):
        p = tmp_path / name
        p.write_bytes(data)
        got = []
        assert prof.parse_requests(str(p), prof.path_facts("traces/l/r/requests.jsonl"), got.extend) == (3, 3)
        gc.collect()


def test_compressed_profile_names(store, tmp_path):
    prefix = "traces/compressed/"
    names = ["rank.trace.2.json.gz", "trace_worker.json.gz", "GPU_PROFILE.JSON.GZ"]
    omitted = ["trace/output.json.gz", "profiler/other.json.gz", "trace_worker.json",
               "trace_workerXjson.gz", "cold/trace_worker.json.gz"]
    store.put([(prefix + name, gzip.compress(json.dumps(TORCH).encode() + b" " * i), None)
               for i, name in enumerate(names + omitted)])
    out = tmp_path / "profiles"
    prof.run(store, str(out), prefix=prefix, exclude=[prefix + "cold/"], jobs=1, log=lambda m: None)
    src = pq.read_table(out / "sources.parquet").to_pylist()
    assert sorted(row["path"] for row in src) == sorted(prefix + name for name in names)
    assert all(row["kind"] == "torch" and row["status"] == "ok" and row["rows_out"] > 0 for row in src)


def test_compressed_profile_names_keep_existing_candidates(store):
    prefix = "traces/legacy/"
    names = ["kernel.csv", "requests.jsonl", "report.nsys-rep", "per_req.json.gz", "prof.json.gz"]
    store.put([(prefix + name, b"sample", None) for name in names])
    assert [p for p, _, _ in prof.candidates(store.db, prefix, [])] == sorted(prefix + name for name in names)


SPLIT_PREFIX = "traces/job/rank.trace.part"


def make_parts(duration=7):
    raw = json.dumps({"traceEvents": [
        {"cat": "kernel", "ph": "X", "name": "matrix", "dur": 3},
        {"cat": "kernel", "ph": "X", "name": "matrix", "dur": duration}]}).encode()
    return [(f"{SPLIT_PREFIX}{i:02}.json.gz", gzip.compress(data, mtime=0), None)
            for i, data in enumerate([raw[:12], raw[12:-5], raw[-5:]])]


@pytest.fixture
def split_sample(tmp_path):
    st = Store(LocalBackend(str(tmp_path / "store")), str(tmp_path / "cache"))
    out = tmp_path / "out"
    def run(**kwargs):
        prof.run(st, str(out), jobs=1, **kwargs)
        return [pq.read_table(out / (name + ".parquet")).to_pylist() for name in ("sources", "kernels")]
    return st, run, out


def test_split_replay(split_sample, monkeypatch):
    st, run, out = split_sample
    members = make_parts()
    st.put(members[::-1])
    assert run(limit=2) == [[], []]
    sources, kernels = run(limit=3)
    assert len(kernels) == 1
    assert kernels[0]["total_us"] == 10 and kernels[0]["calls"] == 2
    assert kernels[0]["src"] == members[0][0]
    assert [r["sha"] for r in sources] == [hashlib.sha256(data).hexdigest() for _, data, _ in members]
    assert [r["rows_out"] for r in sources] == [1, 0, 0]
    assert [r["reason"] for r in sources] == [None, "part of " + members[0][0], "part of " + members[0][0]]
    journal = out / "_parts/journal.jsonl"
    before = journal.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(st, "read_to_file", lambda *_: pytest.fail("unchanged group fetched again"))
        assert run() == [sources, kernels]
    assert journal.read_bytes() == before
    st.put(make_parts(8))
    rows, new = run()
    assert len(new) == 1 and new[0]["total_us"] == 11
    assert rows != sources


def test_split_deferred_rebuild_hides_old_sources(split_sample):
    st, run, out = split_sample
    st.put(make_parts())
    original = run()
    assert len(original[0]) == 3 and len(original[1]) == 1
    assert run(limit=1) == original
    assert run(limit=1, exclude=[SPLIT_PREFIX + "01"]) == [[], []]
    for part in (out / "_parts/split").glob("*.parquet"):
        part.unlink()
    assert run(limit=1) == [[], []]
    assert run(limit=3) == original
    st.put(make_parts(8))
    assert run(limit=1) == [[], []]
    assert run(limit=3)[1][0]["total_us"] == 11


def test_split_missing_and_repair(split_sample):
    st, run, _ = split_sample
    members = make_parts()
    st.put(members[::2])
    rows, kernels = run()
    assert not kernels and len(rows) == 2
    assert all(r["reason"] == "missing or repeated trace part" for r in rows)
    st.put(members[1:2])
    assert run()[1][0]["calls"] == 2
    assert run(exclude=[SPLIT_PREFIX + "01"])[1] == []


@pytest.mark.parametrize("bad", [b"plain text", gzip.compress(b"broken")])
def test_split_invalid_data(split_sample, bad):
    st, run, _ = split_sample
    members = make_parts()
    st.put(members[:2] + [(members[2][0], bad, None)])
    rows, kernels = run()
    assert not kernels and all(r["status"] == "skipped" for r in rows)


def test_split_changed_during_fetch(split_sample, monkeypatch):
    st, run, _ = split_sample
    st.put(make_parts())
    with monkeypatch.context() as m:
        m.setattr(st, "read_to_file", lambda _, path: Path(path).write_bytes(gzip.compress(b"x")))
        rows, kernels = run()
        assert not kernels and all(r["status"] == "error" for r in rows)
    assert run()[1][0]["calls"] == 2


def test_split_supersedes_partial_kernel_cache(split_sample, monkeypatch):
    st, run, out = split_sample
    st.put(make_parts())
    _, kernels = run()
    legacy = prof._part(str(out / "_parts"), "kernels", "f" * 64)
    prof._write_part(legacy, kernels, prof.KERNEL_SCHEMA)
    assert run()[1] == kernels
    with monkeypatch.context() as m:
        m.setattr(prof, "parse_torch", lambda *_: (kernels, {"note": "truncated after 1 events", "dropped": 0}))
        st.put(make_parts(9))
        rows, missing = run()
        assert missing == []
        assert {r["reason"] for r in rows} == {"incomplete split trace"}
    assert run()[1][0]["total_us"] == 12


@pytest.mark.parametrize("changed", ["sha", "size"])
def test_split_profiles_catalog_mismatch(split_sample, tmp_path, monkeypatch, changed):
    st, _, out = split_sample
    st.put(make_parts())
    manifest = prof.candidates(st.db, "traces/", [])
    p, sha, size = manifest[0]
    manifest[0] = (p, "0" * 64 if changed == "sha" else sha, size + (changed == "size"))
    reads, recorded = [], []
    read = st.read_to_file
    def count(path, target):
        reads.append(path)
        read(path, target)
    monkeypatch.setattr(st, "read_to_file", count)
    ordinary, files, remaining, current = prof._split_profiles(
        st, manifest, {}, str(out), str(tmp_path), recorded.append, 4)
    assert not ordinary and not files and remaining == 1
    assert current == {p for p, _, _ in manifest}
    assert reads == [p]
    assert len(recorded) == 3 and all(r["status"] == "error" for r in recorded)


def test_split_profiles_multiple_groups(split_sample):
    st, run, out = split_sample
    group = make_parts()
    other = [(p.replace("rank.", "worker."), b, None) for p, b, _ in make_parts(12)]
    st.put(group + other)
    rows, kernels = run(limit=3)
    assert len(rows) == 3 and len(kernels) == 1
    rows, kernels = run()
    assert len(rows) == 6 and sorted(r["total_us"] for r in kernels) == [10, 15]
    for part in (out / "_parts/split").glob("*.parquet"):
        part.unlink()
    assert run() == [rows, kernels]
    assert run(exclude=["traces/job/rank."])[0] == rows[3:]


def test_split_names():
    for name in ("foo.trace.part00.json.gz", "rank.TRACE.PART000001.JSON.GZ"):
        assert prof._SPLIT.fullmatch(name)
    for field in ("trace", "part", "json", "gz", "00"):
        assert not prof._SPLIT.fullmatch("foo.trace.part00.json.gz".replace(field, ""))
    for short in ("0", "0000000", "0a"):
        assert not prof._SPLIT.fullmatch(f"foo.trace.part{short}.json.gz")


def test_split_profiles_member_cache(split_sample, tmp_path, monkeypatch):
    st, _, out = split_sample
    st.put(make_parts())
    manifest = prof.candidates(st.db, "traces/", [])
    read, calls, records = st.read_to_file, [], {}
    def count(path, target):
        calls.append(path)
        read(path, target)
    monkeypatch.setattr(st, "read_to_file", count)
    def record(row):
        records[row["path"]] = row
    def check():
        calls.clear()
        prof._split_profiles(st, manifest[::-1], records.copy(), str(out), str(tmp_path), record, None)
        assert calls == [p for p, _, _ in manifest]
    check()
    for p, _, _ in manifest:
        records[p]["split"] = "old"
        check()
        del records[p]
        check()
    records[manifest[0][0]]["status"] = "error"
    check()


def test_split_skip_costs_and_errors(split_sample, tmp_path, monkeypatch):
    from types import SimpleNamespace
    st, _, out = split_sample
    st.put(make_parts())
    manifest = prof.candidates(st.db, "traces/", [])
    for exc, status, reason, count in [(prof.Skip("invalid", 6), "skipped", "invalid", 6),
                                       (OSError("read"), "error", "OSError", 0)]:
        calls, records = [], []
        def fail(path, target):
            calls.append(path)
            raise exc
        monkeypatch.setattr(st, "read_to_file", fail)
        clock = iter([1.125, 2.35956, 2.35956, 2.35956])
        monkeypatch.setattr(prof, "time", SimpleNamespace(time=lambda: next(clock)))
        prof._split_profiles(st, manifest, {}, str(out), str(tmp_path), records.append, None)
        assert calls == [manifest[0][0]]
        assert len(records) == len(manifest)
        assert {(r["status"],r["reason"],r["rows_out"],r["rows_dropped"],r["seconds"])
                for r in records} == {(status, reason, 0, count, 1.235)}


def test_split_full_group_after_large_group_and_plain_log(split_sample):
    st, run, _ = split_sample
    st.put(make_parts() + [("traces/z.trace.part00.json.gz", gzip.compress(json.dumps(TORCH).encode()), None),
                           ("traces/a/requests.jsonl", b'{"lat_s":2,"prompt_tokens":3}\n', None)])
    rows, _ = run(limit=1)
    assert [r["path"] for r in rows] == ["traces/z.trace.part00.json.gz"]
    rows, _ = run()
    assert len(rows) == 5
    assert all(r["rows_dropped"] == 0 for r in rows)
    assert [r["status"] for r in rows] == ["ok","ok","skipped","skipped","ok"]
    assert rows[0]["kind"] == "requests" and rows[0]["rows_out"] == 1


def test_split_invalid_magic(split_sample):
    st, run, _ = split_sample
    st.put([(SPLIT_PREFIX + "00.json.gz", b"invalid", None)])
    rows, _ = run()
    assert rows[0]["reason"] == "expected gzip trace part"


def test_split_replay_preserves_ordinary_duplicate_owner(split_sample):
    st, run, _ = split_sample
    payload = b'{"lat_s":1.5,"output_tokens":20}\n'
    skipped = b'{"phase":"warmup"}\n'
    st.put(make_parts() + [("traces/a/requests.jsonl", payload, None),
                           ("traces/b/requests.jsonl", payload, None),
                           ("traces/c/requests.jsonl", skipped, None)])
    run()
    st.put([("traces/d/requests.jsonl", payload, None), ("traces/e/requests.jsonl", skipped, None)])
    rows, _ = run()
    reasons = {r["path"]: r["reason"] for r in rows}
    assert reasons["traces/d/requests.jsonl"] == "duplicate of traces/a/requests.jsonl"
    assert reasons["traces/e/requests.jsonl"] == "duplicate of traces/c/requests.jsonl"


def test_split_concat_keeps_other_rows_and_request_sources(tmp_path):
    src = SPLIT_PREFIX + "00.json.gz"
    for schema, fix, expected in [(prof.KERNEL_SCHEMA, prof._reclass, ["other"]),
                                  (prof.REQUEST_SCHEMA, None, [src, "other"])]:
        directory = tmp_path / ("kernel" if fix else "request")
        directory.mkdir()
        data = [{"src": p, "kernel": "add", "cat": "kernel"} for p in (src, "other")]
        prof._write_part(str(directory / "chunk.parquet"), data, schema)
        out = str(tmp_path / "out.parquet")
        assert prof._concat(str(directory), out, schema, fix) == len(expected)
        assert pq.read_table(out)["src"].to_pylist() == expected


def test_split_duplicate_links_ignore_aliases_and_errors(split_sample):
    st, run, out = split_sample
    payload = b'{"lat_s":2.5,"output_tokens":8}\n'
    original = "traces/a/requests.jsonl"
    alias = "traces/b/requests.jsonl"
    st.put([(original, payload, None)])
    rows, _ = run()
    journal = out / "_parts/journal.jsonl"
    # A journal from a later refresh lists aliases after the canonical row.
    for status, expected, letter in [("skipped", original, "c"), ("error", original, "d")]:
        with journal.open("a") as stream:
            stream.write(json.dumps(dict(rows[0], path=alias, status=status,
                                         reason="duplicate of " + original)) + "\n")
        path = f"traces/{letter}/requests.jsonl"
        st.put([(path, payload, None)])
        current, _ = run()
        assert next(r for r in current if r["path"] == path)["reason"] == "duplicate of " + expected


def test_split_copy_replay_and_owner_change(split_sample, monkeypatch):
    st, run, out = split_sample
    group = make_parts()
    copy = [(p.replace("rank.", "copy."), data, None) for p, data, _ in group]
    st.put(group)
    initial = run()
    st.put(copy)
    with monkeypatch.context() as m:
        m.setattr(st, "read_to_file", lambda *_: pytest.fail("duplicate fetched"))
        rows, kernels = run(limit=0)
        assert kernels == initial[1] and rows[3:] == initial[0]
        assert [r["reason"] for r in rows[:3]] == ["duplicate of " + p for p, _, _ in group]
        assert {(r["status"], r["rows_out"], r["rows_dropped"], r["seconds"])
                for r in rows[:3]} == {("skipped", 0, 0, 0.0)}
        journal = out / "_parts/journal.jsonl"
        before = journal.read_bytes()
        assert run() == [rows, kernels]
        assert journal.read_bytes() == before
    rows, kernels = run(limit=3, exclude=["traces/job/rank."])
    assert len(rows) == 3 and len(kernels) == 1 and kernels[0]["src"] == copy[0][0]


def test_split_equal_groups_new_store(split_sample):
    st, run, _ = split_sample
    group = make_parts()
    st.put(group + [(p.replace("rank.", "copy."), data, None) for p, data, _ in group])
    for _ in range(2):
        rows, kernels = run()
        assert len(rows) == 6 and sum(k["total_us"] for k in kernels) == 10
        assert sum(r["rows_out"] for r in rows) == 1


def test_split_budget_progress_after_gap(split_sample):
    st, run, _ = split_sample
    group = make_parts()
    st.put(group[::2] + [("traces/z/requests.jsonl", b'{"lat_s":1,"prompt_tokens":4}\n', None)])
    rows, _ = run(limit=2)
    assert len(rows) == 2
    rows, _ = run(limit=2)
    assert len(rows) == 3 and rows[-1]["kind"] == "requests" and rows[-1]["status"] == "ok"
    st.put(group[1:2])
    assert len(run(limit=3)[1]) == 1


def test_split_failure_aliases_and_later_group(split_sample, monkeypatch):
    st, run, _ = split_sample
    group = make_parts()
    copy = [(p.replace("rank.", "copy."), data, None) for p, data, _ in group]
    later = [(p.replace("rank.", "worker."), data, None) for p, data, _ in make_parts(12)]
    st.put(group + copy + later)
    with monkeypatch.context() as m:
        def fail(*args):
            raise OSError("read")
        m.setattr(st, "read_to_file", fail)
        rows, kernels = run(limit=3)
        assert not kernels and len(rows) == 6 and rows[0]["status"] == "error"
    more, kernels = run(limit=3)
    assert more[:6] == rows and len(more) == 9 and len(kernels) == 1
    assert kernels[0]["total_us"] == 15
    assert sorted(k["total_us"] for k in run()[1]) == [10, 15]


@pytest.mark.parametrize("index", [0, 1, -1])
def test_split_identity_includes_every_range(split_sample, index):
    st, run, _ = split_sample
    group = make_parts()
    other = [(p.replace("rank.", "worker."), data, None) for p, data, _ in group]
    path, data, _ = other[index]
    # Valid gzip ranges with identical payloads and sizes but different hashes.
    other[index] = (path, gzip.compress(gzip.decompress(data), mtime=1), None)
    st.put(group + other)
    rows, kernels = run()
    assert len(rows) == 6 and len(kernels) == 2
    assert {k["src"] for k in kernels} == {group[0][0], other[0][0]}


def test_split_existing_owner_becomes_alias_then_recovers(split_sample):
    st, run, _ = split_sample
    group = make_parts()
    copy = [(p.replace("rank.", "worker."), data, None) for p, data, _ in group]
    st.put(group + copy)
    # Both paths have independently cached successful outputs.
    original = run(exclude=["traces/job/worker."])
    alternate = run(exclude=["traces/job/rank."])
    assert len(original[1]) == len(alternate[1]) == 1
    for _ in range(2):
        rows, kernels = run()
        assert kernels == original[1] and len(rows) == 6
        assert [r["reason"] for r in rows[3:]] == ["duplicate of " + p for p, _, _ in group]
        assert all(r["status"] == "skipped" and r["rows_out"] == 0 for r in rows[3:])
    # A cached file alone cannot validate a journal entry pointing to a
    # different group when its owner leaves the catalog.
    rows, kernels = run(exclude=["traces/job/rank."])
    assert kernels == alternate[1] and rows[0]["status"] == "ok"
    assert [r["reason"] for r in rows[1:]] == ["part of " + copy[0][0]] * 2


def test_request_wall():
    response = dict(timings={"predicted_ms": 20}, tokens_predicted=3, tokens_evaluated=12,
                    content="private", prompt="private")
    row = dict(wall_s=0.125, response=response, discarded_warmup=True, prompt="private")
    assert prof.norm_request(row) == dict(e2e_ms=125., input_tokens=12, output_tokens=3,
                                          ttft_ms=None, tpot_ms=None, tpot_src=None, status=None,
                                          t_start=None, ok=None, extra='{"discarded_warmup":true}')
    explicit = prof.norm_request(dict(row, latency_ms=9))
    assert explicit["e2e_ms"] == 9 and "private" not in explicit["extra"]
    assert prof.norm_request(dict(response="unrelated", lat_s=1))["extra"] == '{"response":"unrelated"}'
    assert prof.norm_request(dict(wall_s=1, lat_s=1))["extra"] == '{"wall_s":1}'
    assert prof.norm_request(dict(row, discarded_warmup=False))["extra"] == '{"discarded_warmup":false}'
    assert prof.norm_request(dict(row, discarded_warmup="private"))["extra"] is None
    assert prof.norm_request(dict(row, error="failed"))["ok"] is False
    assert prof.norm_request(dict(row, wall_s=0))["e2e_ms"] == 0
    usage = dict(prompt_tokens=3, completion_tokens=2, cached=0)
    assert prof.norm_request(dict(lat_s=1, usage=usage, a=2, b=3))["extra"] == '{"a":2,"b":3,"usage":{"cached":0}}'
    assert prof.norm_request(dict(lat_s=1, usage={"prompt_tokens": 1}))["extra"] is None
    assert prof.norm_request(dict(wall_s=1)) is None
    for bad in (None, True, -1, float("nan"), float("inf"), 1e308):
        assert prof.norm_request(dict(row, wall_s=bad)) is None
    for bad in ([], {}, dict(response, timings=None), dict(response, timings={"predicted_ms": -1}),
                dict(response, tokens_predicted=-1), dict(response, tokens_predicted=None)):
        assert prof.norm_request(dict(row, response=bad)) is None


def test_request_wall_counts():
    def parse(inp, out):
        response = dict(timings={"predicted_ms": 0}, tokens_evaluated=inp, tokens_predicted=out)
        return prof.norm_request(dict(wall_s=1, response=response))

    for bad in (-1, 1.5, True, "1", float("nan"), float("inf"), 2**53, 2**53 + 1):
        assert parse(bad, 3) is None
        assert parse(12, bad) is None
    assert parse(None, 3)["input_tokens"] is None
    assert parse(0, None) is None
    for good in (0, 2.0, 2**53 - 1):
        row = parse(good, good)
        assert row["input_tokens"] == row["output_tokens"] == good


def test_request_wall_replay(store, tmp_path):
    prefix = "traces/wall/"
    data = dict(wall_s=1.5, response=dict(timings={"predicted_ms": 0}, tokens_predicted=0))
    store.put([(prefix + "a/requests.jsonl", json.dumps(data).encode(), None),
               (prefix + "b/requests.jsonl", b'{"wall_s":2}', None)])
    out = tmp_path / "wall"
    journal = out / "_parts" / "journal.jsonl"
    journal.parent.mkdir(parents=True)
    reason = "no request lines with a latency metric (1 lines, 0 not JSON)"
    journal.write_text("".join(json.dumps(dict(path=p, sha=h, status="skipped", reason=reason,
                                              kind="requests", request_aliases=True)) + "\n"
                               for p, h, _ in prof.candidates(store.db, prefix, [])))
    for _ in range(2):
        assert prof.run(store, str(out), prefix=prefix, jobs=1)["requests"] == 1
        entries = prof._read_journal(str(journal))
        assert len(entries) == 4
        assert next(rec for rec in entries[2:] if rec["status"] == "skipped")["request_wall"] is True
        assert pq.read_table(out / "requests.parquet")["e2e_ms"].to_pylist() == [1500.]


def test_request_revision_rebinds_alias_and_drops_orphan_parts(split_sample, monkeypatch):
    st, run, out = split_sample
    a, b, c = (f"traces/{name}/requests.jsonl" for name in "abc")
    old, new, keep = (b'{"lat_s":%d,"output_tokens":8}\n' % n for n in (1, 2, 3))
    st.put([(a, old, None), (b, old, None), (c, keep, None)])

    def check(expected, **kwargs):
        rows, _ = run(**kwargs)
        data = pq.read_table(out / "requests.parquet").to_pylist()
        assert sorted((r["src"], r["e2e_ms"]) for r in data) == sorted(expected.items())
        return {r["path"]: r for r in rows}

    assert check({a: 1000, c: 3000})[b]["reason"] == "duplicate of " + a
    read = st.read_to_file
    calls = []
    def track(path, target):
        calls.append(path)
        return read(path, target)
    monkeypatch.setattr(st, "read_to_file", track)
    st.put([(a, new, None)])
    journal = out / "_parts/journal.jsonl"
    checkpoint = journal.read_bytes()
    alias = next(r for r in prof._read_journal(str(journal)) if r["path"] == b)
    assert alias == dict(path=b, kind="requests", status="skipped", reason="duplicate of " + a,
                         sha=hashlib.sha256(old).hexdigest(), size=len(old), seconds=0.0,
                         rows_out=0, rows_dropped=0)
    assert set(check({c: 3000}, limit=0)) == {c}
    assert journal.read_bytes().startswith(checkpoint)
    retired = [json.loads(line) for line in journal.read_bytes()[len(checkpoint):].splitlines()]
    assert [(r["path"], r["status"]) for r in retired] == [(b, "retired"), (a, "retired")]
    rows = check({a: 2000, b: 1000, c: 3000})
    assert sorted(calls) == [a, b]
    assert rows[a]["sha"] == hashlib.sha256(new).hexdigest()
    assert rows[b]["status"] == "ok"
    calls.clear()
    st.put([(b, new, None)])
    assert check({a: 2000, c: 3000})[b]["reason"] == "duplicate of " + a
    assert calls == []
    st.put([(a, b'{"phase":"warmup"}\n', None)])
    assert check({b: 2000, c: 3000})[a]["status"] == "skipped"
    assert sorted(calls) == [a, b]
    calls.clear()
    checkpoint = journal.read_bytes()
    check({b: 2000, c: 3000})
    assert not calls
    assert journal.read_bytes() == checkpoint


def test_request_revision_excluded_owner_and_rollback(split_sample):
    st, run, out = split_sample
    a, b = "traces/a/requests.jsonl", "traces/b/requests.jsonl"
    payload = b'{"ttft_ms":8,"output_tokens":2}\n'
    st.put([(a, payload, None), (b, payload, None)])
    def sources(**options):
        rows, _ = run(**options)
        return ([r["path"] for r in rows], pq.read_table(out / "requests.parquet")["src"].to_pylist())
    assert sources() == ([a, b], [a])
    assert sources(exclude=[a]) == ([b], [b])
    assert sources() == ([a, b], [b])
    assert sources(exclude=[a, b]) == ([], [])
    assert sources() == ([a, b], [a])
    st.put([(a, b'{"latency_ms":77}\n', None)])
    assert sources(limit=0) == ([], [])
    st.put([(a, payload, None)])
    assert sources() == ([a, b], [a])


def test_request_revision_invalidates_changed_errors_only(tmp_path):
    journal = tmp_path / "journal.jsonl"
    done = {}
    for path, kind, status in [("changed", "requests", "error"), ("missing", "requests", "error"),
                               ("same", "requests", "error"), ("kernel", "torch", "ok")]:
        done[path] = dict(path=path, kind=kind, status=status, sha="old")
    # Keep diagnostic entries for unavailable failures. Retry a new version even
    # after an error, without modifying the independent kernel journal.
    manifest = [("changed", "new", 32), ("same", "old", 32), ("kernel", "new", 32)]
    prof._invalidate_requests(done, manifest, journal)
    assert set(done) == {"missing", "same", "kernel"}
    assert json.loads(journal.read_bytes()) == dict(path="changed", kind="requests", status="retired", sha="old")


def test_request_revision_empty_part_is_not_active(split_sample):
    st, run, out = split_sample
    path = "traces/example/requests.jsonl"
    st.put([(path, b'{"ttft_ms":12,"tokens":5}\n', None)])
    rows, _ = run()
    parts = out / "_parts"
    files = prof._parts_in(parts / "requests")
    assert len(files) == 1
    assert prof._parts_in(parts / "absent") == []
    # An older zero-output journal entry must not expose an orphan part.
    with (parts / "journal.jsonl").open("a") as stream:
        print(json.dumps(dict(rows[0], rows_out=0)), file=stream)
    run()
    assert pq.read_metadata(out / "requests.parquet").num_rows == 0
    assert prof._parts_in(parts / "requests") == files


@pytest.mark.parametrize("legacy", ["none", "absent", "changed"])
def test_request_revision_deferred_alias(split_sample, legacy):
    st, run, out = split_sample
    first, owner, alias = (f"traces/{name}/requests.jsonl" for name in "abc")
    old, new, other = (b'{"lat_s":%d,"output_tokens":8}\n' % n for n in (1, 2, 3))
    st.put([(first, other, None), (owner, old, None), (alias, old, None)])
    rows, _ = run(limit=1)
    assert [r["path"] for r in rows] == [first]
    st.put([(owner, new, None)])
    if legacy != "none":
        if legacy == "changed":
            run(limit=1)
        # A prior interrupted run left a link to a missing or replaced owner.
        with (out / "_parts/journal.jsonl").open("a") as stream:
            print(json.dumps(dict(path=alias, kind="requests", status="skipped",
                                  reason="duplicate of " + owner, sha=hashlib.sha256(old).hexdigest())), file=stream)
    for _ in range(2):
        rows, _ = run()
        assert [r["status"] for r in rows] == ["ok"] * 3
        data = pq.read_table(out / "requests.parquet").to_pylist()
        assert sorted((r["src"], r["e2e_ms"]) for r in data) == [(first, 3000), (owner, 2000), (alias, 1000)]


def test_request_revision_orphan_scope(tmp_path):
    journal = tmp_path / "journal.jsonl"
    done = {p: dict(path=p, sha="abc", kind="requests", status="skipped", reason="duplicate of missing")
            for p in ("orphan", "torch", "error", "skip", "alias", "owner")}
    done["torch"]["kind"] = "torch"
    done["error"]["status"] = "error"
    done["unknown"] = dict(path="unknown", kind="requests", status="skipped", sha="abc")
    done["null"] = dict(done["unknown"], path="null", reason=None)
    done["skip"]["reason"] = "no metrics"
    done["alias"]["reason"] = "duplicate of owner"
    done["owner"].update(status="ok", reason=None)
    live = [(p, "abc", 42) for p in done]
    prof._invalidate_requests(done, live, journal)
    assert set(done) == {"torch", "error", "skip", "owner", "alias", "unknown", "null"}
    assert json.loads(journal.read_bytes())["path"] == "orphan"


@pytest.mark.parametrize("tail", [b'{"path":"traces/a/requ', b'{"path":"\xe2\x82', b''])
def test_request_revision_torn_retry(split_sample, tail):
    st, run, out = split_sample
    first, owner, alias = (f"traces/{name}/requests.jsonl" for name in "abc")
    st.put([(first, b'{"lat_s":2,"output_tokens":8}', None)])
    run()
    journal = out / "_parts/journal.jsonl"
    prefix = journal.read_bytes()
    journal.write_bytes(prefix + tail if tail else prefix.rstrip(b"\n"))
    original = journal.read_bytes()
    assert len(prof._read_journal(journal)) == 1
    assert journal.read_bytes() == original
    st.put([(p, b'{"lat_s":1,"output_tokens":8}', None) for p in (owner, alias)])
    for limit in (1, 0):
        rows, _ = run(limit=limit)
        assert [r["status"] for r in rows] == ["ok", "ok", "skipped"]
        raw = journal.read_bytes()
        assert raw.startswith(prefix) and raw.endswith(b"\n")
        assert [json.loads(line)["path"] for line in raw.splitlines()] == [first, owner, alias]
        assert sorted(pq.read_table(out / "requests.parquet")["src"].to_pylist()) == [first, owner]


def test_request_revision_preserves_terminated_lines(tmp_path):
    journal = tmp_path / "journal.jsonl"
    raw = b'bad\n{"path":"ok"}\n'
    journal.write_bytes(raw)
    assert prof._read_journal(journal, repair=True) == [{"path": "ok"}]
    assert journal.read_bytes() == raw


@pytest.mark.parametrize("mode", ["revised", "legacy", "simultaneous"])
def test_request_revision_read_error_is_not_an_owner(split_sample, monkeypatch, mode):
    st, run, out = split_sample
    a, b = (f"traces/{name}/requests.jsonl" for name in "ab")
    data = b'{"lat_s":1,"output_tokens":8}\n'
    st.put([(a, data, None), (b, b'{"lat_s":2,"output_tokens":8}\n' if mode == "revised" else data, None)])
    read = st.read_to_file
    calls = []

    def fail_one(path, target):
        calls.append(path)
        if path == a:
            raise OSError("unavailable")
        return read(path, target)

    monkeypatch.setattr(st, "read_to_file", fail_one)
    rows, _ = run()
    assert [r["status"] for r in rows] == (["error", "ok"] if mode == "revised" else ["error"])
    if mode == "legacy":
        with (out / "_parts/journal.jsonl").open("a") as stream:
            print(json.dumps(dict(rows[0], path=b, status="skipped", reason="duplicate of " + a)), file=stream)
    if mode == "revised":
        st.put([(b, data, None)])
    calls.clear()
    for limit in (1, 0):
        rows, _ = run(exclude=[] if mode == "simultaneous" else [a], limit=limit)
        assert [(r["path"], r["status"]) for r in rows] == [(a, "error"), (b, "ok")]
        assert pq.read_table(out / "requests.parquet")["src"].to_pylist() == [b]
        assert calls == [b]


@pytest.mark.parametrize("status,reason,owns", [
    ("error", "OSError", False), ("error", "duplicate of a", False),
    ("skipped", "duplicate of a", False), ("skipped", "empty", True),
    ("skipped", None, True), ("ok", "duplicate of a", True),
])
def test_request_revision_content_owner(status, reason, owns):
    assert prof._owns_content(dict(status=status, reason=reason)) is owns


def test_terminal_errors_override_initial_http_success(tmp_path):
    cases = [("error:ClientPayloadError", True, False),
             ("\u00a0error:payload", True, False), ("\vbad:503", True, False),
             (" Error:ClientConnectorError", None, False),
             ("bad:503", True, False), ("completed", True, True),
             ("errors", True, True), ("badge", True, True),
             ("error", True, True), ("BAD", True, True),
             ("nonerror:read", True, True), ("notbad:503", True, True),
             ("error:", True, False), ("BAD:", True, False),
             ("other", None, None), (None, True, True)]
    cases.extend((chr(n) + " Error:read", True, False)
                 for n in range(0x3001) if chr(n).isspace())
    cases.append(("\u200berror:read", True, True))
    # Visually similar letters from other scripts are distinct status labels.
    for label in ("err\u043er", "b\u0430d", "\u0435rror", "e\u0440ror", "ｅrror", "ＢＡＤ"):
        cases.append((label + ":x", True, True))
    # Test both sides of the delimiter. A longer label can itself end in a colon.
    for label in ("error", "BAD"):
        for sep in map(chr, range(128)):
            cases.append((label + sep + "x", True, sep != ":"))
            cases.append((label + sep + ":x", True, sep != ":"))
        for suffix in ("ge", "ed", "_1", "-x", "：", "é"):
            cases.append((label + suffix + ":read", True, True))
    parts = tmp_path / "parts"
    parts.mkdir()
    old = [dict(status=s, ok=o) for s, o, _ in cases]
    pq.write_table(pa.Table.from_pylist(old, schema=prof.REQUEST_SCHEMA), parts / "old.parquet")
    out = tmp_path / "requests.parquet"
    prof._requests(str(parts), str(out))
    assert pq.read_table(out)["ok"].to_pylist() == [v for _, _, v in cases]
    restored = pq.read_schema(parts / "old.parquet")
    assert restored == prof.REQUEST_SCHEMA
    prof._concat(str(parts), str(out), restored)
    assert pq.read_table(out)["ok"].to_pylist() == [v for _, _, v in cases]
    for status, ok, expected in cases:
        assert prof.norm_request(dict(lat_ms=3, status=status, ok=ok))["ok"] is expected
    assert prof.norm_request(dict(lat_ms=3, status="error:read", http_status=200))["ok"] is False


def test_terminal_errors_override_status_aliases():
    keys = ("status", "http_status", "http", "job_state", "outcome")
    for i, key in enumerate(keys):
        for text, expected in ((" Error:x", False), ("BAD:", False),
                               ("error-:x", True), ("bad-:x", True),
                               ("err\u043er:x", True), ("b\u0430d:x", True), ("ok", True)):
            for empty in (None, ""):
                # Earlier empty fields are skipped. Later conflicting fields lose.
                fields = dict.fromkeys(keys[:i], empty)
                fields[key] = text
                fields.update(dict.fromkeys(keys[i + 1:], "bad:late" if expected else "ok"))
                for source in ({key: text}, fields):
                    row = prof.norm_request(dict(lat_ms=3, ok=True, **source))
                    assert (row["status"], row["ok"]) == (text, expected), source
        for ok in (False, None):
            row = prof.norm_request(dict(lat_ms=3, ok=ok, **{key: "error:read"}))
            assert row["ok"] is False


def test_terminal_errors_in_every_selected_request_part(tmp_path):
    parts = tmp_path / "requests"
    parts.mkdir()
    out = tmp_path / "requests.parquet"
    selected = set()
    for name in ("a", "b", "inactive"):
        path = parts / (name + ".parquet")
        rows = [dict(src=name, status=status, ok=ok) for status, ok in
                [("error:read", None), ("bad:stream", True), ("200", True), ("pending", None)]]
        pq.write_table(pa.Table.from_pylist(rows, schema=prof.REQUEST_SCHEMA), path)
        if name != "inactive":
            selected.add(str(path))
    assert prof._requests(str(parts), str(out), selected=selected) == 8
    assert [(r["src"], r["ok"]) for r in pq.read_table(out).to_pylist()] == [
        (name, ok) for name in ("a", "b") for ok in (False, False, True, None)]
