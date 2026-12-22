import json
import pytest
from tracedb import Store, LocalBackend
from tracedb import runs


@pytest.fixture
def st(tmp_path):
    return Store(LocalBackend(tmp_path / "bucket"), cache_dir=str(tmp_path / "cache"), name="t")


VLLM_OK = "\n".join([
    "(APIServer pid=7) INFO 03-04 10:00:01 [api_server.py:1] vLLM API server version 0.9.1",
    "(APIServer pid=7) INFO 03-04 10:00:02 [utils.py:1] non-default args: {'model': 'acme/tiny-7b', "
    "'tensor_parallel_size': 2}",
    "(APIServer pid=7) INFO 03-04 10:01:00 [launcher.py:1] Application startup complete.",
    '(APIServer pid=7) INFO 03-04 10:02:00 [h.py:1] 127.0.0.1:1 - "POST /v1/completions HTTP/1.1" 200 OK',
    "(APIServer pid=7) INFO 03-04 10:03:00 [loggers.py:1] Avg generation throughput: 812.5 tokens/s",
    "(APIServer pid=7) INFO 03-04 10:03:00 [launcher.py:1] [shutdown] API server: shutdown triggered",
    "(APIServer pid=7) ERROR 03-04 10:03:00 [async_llm.py:1] vllm.engine.exceptions.EngineDeadError: EngineCore died",
])
BENCH = {"date": "20250304-100300", "backend": "vllm", "model_id": "acme/tiny-7b", "max_concurrency": 32,
         "completed": 64, "failed": 0, "output_throughput": 1234.5, "median_ttft_ms": 88.0}
OOM_LOG = "\n".join([
    "INFO 03-04 11:00:00 [x.py:1] non-default args: {'gpu_memory_utilization': 0.95}",
    "Traceback (most recent call last):",
    "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
])
BOOT_FAIL_LOG = "INFO 03-04 12:00:00 [x.py:1] loading weights\nValueError: unknown architecture FooForCausalLM"
CRASH_LOG = "\n".join([
    "INFO 03-04 13:00:00 [x.py:1] Application startup complete.",
    "ERROR 03-04 13:05:00 [core.py:1] EngineCore encountered a fatal error",
    "RuntimeError: CUDA error: an illegal memory access was encountered",
])


@pytest.fixture
def store(st):
    d = {
        # a served vLLM run with a bench json and a launch command
        "traces/lane-a/20250304-ok-run/server.log": VLLM_OK,
        "traces/lane-a/20250304-ok-run/serve_cmd.txt": "vllm serve acme/tiny-7b --tensor-parallel-size 2 "
                                                       "--max-num-seqs 64 --port 8000",
        "traces/lane-a/20250304-ok-run/IX1k1k_c32.json": json.dumps(BENCH),
        "traces/lane-a/20250304-ok-run/vllm_version.txt": "0.9.1\n",
        "traces/lane-a/20250304-ok-run/env_flags.txt": "VLLM_USE_FOO=1\nHOME=/x\n",
        # raw/ is folded into its parent run dir
        "traces/lane-a/20250304-ok-run/raw/server.log": "extra",
        "traces/lane-a/20250304-ok-run/raw/meta.json": "{}",
        "traces/lane-a/oom-run/server.log": OOM_LOG,
        "traces/lane-a/oom-run/job.txt": "MODEL=acme/tiny-7b\nGPU=h100\n",
        "traces/lane-b/boot-run/server.log": BOOT_FAIL_LOG,
        "traces/lane-b/boot-run/serve_cmd.txt": "vllm serve acme/foo-1b",
        "traces/lane-b/crash-run/server.log": CRASH_LOG,
        # record.json with nested alias keys and no log
        "traces/lane-b/rec-run/record.json": json.dumps({
            "model": "acme/other-3b", "hardware": {"chip": "NVIDIA H200"}, "gpu_name": "NVIDIA H200",
            "workload": {"isl": 2048, "osl": 256, "concurrency": 16}, "engine": "sglang", "n_gpu": 4,
            "t": "2025-03-05T08:00:00Z", "metrics": {"out_tok_s": 999.0, "ttft_ms": 50}}),
        # a compiled-kernel cache dir is not a run
        "traces/lane-b/cache/kern1/meta.json": "{}",
        "traces/lane-b/cache/kern1/kernel.cu": "// k",
        # a dir without markers is not a run
        "traces/lane-c/misc/notes.txt": "hi",
        "elsewhere/x/server.log": "not under the prefix",
    }
    st.put((p, v.encode(), None) for p, v in d.items())
    return st


def rows_by_run(st):
    return {r["run"].rpartition("/")[2]: r for r in runs.build(st, ["traces/"])}


def test_run_dirs_found_folded_and_filtered(store):
    found = runs.find_run_dirs(runs.list_files(store.db, ["traces/"]))
    assert sorted(found) == ["traces/lane-a/20250304-ok-run", "traces/lane-a/oom-run", "traces/lane-b/boot-run",
                             "traces/lane-b/crash-run", "traces/lane-b/rec-run"]
    assert found["traces/lane-a/20250304-ok-run"]["raw/server.log"] == 5
    assert runs.find_run_dirs(runs.list_files(store.db, ["traces/"], ["traces/lane-b/"])).keys() == \
        {"traces/lane-a/20250304-ok-run", "traces/lane-a/oom-run"}


def test_ok_vllm_run(store):
    r = rows_by_run(store)["20250304-ok-run"]
    assert (r["lane"], r["model"], r["n_gpu"], r["engine"], r["engine_version"]) == \
        ("lane-a", "acme/tiny-7b", 2, "vllm", "0.9.1")
    assert (r["isl"], r["osl"], r["concurrency"]) == (1024, 1024, 32)
    assert (r["headline_metric"], r["headline_value"], r["headline_unit"]) == \
        ("IX1k1k_c32.output_throughput", 1234.5, "tok/s")
    assert (r["status"], r["bottleneck"], r["bottleneck_evidence"]) == ("ok", "none_found", None)
    assert r["t_start"] == "2025-03-04T10:00:01Z" and r["t_end"] == "2025-03-04T10:03:00Z"
    assert json.loads(r["levers"])["flags"] == ["--tensor-parallel-size=2", "--max-num-seqs=64"]
    assert json.loads(r["levers"])["env"] == {"VLLM_USE_FOO": "1"}
    assert json.loads(r["metrics"])["IX1k1k_c32.median_ttft_ms"] == {"value": 88.0, "unit": "ms"}
    assert r["files"] == 7 and json.loads(r["run_json"])["model"] == "acme/tiny-7b"


def test_failure_classes(store):
    rows = rows_by_run(store)
    oom = rows["oom-run"]
    assert (oom["bottleneck"], oom["status"], oom["model"], oom["chip"]) == ("oom", "failed", "acme/tiny-7b", "h100")
    assert "CUDA out of memory" in oom["bottleneck_evidence"]
    boot = rows["boot-run"]
    assert (boot["bottleneck"], boot["status"]) == ("boot_fail", "failed")
    assert boot["bottleneck_evidence"].startswith("ValueError: unknown architecture")
    crash = rows["crash-run"]
    assert (crash["bottleneck"], crash["status"]) == ("crash", "failed")
    assert "illegal memory access" in crash["bottleneck_evidence"]


def test_record_field_variants(store):
    r = rows_by_run(store)["rec-run"]
    assert (r["model"], r["chip"], r["n_gpu"], r["engine"]) == ("acme/other-3b", "h200", 4, "sglang")
    assert (r["isl"], r["osl"], r["concurrency"]) == (2048, 256, 16)
    assert (r["headline_metric"], r["headline_value"]) == ("out_tok_s", 999.0)
    assert (r["t_start"], r["status"]) == ("2025-03-05T08:00:00Z", "ok")


def test_bad_files_never_crash(st):
    st.put([("traces/l/bad/record.json", b"{not json", None), ("traces/l/bad/server.log", b"\xff\xfe\x00junk", None)])
    (r,) = runs.build(st, ["traces/"])
    assert (r["run"], r["status"], r["bottleneck"]) == ("traces/l/bad", "failed", "boot_fail")


def test_chip_and_model_parsing():
    assert runs.chip_of("NVIDIA H100 80GB HBM3") == "h100"
    assert runs.chip_of("AMD Instinct MI355X") == "mi355x"
    assert runs.chip_of("x-8xh200-run") == "h200"
    assert runs.chip_of("NVIDIA RTX PRO 6000 Blackwell") == "rtx-pro-6000"
    assert runs.chip_of("cuda") is None
    assert runs.model_of("/data/hf/models--acme--tiny-7b/snapshots/" + "a" * 40) == "acme/tiny-7b"
    assert runs.model_from_path("traces/l/20250101-llama3-8b-fp8-1x-h100") == "llama3-8b-fp8"


def test_parquet_roundtrip(store, tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    out = runs.write_parquet(runs.build(store, ["traces/"]), str(tmp_path / "o" / "runs.parquet"))
    t = pq.read_table(out)
    assert t.num_rows == 5 and t.column_names == [n for n, _ in runs.COLUMNS]
    assert sorted(t.column("bottleneck").to_pylist()) == ["boot_fail", "crash", "none_found", "none_found", "oom"]


# Headline number, kind and unit for servers whose throughput is not output tokens (images, action chunks,
# one request's decode rate, MLPerf result tokens).
HL_SERVED = '127.0.0.1:1 - "POST /v1/completions HTTP/1.1" 200 OK'


def hl_row(blobs):
    files = {rel: len(b) for rel, b in blobs.items()}
    return runs.summarize("lab/lane/run1", files, {k: v.encode() for k, v in blobs.items()})


def hl_head(metrics, **extra):
    r = hl_row({"server.log": "Application startup complete.\n" + HL_SERVED + "\n",
                "record.json": json.dumps({"metrics": metrics}), **extra})
    return r["headline_metric"], r["headline_value"], r["headline_unit"], r["headline_kind"]


@pytest.mark.parametrize("name,kind", [
    ("bench.c1.images_per_s", "images_s"), ("images_per_s", "images_s"),
    ("r1.chunks_per_s", "chunks_s"), ("chunks_per_s", "chunks_s"),
    ("serve.predicted_per_second", "user_tok_s"), ("predicted_per_second", "user_tok_s"),
    ("result_tokens_per_second", "out_tok_s"),
    ("images_per_sx", "out_tok_s"), ("chunks_per_sx", "out_tok_s"), ("predicted_per_secondx", "out_tok_s"),
    ("bench.request_throughput", "req_s"), ("bench.total_token_throughput", "total_tok_s"),
    ("gsm8k.median_decode_tok_s", "user_tok_s"), ("median_decode_tok_s", "user_tok_s"),
    ("r.c8.per_req_decode_tok_s_median", "user_tok_s"), ("r.c8.tok_weighted_decode_tok_s", "user_tok_s"),
    ("user_tok_s", "user_tok_s"), ("bench.user_tok_s", "user_tok_s"),
    ("datasets.gsm8k.decode_tok_s", "out_tok_s"), ("three_gpu.decode_tok_s_median", "out_tok_s"),
    ("r.c8.agg_out_tok_s", "out_tok_s"), ("xuser_tok_s", "out_tok_s"), ("xmedian_decode_tok_s", "out_tok_s"),
    ("gsm8k_median_decode_tok_s", "user_tok_s"), ("user_tok_s_p99", "out_tok_s"), ("x:user_tok_s", "out_tok_s"),
])
def test_headline_kind_per_unit(name, kind):
    assert runs.headline_kind(name) == kind


@pytest.mark.parametrize("name,unit", [
    ("bench.c1.images_per_s", "images/s"), ("r1.chunks_per_s", "chunks/s"),
    ("result_tokens_per_second", "tok/s"), ("serve.predicted_per_second", "tok/s"),
    ("x_tokens_per_s", "tok/s"), ("e2e_p50_s", "s"), ("images_per_sx", ""), ("chunks_per_sx", ""),
    ("tokens_per_secondx", ""), ("predicted_per_secondx", ""),
])
def test_unit_per_suffix(name, unit):
    assert runs._unit(name) == unit


@pytest.mark.parametrize("key,kind,unit", [
    ("bench.c1.images_per_s", "images_s", "images/s"),
    ("r1.chunks_per_s", "chunks_s", "chunks/s"),
    ("serve.predicted_per_second", "user_tok_s", "tok/s"),
    ("result_tokens_per_second", "out_tok_s", "tok/s"),
])
def test_each_unit_alone_becomes_the_headline(key, kind, unit):
    assert hl_head({key: 2.5, "bench.e2e_p50_s": 9.0}) == (key, 2.5, unit, kind)


def test_token_throughput_outranks_the_new_units():
    assert hl_head({"bench.c1.images_per_s": 50.0, "out_tok_s": 3.0})[0] == "out_tok_s"
    assert hl_head({"result_tokens_per_second": 50.0, "log.gen_throughput_max": 3.0})[0] == "log.gen_throughput_max"


def test_new_units_rank_in_listed_order():
    m = {"chunks_per_s": 9.0, "images_per_s": 8.0, "predicted_per_second": 7.0, "result_tokens_per_second": 6.0}
    assert hl_head(m)[0] == "result_tokens_per_second"
    del m["result_tokens_per_second"]
    assert hl_head(m)[0] == "predicted_per_second"
    del m["predicted_per_second"]
    assert hl_head(m)[0] == "images_per_s"


def test_best_load_of_a_result_jsonl_is_the_headline():
    lines = [{"load": "c1", "images_per_s": 0.97}, {"load": "c4", "images_per_s": 3.1}, {"load": "c8", "images_per_s": 0}]
    r = hl_row({"server.log": "Application startup complete.\n" + HL_SERVED + "\n",
                "bench.jsonl": "\n".join(json.dumps(o) for o in lines)})
    assert (r["headline_metric"], r["headline_value"], r["headline_kind"]) == ("bench.c4.images_per_s", 3.1, "images_s")


def test_model_key_and_headline_kind():
    assert runs.model_key("acme/Tiny-7B-FP8") == "tiny-7b-fp8"
    assert runs.model_key("tiny-7b-fp8") == "tiny-7b-fp8"
    assert runs.model_key(None) is None
    assert runs.headline_kind("bench.total_token_throughput") == "total_tok_s"
    assert runs.headline_kind("bench.output_throughput") == "out_tok_s"
    assert runs.headline_kind("bench.request_throughput") == "req_s"
