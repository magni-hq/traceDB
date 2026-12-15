"""Status, bottleneck and field rules of tracedb.runs.summarize, one behaviour per test (each one kills a mutant
that the first suite left alive)."""
import json
from tracedb import runs

SERVED = '127.0.0.1:1 - "POST /v1/completions HTTP/1.1" 200 OK'
BENCH = json.dumps({"completed": 64, "failed": 0, "output_throughput": 1234.5})


def row(blobs):
    files = {rel: len(b) for rel, b in blobs.items()}
    return runs.summarize("lab/lane/run1", files, {k: v.encode() for k, v in blobs.items()})


def served(log, **extra):
    return row({"server.log": "Application startup complete.\n" + SERVED + "\n" + log, "bench_c32.json": BENCH, **extra})


def test_twenty_preemption_lines_mean_kv_preempt():
    r = served("\n".join(["WARNING Sequence group 1 is preempted by recompute"] * 20))
    assert (r["status"], r["bottleneck"]) == ("ok", "kv_preempt")
    assert r["bottleneck_evidence"].startswith("20 preemption lines")


def test_nineteen_preemption_lines_are_not_a_bottleneck():
    r = served("\n".join(["WARNING Sequence group 1 is preempted by recompute"] * 19))
    assert r["bottleneck"] == "none_found"


def test_compile_dominating_boot_is_the_bottleneck():
    r = served("INFO torch.compile takes 90.0 s in total\n"
               "INFO init engine (profile, create kv cache, warmup model) took 120.0 seconds")
    assert r["bottleneck"] == "compile"
    assert r["bottleneck_evidence"].startswith("compile 90s of boot 120s")


def test_short_compile_is_not_the_bottleneck():
    r = served("INFO torch.compile takes 50.0 s in total\n"
               "INFO init engine (profile, create kv cache, warmup model) took 60.0 seconds")
    assert r["bottleneck"] == "none_found"


def test_fatal_error_after_serving_is_a_crash_and_partial():
    r = served("ERROR RuntimeError: CUDA error: an illegal memory access was encountered")
    assert (r["status"], r["bottleneck"]) == ("partial", "crash")


def test_oom_after_serving_is_partial():
    r = served("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")
    assert (r["status"], r["bottleneck"]) == ("partial", "oom")


def test_oom_words_inside_an_args_line_are_ignored():
    r = served("INFO non-default args: {'note': 'retry on CUDA out of memory'}")
    assert (r["status"], r["bottleneck"]) == ("ok", "none_found")


def test_secret_env_vars_are_dropped_from_levers():
    r = served("", **{"env.txt": "VLLM_API_KEY=abc\nVLLM_USE_V1=1\nHF_TOKEN=x\nNCCL_AUTH_TOKEN=y\n"})
    assert json.loads(r["levers"])["env"] == {"VLLM_USE_V1": "1"}
    assert "abc" not in r["run_json"]


def test_nonzero_rc_without_headline_is_failed_even_with_served_requests():
    r = row({"server.log": "Application startup complete.\n" + SERVED, "DONE": "rc=1"})
    assert r["status"] == "failed"


def test_end_before_start_is_dropped():
    r = row({"start.txt": "2026-03-04T12:00:00Z", "end.txt": "2026-03-04T11:00:00Z", "job.txt": "x"})
    assert r["t_start"] == "2026-03-04T12:00:00Z" and r["t_end"] is None


def test_engine_command_without_parallel_flag_means_one_gpu():
    assert row({"serve_cmd.txt": "vllm serve acme/tiny-7b --port 8000"})["n_gpu"] == 1
    assert row({"serve_cmd.txt": "python run.py --port 8000"})["n_gpu"] is None


def test_big_log_is_read_as_head_and_tail():
    size = runs.HEAD + runs.TAIL + 1
    assert [r for r in runs.plan_reads({"server.log": size})] == \
        [("server.log", 0, runs.HEAD), ("server.log", size - runs.TAIL, size)]
    small = runs.HEAD + runs.TAIL
    assert runs.plan_reads({"server.log": small}) == [("server.log", 0, small)]


def test_summarizer_error_gives_a_minimal_row(monkeypatch):
    class St:
        def read_many(self, reqs, max_bytes=-1):
            return {}

    def boom(run, files, blobs):
        if run.endswith("bad"):
            raise ValueError("odd run")
        return {"run": run, "status": "ok"}
    monkeypatch.setattr(runs, "summarize", boom)
    rows = runs.summarize_runs(St(), {"lab/lane/good": {"job.txt": 1}, "lab/lane/bad": {"job.txt": 1, "x": 2}})
    bad = next(r for r in rows if r["run"].endswith("bad"))
    assert len(rows) == 2
    assert (bad["lane"], bad["status"], bad["bottleneck"], bad["files"]) == ("lane", "partial", "none_found", 2)
    assert bad["bottleneck_evidence"] == "summarizer error: ValueError: odd run"


def compile_boot(comp, boot=None):
    log = f"INFO torch.compile takes {comp} s in total"
    if boot is not None:
        log += f"\nINFO init engine (profile, create kv cache, warmup model) took {boot} seconds"
    return served(log)["bottleneck"]


def test_compile_of_exactly_sixty_seconds_is_the_bottleneck():
    assert compile_boot(60.0, 120.0) == "compile"
    assert compile_boot(59.9, 110.0) == "none_found"


def test_compile_must_be_half_of_boot():
    assert compile_boot(61.0, 122.0) == "compile"
    assert compile_boot(61.0, 122.2) == "none_found"


def test_compile_without_a_boot_time_needs_two_minutes():
    assert compile_boot(120.0) == "compile"
    assert compile_boot(119.9) == "none_found"


FATAL_AFTER_STOP = "INFO Shutting down\nERROR RuntimeError: CUDA error: an illegal memory access was encountered"


def test_error_after_shutdown_of_a_served_run_is_not_its_bottleneck():
    r = served(FATAL_AFTER_STOP)
    assert (r["status"], r["bottleneck"]) == ("ok", "none_found")


def test_error_after_shutdown_of_an_unserved_run_is_a_crash():
    r = row({"server.log": "Application startup complete.\n" + FATAL_AFTER_STOP})
    assert r["bottleneck"] == "crash"


def test_reported_boot_pairs_engine_total_with_longest_worker():
    prefix = "init engine (profile, create kv cache, warmup model) took "
    log = ("Graph capturing finished in 12 secs\n" + prefix + "95 s (compilation: 93 s)\n"
           + prefix + "120.25 s (compilation: 72.5 s)\n" + prefix + "40 s (compilation: 5 s)")
    assert runs._longest_boot(log)[1] == "120.25"
    r = served(log)
    metrics = json.loads(r["metrics"])
    assert metrics["log.boot_s"] == {"value": 120.25, "unit": "s"}
    assert metrics["log.compile_s"] == {"value": 72.5, "unit": "s"}
    assert r["bottleneck"] == "compile"
    assert "compilation: 72.5 s" in r["bottleneck_evidence"]


def test_reported_boot_zero_and_legacy_fallback():
    prefix = "init engine (profile, create kv cache, warmup model) took "
    phase = "INFO torch.compile takes 90.0 s in total\n"
    for suffix in ["seconds", "s"]:
        r = served(phase + prefix + "125 " + suffix)
        assert "torch.compile takes" in r["bottleneck_evidence"]
        assert json.loads(r["metrics"])["log.boot_s"]["value"] == 125
    assert runs._longest_boot(prefix + "100 steps") is None
    r = served(phase + prefix + "125 s (compilation: 0 s)")
    assert json.loads(r["metrics"])["log.compile_s"]["value"] == 0
    assert r["bottleneck"] == "none_found"
    assert "torch.compile takes" in served("torch.compile takes 125 s in total")["bottleneck_evidence"]
    assert "log.compile_s" not in json.loads(served(prefix + "125 s")["metrics"])
