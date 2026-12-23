"""Status, bottleneck and field rules of tracedb.runs.summarize, one behaviour per test (each one kills a mutant
that the first suite left alive)."""
import json
import pytest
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


# Non-LLM servers (diffusers, VLA, STT, MLPerf) print no OpenAI access lines; their success sits in the harness log
# and the result jsonl. Each test is one such run that used to be filed failed/boot_fail.
DIFF_BOOT = '{"event": "ready", "arm": "A1", "boot_s": 29.45}'
LOAD = '{"kind": "load", "load": "c1", "calls": 24, "ok": 24, "errors": 0, "images_per_s": 0.97, "e2e_p50_s": 1.03}'
CALL = '{"kind": "call", "load": "c1", "ok": true, "e2e_s": 1.03}'


def test_result_jsonl_with_ok_calls_is_served():
    r = row({"server.log": "Loading pipeline components...\n" + DIFF_BOOT, "bench.jsonl": LOAD + "\n" + CALL})
    assert (r["status"], r["bottleneck"]) == ("ok", "none_found")
    m = json.loads(r["metrics"])
    assert m["bench.c1.images_per_s"]["value"] == 0.97 and m["bench.c1.ok"]["value"] == 24
    assert "bench.c1.e2e_s" not in m  # per-call lines are summed by the load line, not filed


def test_result_jsonl_with_zero_ok_is_not_served():
    zero = LOAD.replace('"ok": 24', '"ok": 0').replace('"images_per_s": 0.97', '"images_per_s": 0')
    r = row({"server.log": "Loading pipeline components...\n" + DIFF_BOOT, "bench.jsonl": zero})
    assert r["status"] != "ok"


def test_job_log_result_line_is_served():
    r = row({"server.log": "Loading weights\n" + DIFF_BOOT, "job.log": "ready after 32 s\n" + LOAD})
    assert r["status"] == "ok"


def test_steps_log_ok_count_is_served():
    r = row({"server.log": "arm_ctl: started", "steps.log": '{"connections": 128, "ok": 128, "errors": 0}'})
    assert r["status"] == "ok"


def test_mlperf_completed_successfully_is_served():
    r = row({"server.log": "loading", "client.log": "Result is : VALID\nTEST COMPLETED SUCCESSFULLY"})
    assert r["status"] == "ok"


def test_per_second_metric_is_served():
    r = row({"server.log": "loading", "summary.json": json.dumps({"result_tokens_per_second": 1234.5})})
    assert r["status"] == "ok"


def test_ok_true_health_reply_is_not_served():
    r = row({"server.log": 'Loading\nGET /health 200 {"ok": true}'})
    assert r["status"] == "failed"


def test_ready_event_then_crash_is_a_crash_not_boot_fail():
    r = row({"server.log": DIFF_BOOT + "\nTraceback (most recent call last):\nRuntimeError: boom"})
    assert (r["status"], r["bottleneck"]) == ("failed", "crash")


def test_harness_ready_lines_mean_ready():
    for line in ("[abx.serve] ready on :8000", "serve-hold: ready=1 after 37s", "ready after 32 s"):
        r = row({"server.log": line + "\nRuntimeError: boom"})
        assert r["bottleneck"] == "crash", line


def test_result_jsonl_is_read_from_the_top():
    reqs = runs.plan_reads({"bench.jsonl": 10 << 20, "sub/x/bench.jsonl": 5})
    assert reqs == [("bench.jsonl", 0, runs.BENCH_CAP)]


# Exact key filter for result jsonl lines: every alternative of the pattern, each anchor and each quantifier.
FILED = ("images_per_s", "result_tokens_per_second", "out_tok_s", "img_throughput_avg", "ok", "errors", "calls",
         "e2e_p50_s", "p9_s", "lat_p99_ms", "p5_ms")
NOT_FILED = ("", "img_per_s_avg", "xper_s", "images_per_sec", "per_second_x", "tok_s_x", "tok_sx", "not_ok",
             "ok_frac", "xok", "errors_x", "xerrors", "calls_x", "ncalls", "p_s", "xp_s", "p50_sx", "pa_s", "p_ms",
             "xp_ms", "p50_msx", "pa_ms", "p50", "e2e_s", "boot_s")


def jsonl_metrics(*lines, name="bench.jsonl"):
    return json.loads(row({"server.log": "loading", name: "\n".join(lines)})["metrics"])


def test_result_jsonl_key_filter_is_exact():
    m = jsonl_metrics(json.dumps({k: 7 for k in FILED + NOT_FILED}))
    assert sorted(k for k in m if k.startswith("bench.")) == sorted("bench." + k for k in FILED)


def test_result_jsonl_skips_bools_and_strings():
    m = jsonl_metrics(json.dumps({"ok": True, "errors": "0", "calls": 3}))
    assert [k for k in m if k.startswith("bench.")] == ["bench.calls"]


def test_result_jsonl_tag_order_and_types():
    m = jsonl_metrics(json.dumps({"phase": "p", "set": "s", "name": "n", "load": "c4", "calls": 1}),
                      json.dumps({"phase": "warm", "set": "s2", "name": "n2", "calls": 2}),
                      json.dumps({"phase": "warm", "set": "s3", "calls": 3}),
                      json.dumps({"phase": "hot", "calls": 4}),
                      json.dumps({"load": 8, "calls": 5}),
                      json.dumps({"load": ["x"], "name": 1.5, "calls": 6}))
    got = {k: v["value"] for k, v in m.items() if k.startswith("bench.")}
    assert got == {"bench.c4.calls": 1, "bench.n2.calls": 2, "bench.s3.calls": 3, "bench.hot.calls": 4,
                   "bench.8.calls": 5, "bench.calls": 6}


def test_result_jsonl_alone_is_read_and_named_by_its_file():
    for name in ("serve.jsonl", "results.jsonl", "bench.jsonl"):  # the only file, so it also sorts last
        r = row({name: json.dumps({"load": "c1", "ok": 3, "calls": 3})})
        assert json.loads(r["metrics"])[name.split(".")[0] + ".c1.ok"]["value"] == 3, name
        assert r["status"] == "ok", name


def test_result_jsonl_skipped_lines_before_kept_ones():
    call = '{"kind": "call", "load": "cx", "ok": 1, "calls": 1}'
    m = jsonl_metrics(call, "not json", "{not json", "[1, 2]", "", LOAD, call)
    assert m["bench.c1.ok"]["value"] == 24 and m["bench.c1.calls"]["value"] == 24
    assert not any(k.startswith("bench.cx") for k in m)


def test_other_files_sorted_before_the_jsonl_do_not_stop_it():
    r = row({"server.log": "loading", "arm.json": "{}", "DONE": "", "bench.jsonl": LOAD})
    assert json.loads(r["metrics"])["bench.c1.ok"]["value"] == 24
    assert r["status"] == "ok"


def test_non_jsonl_file_lines_are_not_parsed_as_results():
    r = row({"server.log": "loading", "meta.json": LOAD})
    assert not any(k.startswith("meta.c1") for k in json.loads(r["metrics"]))


def test_result_jsonl_reads_200_lines():
    lines = ['{"kind": "call"}'] * 199 + ['{"load": "a", "ok": 1}', '{"load": "b", "ok": 1}']
    m = jsonl_metrics(*lines)
    assert "bench.a.ok" in m and "bench.b.ok" not in m


def test_result_jsonl_one_level_down_is_read_whole_when_small():
    reqs = runs.plan_reads({"sub/serve.jsonl": 5, "results.jsonl": runs.BENCH_CAP + 1, "a/b/results.jsonl": 5,
                            "weights.bin": 5, "sub/notes.bin": 5})
    assert sorted(reqs) == [("results.jsonl", 0, runs.BENCH_CAP), ("sub/serve.jsonl", 0, 5)]


def test_served_metric_pattern_edges():
    yes = ("completed", "x.completed", "out_tok_s_avg", "img_throughput", "images_per_s", "tokens_per_second",
           )
    no = ("ok", "bench.c1.ok", "steps_ok", "completed_x", "img_per_s_avg", "per_second_x", "okay", "book", "ok_frac", "x:ok", "tok", "e2e_s", "x_", "x.", "")
    assert [k for k in yes if not runs.SERVED_METRIC.search(k)] == []
    assert [k for k in no if runs.SERVED_METRIC.search(k)] == []


@pytest.mark.parametrize("name", ["completed", "tokens_per_second", "images_per_s", "mean_output_throughput_tokens_per_s",
                                  "out_tok_s_avg", "img_throughput"])
@pytest.mark.parametrize("junk", ["\n", "\r", "\t", "\x00", "\u2028", "\x85", "\nx", "\r\n"])
def test_served_metric_name_with_a_control_character_is_not_served(name, junk):
    k = name + junk
    assert not runs.served_metric(k)
    assert runs.served_metric(name)
    for blob in ({"summary.json": json.dumps({k: 1234.5})},
                 {"results.jsonl": json.dumps({"ok": 3, "x" + k: 5.0})}):
        assert row({"server.log": "loading", **blob})["status"] != "ok", (blob, k)
    ok = [{"summary.json": json.dumps({name: 1234.5})}]
    if name not in ("completed", "out_tok_s_avg"):  # the results.jsonl rate filter files only these ends
        ok.append({"results.jsonl": json.dumps({"ok": 3, "x" + name: 5.0})})
    for blob in ok:
        assert row({"server.log": "loading", **blob})["status"] == "ok", blob


@pytest.mark.parametrize("src", ["summary.json", "results.jsonl"])
@pytest.mark.parametrize("cc", ["\n", "\t", "\x00", "\r", "\u2028"])
def test_headline_key_with_an_embedded_control_character_is_not_served(src, cc):
    k = "x" + cc + "out_tok_s"
    r = row({"server.log": "loading", src: json.dumps({k: 25})})
    assert (r["status"], r["headline_metric"]) == ("failed", None), (r["status"], r["headline_metric"])
    r = row({"server.log": "loading", src: json.dumps({"x_out_tok_s": 25})})
    assert (r["status"], r["headline_metric"]) == ("ok", ("results." if src == "results.jsonl" else "") + "x_out_tok_s")


def test_served_metric_pattern_end_anchors_skip_a_trailing_newline():
    for k in ("completed\n", "x.completed\n", "images_per_s\n", "tokens_per_second\n"):
        assert not runs.SERVED_METRIC.search(k), repr(k)
    assert not runs.served_metric("x.tok_s_failed") and not runs.served_metric("throughput_errors")


def test_served_metric_counts_any_positive_value():
    def status(v):
        return row({"server.log": "loading", "summary.json": json.dumps({"result_tokens_per_second": v})})["status"]
    assert (status(0.5), status(0)) == ("ok", "failed")


def test_served_ok_count_forms():
    for line in ('{"ok":5, "calls": 5}', '{"successful_requests": 3}', '{"num_completed_requests":  12}',
                 "test completed successfully"):
        assert row({"server.log": "Loading\n" + line})["status"] == "ok", line
    for line in ('{"ok":5}', '{"OK": 2, "calls": 2}', '{"ok": 0}', '{"successful_requests": 0}', '{"num_completed_requests": 0}', '{"not_ok": 4}'):
        assert row({"server.log": "Loading\n" + line})["status"] == "failed", line


def test_ready_pattern_word_edges():
    for line in ('{"event":"ready"}', '{"event":   "ready", "x": 1}', '{"EVENT": "READY"}', "[svc] ready",
                 "x ready=1 y", "ready after 9", "Ready After 9"):
        assert row({"server.log": line + "\nRuntimeError: boom"})["bottleneck"] == "crash", line
    for line in ('{"event": "readying"}', "[svc] readyz", "xready=1", "ready=10", "already after 9", "ready after x"):
        assert row({"server.log": line + "\nRuntimeError: boom"})["bottleneck"] == "boot_fail", line


# An "ok" anywhere is not served work: only a result load line (int ok > 0, a load key, no error) counts.
CRASH_ROW = ("failed", "boot_fail")
CRASH = "Loading weights\nRuntimeError: Engine core initialization failed. See root cause above.\n"


def test_crash_alone_is_a_failed_boot():
    r = row({"server.log": CRASH})
    assert (r["status"], r["bottleneck"]) == CRASH_ROW


def test_crash_with_boot_ok_or_slo_ok_files_stays_a_crash():
    for extra in ({"boot.json": json.dumps({"boot_ok": 1})}, {"boot.json": json.dumps({"boot": {"ok": 1}})},
                  {"summary.json": json.dumps({"ttft_slo_ok": 1, "completed": 0})}):
        r = row({"server.log": CRASH, **extra})
        assert (r["status"], r["bottleneck"]) == CRASH_ROW, extra


def test_crash_with_health_ok_or_error_ok_line_stays_a_crash():
    for log in ('{"ok": 1}', 'health: {"ok": 1}', '{"ok": 1, "error": "connection refused"}',
                '{"ok": 1, "calls": 3, "error": "connection refused"}'):
        r = row({"server.log": CRASH, "job.log": log})
        assert (r["status"], r["bottleneck"]) == CRASH_ROW, log


def test_load_ok_needs_int_count_load_key_and_no_error():
    assert all(runs.load_ok({"ok": 1, k: 0}) for k in runs.LOAD_KEYS)
    assert runs.LOAD_KEYS == ("calls", "connections", "requests", "errors")
    for o in ({"ok": 1}, {"ok": 0, "calls": 1}, {"ok": True, "calls": 1}, {"ok": 1.5, "calls": 1}, {"ok": "3", "calls": 1},
              {"ok": 1, "calls": 1, "error": "x"}, {"ok": -1, "calls": 1}, {"calls": 1}):
        assert not runs.load_ok(o), o
    assert runs.load_ok({"ok": 1, "calls": 1, "error": ""}) and runs.load_ok({"ok": 1, "calls": 1, "error": None})


def test_log_load_ok_reads_prefixed_lines_and_skips_the_rest():
    assert runs.log_load_ok('noise\n[bench] {"ok": 2, "calls": 2}\n')
    assert runs.log_load_ok('{"ok": 0, "calls": 2}\n{"ok": 2, "calls": 2}')
    for t in ("", '"ok" no brace', '{"ok": 2, "calls": 2', '["ok", 2]', '"ok": 2 {"calls": 2}', '{"OK": 2, "calls": 2}',
              '{"ok": 2,\n"calls": 2}'):
        assert not runs.log_load_ok(t), t


def test_result_jsonl_non_object_lines_are_skipped():
    m = jsonl_metrics('[{"calls": 9}]', "7", '"calls"', "null", json.dumps({"calls": 3}))
    assert [k for k in m if k.startswith("bench.")] == ["bench.calls"]
    r = row({"server.log": "loading", "bench.jsonl": '[{"ok": 5, "calls": 5}]\n{"ok": 0, "calls": 0}'})
    assert r["status"] != "ok"
    r = row({"server.log": "loading", "bench.jsonl": ' {"ok": 5, "calls": 5}'})
    assert r["status"] == "ok"


def test_log_load_ok_edges():
    assert runs.log_load_ok('{"ok": 2, "calls": 2}')  # the first line counts too
    assert runs.log_load_ok('[x] "ok" 7') is False  # no object on an "ok" line: skipped, not a crash
    assert runs.log_load_ok('{"\\u006fk": 2, "calls": 2, "note": "okay"}') is False  # only a literal "ok" key is read
    assert runs.load_ok({"ok": 1, "calls": None})  # the load key needs to be present, not set


def test_result_jsonl_later_lines_do_not_undo_an_ok_load_line():
    r = row({"server.log": "loading", "bench.jsonl": '{"ok": 5, "calls": 5}\n{"ok": 0, "calls": 0}\n{"phase": "end"}'})
    assert r["status"] == "ok"


def test_headline_metric_alone_is_served():
    assert not runs.SERVED_METRIC.search("capacity_rps")
    r = row({"server.log": "loading", "summary.json": json.dumps({"capacity_rps": 2.5})})
    assert (r["headline_metric"], r["status"]) == ("capacity_rps", "ok")


def test_failed_work_rates_are_not_served():
    for k in ("errors_per_s", "error_rate_per_s", "failed_per_s", "rejected_per_second", "timeouts_per_s",
              "dropped_tok_s", "aborted_throughput", "load.err_per_s"):
        assert runs.NOT_SERVED_METRIC.search(k), k
        r = row({"server.log": "loading", "summary.json": json.dumps({k: 3.0})})
        assert r["status"] == "failed", k
    for k in ("inferred_tok_s", "interrupt_free_per_s", "terror_per_s", "dropout_rate"):
        assert not runs.NOT_SERVED_METRIC.search(k), k  # a word inside a segment is not a failure count


def test_rates_of_a_load_line_that_served_nothing_are_not_served():
    r = row({"server.log": "loading", "bench.jsonl": '{"ok": 0, "calls": 9, "calls_per_s": 4.5}'})
    assert r["status"] == "failed"
    assert json.loads(r["metrics"])["bench.calls_per_s"]["value"] == 4.5  # still filed, just not counted as served
    r = row({"server.log": "loading", "bench.jsonl": '{"ok": -1, "errors": 9, "tok_s": 4.5}'})
    assert r["status"] == "failed"


def test_zero_ok_without_a_load_key_or_with_a_float_count_still_counts_its_rate():
    for line in ('{"ok": 0, "tok_s": 4.5}', '{"ok": 0.0, "calls": 9, "tok_s": 4.5}', '{"ok": 3, "calls": 3, "tok_s": 4.5}'):
        assert row({"server.log": "loading", "bench.jsonl": line})["status"] == "ok", line


def test_idle_rate_does_not_hide_a_served_rate_filed_first():
    r = row({"server.log": "loading", "bench.jsonl": '{"name": "a", "tok_s": 4.5}\n{"name": "a", "ok": 0, "calls": 1, "tok_s": 0.5}'})
    assert r["status"] == "ok"  # the first value of bench.a.tok_s (4.5, a line with no ok) is the one kept
    r = row({"server.log": "loading", "bench.jsonl": '{"name": "a", "ok": 0, "calls": 1, "tok_s": 0.5}\n{"name": "a", "tok_s": 4.5}'})
    assert r["status"] == "failed"  # the kept value is the idle one


def test_idle_rate_in_one_set_does_not_hide_another_set():
    r = row({"server.log": "loading", "bench.jsonl": '{"set": "a", "ok": 0, "calls": 1, "tok_s": 0.5}\n{"set": "b", "tok_s": 4.5}'})
    assert r["status"] == "ok"


def test_failed_or_idle_rate_is_never_the_headline():
    r = row({"server.log": "loading", "summary.json": json.dumps({"dropped_tok_s": 9.0, "out_tok_s": 2.0})})
    assert (r["headline_metric"], r["headline_value"]) == ("out_tok_s", 2.0)
    r = row({"server.log": "loading", "bench.jsonl": '{"set": "a", "ok": 0, "calls": 1, "tok_s": 9.0}\n{"set": "b", "tok_s": 2.0}'})
    assert (r["headline_metric"], r["headline_value"]) == ("bench.b.tok_s", 2.0)


def test_rate_of_a_load_line_that_served_one_call_is_the_headline():
    r = row({"server.log": "loading", "bench.jsonl": '{"ok": 1, "calls": 1, "tok_s": 4.5}'})
    assert (r["status"], r["headline_metric"], r["headline_value"]) == ("ok", "bench.tok_s", 4.5)


def test_a_present_but_unset_load_key_still_marks_an_ok_0_line_idle():
    r = row({"server.log": "loading", "bench.jsonl": '{"ok": 0, "calls": null, "tok_s": 4.5}'})
    assert (r["status"], r["headline_metric"]) == ("failed", None)


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", '"x"', "null"])
def test_an_idle_line_that_files_no_rate_does_not_hide_a_later_served_rate(bad):
    r = row({"server.log": "loading", "bench.jsonl": '{"ok": 0, "calls": 9, "tok_s": %s}\n{"tok_s": 3}' % bad})
    assert (r["status"], r["headline_metric"], r["headline_value"]) == ("ok", "bench.tok_s", 3.0)


@pytest.mark.parametrize("tag", ['"set": "drop"', '"name": "timeouts"', '"load": "errors"', '"phase": "fail"',
                                 '"set": "a.rejected"'])
def test_a_failure_word_in_a_set_or_load_tag_does_not_hide_its_rate(tag):
    r = row({"server.log": "loading", "bench.jsonl": '{%s, "calls": 5, "ok": 5, "tok_s": 50}' % tag})
    assert r["status"] == "ok"
    assert r["headline_value"] == 50.0 and r["headline_metric"].endswith(".tok_s")
    r = row({"server.log": "loading", "bench.jsonl": '{%s, "tok_s": 50}' % tag})
    assert (r["status"], r["headline_value"]) == ("ok", 50.0)


@pytest.mark.parametrize("k", ["ERRORS_per_s", "Failed_tok_s", "load.DROPPED_throughput"])
def test_an_upper_case_failure_rate_is_not_served(k):
    assert runs.not_served(k)
    r = row({"server.log": "loading", "summary.json": json.dumps({k: 3.0})})
    assert (r["status"], r["headline_metric"]) == ("failed", None)


def test_not_served_reads_only_the_last_part_of_the_key():
    assert not runs.not_served("bench.drop.tok_s") and not runs.not_served("errors.tok_s")
    assert runs.not_served("bench.ok.errors_per_s") and runs.not_served("errors_per_s")


@pytest.mark.parametrize("v, status", [(1, "ok"), (0.5, "ok"), (0, "failed")])
def test_one_completed_request_alone_is_served(v, status):
    r = row({"server.log": "loading", "summary.json": json.dumps({"completed": v})})
    assert (r["status"], r["headline_metric"]) == (status, None)
