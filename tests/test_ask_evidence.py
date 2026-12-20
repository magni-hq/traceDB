import pytest
from test_ask_serve import A


def test_excerpt_render_cites_quantity_before_page():
    h = {"path": "code/test/run.sh", "snippet": "Blue [worker] [240] [items]/s", "id": "code/test", "via": ["text"], "cmd": "get"}
    r = {"question": "worker blue 240 items/s", "query": "x", "timing": {}, "hits": [h],
         "page": {"id": "ops/docs", "path": "ops/docs/README.md", "text": "overview"}}
    out = A.render(r)
    assert out.index("matching excerpt (code/test/run.sh)") < out.index(h["snippet"]) < out.index("best page")


def test_excerpt_measurement_matches_all_requested_quantities_and_whole_terms():
    q = "peak cache 24 GiB and 12.5 ms"
    h = {"path": "results/file", "snippet": "CACHE peak 12.5 ms and [24] GiB"}
    for value in ("124 GiB", "0.24 GiB", "x24 GiB", "24 GiBs", "24 GB"):
        assert A.measurement_excerpt(q, [dict(h, snippet=h["snippet"].replace("24] GiB", value).replace("[", ""))]) is None
    assert A.measurement_excerpt(q, [dict(h, snippet="24 GiB 12.5 ms cache")]) is None
    assert A.measurement_excerpt(q, [dict(h, snippet="peak cache 24 GiB")]) is None
    assert A.measurement_excerpt(q, [dict(h, path="traces/log"), {}, {"path": "code/a"}]) is None
    assert A.measurement_excerpt("cache peak and data", [h]) is None
    assert A.measurement_excerpt(q, [{}, h]) == ("results/file", h["snippet"])


def test_excerpt_skip_lower_context_and_wrong_units():
    q = "peak worker throughput 120 MB/s"
    hit = {"path": "code/a", "snippet": "[120] [MB]/s worker throughput"}
    assert A.measurement_excerpt(q, [hit]) is None
    good = dict(hit, snippet="Worker peak throughput 120 MB/s")
    assert A.measurement_excerpt(q, [hit, good]) == ("code/a", good["snippet"])
    assert A.measurement_excerpt(q, [good, hit]) == ("code/a", good["snippet"])
    assert A.measurement_excerpt(q, [dict(good, snippet="worker peak throughput 120 Mb/s")]) is None
    assert A.measurement_excerpt(q, [dict(good, path="source/code/a")]) is None


def test_excerpt_unit_and_context_boundaries():
    q = "warm cache 5 seconds"
    h = {"path": "results/one", "snippet": q}
    assert A.measurement_excerpt(q, [h]) == ("results/one", q)
    for wrong in ("warm cache x5 seconds", "warm cache .5 seconds", "warm cache 5 secondsExtra seconds",
                  "1warm cache 5 seconds"):
        assert A.measurement_excerpt(wrong, [h]) is None
        assert A.measurement_excerpt(q, [dict(h, snippet=wrong)]) is None


@pytest.mark.parametrize("question", [
    "Warm Cache 5 seconds", "warm cache 2.05 seconds", "warm cache 2.25 seconds",
    "warm cache hit 5ms", "peak link speed 100 Gbit/s", "peak zone churn 50 zones/s",
    "peak cache rate 50 accesses/s", "peak zone rate 50 Zops/s",
    "peak link current 50 Amps/s", "peak cache size 24 GB",
])
def test_excerpt_retains_context_case_decimal_and_unit(question):
    hit = {"path": "results/x", "snippet": question}
    assert A.measurement_excerpt(question, [hit]) == ("results/x", question)


def test_excerpt_three_matching_terms_and_unsupported_units():
    for label in ("azure", "zebra"):
        hit = {"path": "results/x", "snippet": f"{label} blue 5 seconds"}
        assert A.measurement_excerpt(f"{label} blue cache 5 seconds", [hit]) == ("results/x", hit["snippet"])
    for q in ("peak worker rate 52/s", "peak cache size 24 PiB"):
        assert A.measurement_excerpt(q, [{"path": "results/x", "snippet": q}]) is None


@pytest.mark.parametrize("limit", [0, 1, 2, 3, 4, 5])
def test_rank_preserves_first_exact_measurement_at_cutoff(limit):
    from unittest.mock import Mock

    question = "peak worker throughput 120 MB/s"
    paths = ["code/alpha/a", "code/beta/b", "code/gamma/c", "code/delta/d"]
    ix = Mock()
    ix.search.return_value = [
        {"path": path, "cmd": "get", "snippet": question.replace("120", value)}
        for path, value in zip(paths, ["1200", "121", "120", "120"])]
    hits, _ = A._rank(question, None, ix, limit, {})
    expected = {1: [paths[2]], 2: [paths[0], paths[2]]}.get(limit, paths[:limit])
    assert [h["path"] for h in hits] == expected
    ix.search.assert_called_once()
    hits, _ = A._rank("peak worker throughput 15 MB/s", None, ix, limit, {})
    assert [h["path"] for h in hits] == paths[:limit]


@pytest.mark.parametrize("position", [0, 2])
@pytest.mark.parametrize("limit", [2, 3])
def test_rank_only_scans_for_evidence_when_truncated(position, limit):
    from unittest.mock import Mock, patch

    query = "peak worker throughput 120 MB/s"
    ix = Mock()
    ix.search.return_value = [
        {"path": f"code/{i}/run", "cmd": "get", "snippet": query if i == position else "overview"}
        for i in range(3)]
    with patch.object(A, "measurement_excerpt", wraps=A.measurement_excerpt) as scan:
        hits, _ = A._rank(query, None, ix, limit, {})
    assert scan.call_count == int(limit < 3)
    assert len(hits) == limit
    assert hits[min(position, limit - 1)]["snippet"] == query


@pytest.mark.parametrize("first", ["traces/run/log", "code/first/a"])
def test_rank_retains_eligible_path_and_order_with_identical_snippets(first):
    from unittest.mock import Mock

    q = "peak worker throughput 120 MB/s"
    ix = Mock()
    paths = [first, "code/second/b", "results/third/c"]
    ix.search.return_value = [
        {"path": p, "cmd": "get", "snippet": q if i != 1 else "overview"}
        for i, p in enumerate(paths)]
    hits, _ = A._rank(q, None, ix, 2, {})
    assert [h["path"] for h in hits] == [first, paths[2 if first.startswith("traces/") else 1]]


@pytest.mark.parametrize("quantity", ["120 MB/s", "5 seconds", "2.5 ms", "4 GiB"])
def test_deeper_measurement_only(quantity):
    from unittest.mock import Mock

    q = "peak worker throughput " + quantity
    rows = [dict(path=f"code/item{i}/run", cmd="get", snippet="other") for i in range(12)]
    ix = Mock()
    ix.search.side_effect = lambda text, **kw: rows[:kw["limit"]]

    def paths(question):
        hits, _ = A._rank(question, None, ix, 2, {})
        return [h["path"] for h in hits]

    initial = [h["path"] for h in rows[:2]]
    assert paths("worker throughput") == initial
    assert ix.search.call_args.kwargs["limit"] == 6
    rows[6].update(path="traces/other/run", snippet=q)
    rows[7].update(snippet=q + "x")
    assert paths(q) == initial
    assert ix.search.call_args.kwargs["limit"] == 12
    rows[11].update(snippet=q)
    assert paths(q) == [initial[0], rows[11]["path"]]
    rows[8].update(snippet=q)
    assert paths(q) == [initial[0], rows[8]["path"]]
    rows[1].update(snippet=q)
    assert paths(q) == initial


def test_quantities_match_whole_valid_units():
    expected = {"1 kB", "2 KB", "3 MB", "4 GiB", "5 TB", "12.7 tok/s", "7ms", "5 seconds"}
    assert A._quantities(" ".join(sorted(expected))) == expected
    assert not A._quantities("5. ms 1.2.3 MiB a4ms 5 secondsx 6 /s 7 PiB")


def test_first_extra_hit_and_search_options():
    from unittest.mock import Mock

    q = "peak worker throughput 120 MB/s"
    ix = Mock()
    rows = [dict(path=f"code/task{i}/run", cmd="get", snippet="other") for i in range(7)]
    rows[-1]["snippet"] = q
    ix.search.return_value = rows
    hits, _ = A._rank(q, None, ix, 2, {})
    assert ix.search.call_args.kwargs == dict(limit=12, per_file=1, snippets=True)
    assert [h["path"] for h in hits] == [rows[0]["path"], rows[-1]["path"]]
    rows[6]["snippet"] = "other"
    assert [h["path"] for h in A._rank(q, None, ix, 2, {})[0]] == [r["path"] for r in rows[:2]]


def test_deeper_hits_do_not_fill_unused_slots_or_add_duplicate_evidence():
    from unittest.mock import Mock

    q = "peak worker throughput 120 MB/s"
    ix = Mock()
    ix.search.return_value = [
        dict(path=f"code/shared/file{i}", cmd="get", snippet="other") for i in range(9)
    ] + [dict(path=f"code/{topic}/run", cmd="get", snippet=text)
         for topic, text in [("unrelated", "other"), ("first", q), ("second", q)]]
    hits, _ = A._rank(q, None, ix, 3, {})
    assert [h["path"] for h in hits] == ["code/shared/file0", "code/first/run"]


def test_deeper_measurement_at_first_extra_index():
    from unittest.mock import Mock

    q = "peak worker throughput 120 MB/s"
    rows = [dict(path=f"code/item{i}/run", cmd="get", snippet="other") for i in range(12)]
    rows[6]["snippet"] = q
    ix = Mock()
    ix.search.return_value = rows
    hits, _ = A._rank(q, None, ix, 2, {})
    assert [h["path"] for h in hits] == [rows[0]["path"], rows[6]["path"]]


def test_no_deeper_vote_when_the_searched_hits_already_measure():
    from unittest.mock import Mock

    q = "peak worker throughput 120 MB/s"
    ix = Mock()
    rows = [dict(path=f"code/shared/file{i}", cmd="get", snippet="other") for i in range(9)] + [
        dict(path=f"code/{topic}/run", cmd="get", snippet=text)
        for topic, text in [("unrelated", "other"), ("first", q), ("second", q)]]
    rows[0]["snippet"] = q
    ix.search.return_value = rows
    hits, _ = A._rank(q, None, ix, 3, {})
    assert [h["path"] for h in hits] == ["code/shared/file0"]
