import pytest
from test_ask_serve import A as ask


def sample(value, score, method="beam", key="width"):
    return dict(kind="measure", text=f"engine big {method} {key}={value} speed = {score} rows/s",
                src=f"results/example:{value}")


LEFT = sample(12, 21)
RIGHT = sample(4, 32.5)
QUERY = "engine big WIDTH 12 vs 4"


def claims(*rows):
    return dict(required=["Engine", "big"], rows=list(rows))


@pytest.mark.parametrize("query", [QUERY, "width=12 VS. 4", "Width 12 versus 4"])
def test_first_pair_in_requested_order(query):
    data = claims(RIGHT, sample(4, 88), LEFT)
    assert ask.paired_measurements(query, data) == (LEFT, RIGHT)
    assert ask.paired_measurements("width 4 vs 12", data) == (RIGHT, LEFT)


def test_render_cites_both_before_overview():
    result = dict(question=QUERY, query=QUERY, timing={}, hits=[], claims=claims(LEFT, RIGHT),
                  page=dict(id="ops/example", path="ops/example/README.md", text="guide"))
    out = ask.render(result)
    section = out.split("## best page")[0]
    assert section.endswith("## paired measurements\n- " + LEFT["text"] + "  (" + LEFT["src"]
                            + ")\n- " + RIGHT["text"] + "  (" + RIGHT["src"] + ")\n\n")
    result["claims"] = claims(LEFT)
    assert "paired measurements" not in ask.render(result)


@pytest.mark.parametrize("query", ["width 4 vs 4", "width 4", "width 4 vs 12.1", "width 4.1 vs 12",
                                   "width 4 vs 12x", "width 12 vs 4 or width 4 vs 12", "height 12 vs 4"])
def test_ambiguous_or_different_query(query):
    assert ask.paired_measurements(query, claims(LEFT, RIGHT)) is None


@pytest.mark.parametrize("change", [
    dict(src=""), dict(kind="run"), dict(text="engine big beam width=4 speed = unknown rows/s"),
    *[dict(text=RIGHT["text"].replace(old, new)) for old, new in [
        ("rows/s", "ms"), ("speed", "time"), ("beam", "tree"), ("4 ", "4.0 "), ("4 ", "14 "),
        ("4 ", "4x "), ("width", "height"), ("width", "Width"), ("width", "xwidth")]]])
def test_no_cross_context_pair(change):
    assert ask.paired_measurements(QUERY, claims(LEFT, dict(RIGHT, **change))) is None


@pytest.mark.parametrize("terms", [[], ["big", "missing"], ["other", "big"], ["eng"], ["ine"], ["b.g"]])
def test_require_all_entities_as_literal_terms(terms):
    assert ask.paired_measurements(QUERY, dict(required=terms, rows=[LEFT, RIGHT])) is None


def test_local_parameter_requires_named_method():
    rows = [sample(i, i, key="k") for i in (12, 4)]
    for name in ("TOP_K", "num_neighbors", "num_speculative_tokens"):
        assert ask.paired_measurements(f"engine BEAM {name} 12 vs 4", claims(*rows)) == tuple(rows)
    for query in [QUERY, "beams top_k 12 vs 4", "nobeam top_k 12 vs 4", "beam widthX 12 vs 4"]:
        assert ask.paired_measurements(query, claims(*rows)) is None
    assert ask.paired_measurements("beam width 12 vs 4", claims(LEFT, RIGHT)) == (LEFT, RIGHT)
    assert ask.paired_measurements("beam top_k 12 vs 4", claims(*[sample(i, i, key="n") for i in (12, 4)])) is None


def test_missing_method_and_missing_claims_do_not_match():
    records = [dict(sample(i, i), text=f"k={i} engine big speed = {i} rows/s") for i in (12, 4)]
    assert ask.paired_measurements("engine top_k 12 vs 4", claims(*records)) is None
    assert ask.paired_measurements(QUERY, {}) is None
    assert ask.paired_measurements(QUERY, claims()) is None
    assert ask.paired_measurements(QUERY, claims(LEFT, sample(2, 10), RIGHT)) == (LEFT, RIGHT)


def test_skipped_rows_and_settings_before_pair():
    def entry(n):
        return dict(sample(n, n), text=f"engine big threads=8 other k=8 WIDTH={n} speed = {n} rows/s")

    rows = [entry(12), entry(4)]
    data = claims(dict(LEFT, kind="run"), dict(LEFT, text="unstructured"), *rows)
    assert ask.paired_measurements(QUERY, data) == tuple(rows)
    assert ask.paired_measurements(QUERY, claims(dict(LEFT, src=""), LEFT, RIGHT)) == (LEFT, RIGHT)


@pytest.mark.parametrize("prefix,suffix", [("1", ""), ("_", ""), ("", ".5"), ("", "x")])
def test_setting_boundaries_apply_to_both_rows(prefix, suffix):
    data = claims(*(dict(sample(n, n), text=f"engine big {prefix}width={n}{suffix} speed = {n} rows/s")
                    for n in (12, 4)))
    assert ask.paired_measurements(QUERY, data) is None


@pytest.mark.parametrize("query", ["1width 12 vs 4", "_width 12 vs 4", "width 12  4", "width 12 . 4"])
def test_query_needs_whole_parameter_and_comparison_operator(query):
    assert ask.paired_measurements(query, claims(LEFT, RIGHT)) is None


def test_render_without_claims_for_comparison():
    assert "paired measurements" not in ask.render(dict(question=QUERY, query=QUERY, timing={}, hits=[]))


def test_unrelated_local_parameter_before_requested_method():
    rows = [dict(sample(n, n), text=f"engine big stage k=8 beam k={n} speed = {n} rows/s")
            for n in (12, 4)]
    assert ask.paired_measurements("beam top_k 12 vs 4", claims(*rows)) == tuple(rows)


def test_local_method_is_attached_to_the_comparison():
    beam = [sample(n, n, key="k") for n in (12, 4)]
    tree = [sample(n, n, method="tree", key="k") for n in (12, 4)]
    assert ask.paired_measurements("beam and tree top_k 12 vs 4", claims(*beam)) is None
    question = "beam top_k 8 and tree top_k 12 vs 4"
    assert ask.paired_measurements(question, claims(*beam)) is None
    assert ask.paired_measurements(question, claims(*beam, *tree)) == tuple(tree)


def test_unit_case_and_entity_digit_boundaries():
    units = [dict(row, text=row["text"].replace("rows/s", u))
             for row, u in [(LEFT, "MB/s"), (RIGHT, "Mb/s")]]
    assert ask.paired_measurements(QUERY, claims(*units)) is None
    rows = [dict(row, text=row["text"].replace("big", "big2")) for row in (LEFT, RIGHT)]
    assert ask.paired_measurements(QUERY, claims(*rows)) is None


def test_render_uses_original_question():
    result = dict(question=QUERY, query="engine big", timing={}, hits=[], claims=claims(LEFT, RIGHT))
    assert "## paired measurements" in ask.render(result)


def test_equal_padded_integer_is_not_a_comparison():
    assert ask.paired_measurements("width 04 vs 4", claims(sample("04", 17), RIGHT)) is None


def test_local_method_requires_whitespace_after_name():
    rows = [sample(n, n, method="beam/", key="k") for n in (12, 4)]
    assert ask.paired_measurements("beam/top_k 12 vs 4", claims(*rows)) is None


def test_multiword_result_is_not_a_unit():
    rows = [dict(r, text=r["text"].replace("rows/s", "rows per s")) for r in (LEFT, RIGHT)]
    assert ask.paired_measurements(QUERY, claims(*rows)) is None


def test_spaced_assignment_in_comparison():
    assert ask.paired_measurements("width = 12 vs 4", claims(RIGHT, LEFT)) == (LEFT, RIGHT)
