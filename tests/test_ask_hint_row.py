from tracedb import ask


class HintOnlyOnto:
    """ontolagni's answer when nothing matches: one advice row whose id is None."""
    nodes: dict = {}

    def find(self, q, limit=10):
        return [{"id": None, "kind": "hint", "note": "find matches node ids only", "next": {"search": "tracedb search"}}]

    def where(self, path):
        return []

    def df(self, word):
        return 0


def test_no_match_hint_row_is_not_a_candidate():
    ranked, _ = ask._rank("pelican turmeric senate", HintOnlyOnto(), None, 8, {})
    assert ranked == []


def test_dated_copies_of_one_plan_take_one_slot_the_newest():
    ranked = [{"id": "rsi/inbox/20261130-fill-plan-2026-11-30", "score": 0.9},
              {"id": "ops/block-page", "score": 0.8},
              {"id": "rsi/inbox/20261203-fill-plan-2026-12-03", "score": 0.7},
              {"id": "rsi/inbox/20261201-fill-plan-2026-12-01", "score": 0.6}]
    out = ask.collapse_series(ranked)
    assert [(c["id"], c["score"], c.get("older")) for c in out] == [
        ("rsi/inbox/20261203-fill-plan-2026-12-03", 0.9, 2), ("ops/block-page", 0.8, None)]
