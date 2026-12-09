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
