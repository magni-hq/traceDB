from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "index_cycle.sh"


def _line_of(lines, needle):
    hits = [i for i, l in enumerate(lines) if needle in l and not l.lstrip().startswith("#")]
    assert len(hits) == 1, (needle, hits)
    return hits[0]


def test_the_merge_runs_after_the_update_and_the_ontology_rebuild():
    lines = SCRIPT.read_text().splitlines()
    update = _line_of(lines, " index update ")
    onto = _line_of(lines, "rebuild_ontology.sh")
    merge = _line_of(lines, " index merge ")
    status = _line_of(lines, 'rm -f "$W/last-ok"')
    assert update < onto < merge < status
