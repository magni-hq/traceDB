"""tools/takedown.py DRY RUN (D7): the pinned list is the only input, output is blind, nothing is written."""
import hashlib, json, os, subprocess, sys
import pytest
from tracedb import Store, LocalBackend

TOOL = os.path.join(os.path.dirname(__file__), "..", "tools", "takedown.py")
SECRET = "acmeclientname"          # stands in for a client name inside key paths


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "bucket"
    st = Store(LocalBackend(root), cache_dir=str(tmp_path / "cache"), name="t")
    # one put = one pack: 2 listed keys share it with 2 other rows; a later put holds 1 listed key alone
    st.put([(f"results/fair/{SECRET}-a.json", b"A" * 100, None), (f"results/fair/{SECRET}-b.json", b"B" * 50, None),
            ("results/other/x.json", b"X" * 30, None), ("seats/y.jsonl", b"Y" * 20, None)])
    st.put([(f"results/fair/{SECRET}-c.json", b"C" * 10, None)])
    return str(root)


def keylist(tmp_path, keys):
    p = tmp_path / "keys.txt"
    p.write_text("".join(k + "\n" for k in keys))
    return str(p), hashlib.sha256(p.read_bytes()).hexdigest()


def run(store, kp, ksha, *extra):
    return subprocess.run([sys.executable, "-B", TOOL, "--store", store, "--keys", kp, "--keys-sha", ksha, *extra],
                          capture_output=True, text=True, timeout=120)


def objects(root):
    return sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs)


def test_plan_counts_blind_and_writes_nothing(store, tmp_path):
    keys = [f"results/fair/{SECRET}-a.json", f"results/fair/{SECRET}-b.json", f"results/fair/{SECRET}-c.json",
            f"results/fair/{SECRET}-gone.json"]
    kp, ks = keylist(tmp_path, keys)
    before = objects(store)
    p = run(store, kp, ks, "--json")
    assert p.returncode == 0, p.stderr
    d = json.loads(p.stdout)
    assert (d["keys"], d["present"], d["absent"], d["packs"]) == (4, 3, 1, 2)
    assert (d["other_rows_to_reput"], d["other_bytes_to_reput"]) == (2, 50)
    assert [x["present"] for x in d["per_key"]] == [True, True, True, False]
    assert d["per_key"][0]["id"] == "#0 " + hashlib.sha256(keys[0].encode()).hexdigest()[:12]
    assert sorted((x["takedown_rows"], x["other_rows"]) for x in d["per_pack"]) == [(1, 0), (2, 2)]
    for out in (p.stdout, p.stderr, run(store, kp, ks).stdout):
        assert SECRET not in out and "results/fair" not in out
    assert objects(store) == before


def test_only_exact_listed_paths_are_selected(store, tmp_path):
    kp, ks = keylist(tmp_path, ["results/fair/"])           # a prefix of real keys: matches nothing
    d = json.loads(run(store, kp, ks, "--json").stdout)
    assert (d["present"], d["absent"], d["packs"]) == (0, 1, 0)


def test_refusals(store, tmp_path):
    kp, ks = keylist(tmp_path, [f"results/fair/{SECRET}-a.json"])
    p = run(store, kp, "0" * 64)
    assert p.returncode == 1 and "key list sha256" in p.stderr and SECRET not in p.stderr
    kp2, ks2 = keylist(tmp_path, [])
    p = run(store, kp2, ks2)
    assert p.returncode == 1 and "empty" in p.stderr
    kp3, ks3 = keylist(tmp_path, [f"results/fair/{SECRET}-a.json"] * 2)
    p = run(store, kp3, ks3)
    assert p.returncode == 1 and "duplicate keys in the list at index [1]" in p.stderr and SECRET not in p.stderr
