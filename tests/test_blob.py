import os, pytest
from tracedb.store import open_store, BudgetExceeded
from tracedb.blob import put_blob, get_blob, blob_info, sha256_file


def test_blob_roundtrip_dedupe_range_budget(tmp_path):
    st = open_store(str(tmp_path / "s"), cache_dir=str(tmp_path / "c"))
    f = tmp_path / "big.bin"; f.write_bytes(os.urandom(3 << 20) + b"tail-marker")
    g = tmp_path / "copy.bin"; g.write_bytes(f.read_bytes())
    r1 = put_blob(st, "repos/x/big.bin", str(f)); r2 = put_blob(st, "repos/y/copy.bin", str(g))
    assert r1["uploaded"] and not r2["uploaded"] and r1["sha256"] == r2["sha256"] == sha256_file(str(f))  # identical content uploads once
    e = st.locate("repos/x/big.bin")
    assert e["meta"]["blob_size"] == f.stat().st_size and e["size"] < 1000  # pointer is tiny, real size in meta
    assert blob_info(st, "repos/x/big.bin")["size"] == f.stat().st_size
    n = f.stat().st_size
    assert get_blob(st, "repos/x/big.bin", n - 11, n) == b"tail-marker"
    with pytest.raises(BudgetExceeded):
        get_blob(st, "repos/x/big.bin", 0, None, max_bytes=1 << 20)
    assert get_blob(st, "repos/x/big.bin", max_bytes=-1) == f.read_bytes()
    assert blob_info(st, "nope") is None


# --- redaction: nothing is uploaded raw where Store.put would refuse or redact ---------------------------------------
from tracedb import redact
from tracedb.blob import BlobHasTerms, OVERLAP


@pytest.fixture
def bare(monkeypatch):
    for k in ("TRACEDB_REDACT_TERMS", "TRACEDB_REDACT_TERMS_SHA", "TRACEDB_REDACT_PATTERNS", "TRACEDB_REDACT_PATTERNS_SHA",
              "TRACEDB_REDACT_ALIAS", "TRACEDB_STORE", "VAULT_STORE"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def terms(tmp_path, monkeypatch, bare):
    p = tmp_path / "terms.txt"
    p.write_text("Zorblax\n")  # made-up term
    monkeypatch.setenv("TRACEDB_REDACT_TERMS", str(p))


def _files(d):
    return sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()) if d.exists() else []


def test_blob_refused_before_upload_on_main_store_without_config(tmp_path, monkeypatch, bare):
    st = open_store(str(tmp_path / "s"), cache_dir=str(tmp_path / "c"))
    monkeypatch.setenv("TRACEDB_STORE", str(tmp_path / "s"))
    f = tmp_path / "a.txt"; f.write_text("plain text\n")
    with pytest.raises(redact.RedactConfigError, match="unredacted"):
        put_blob(st, "x/a.txt", str(f))
    assert not [p for p in _files(tmp_path / "s") if p.startswith("blobs/")]  # no orphan raw blob


@pytest.mark.parametrize("where", ["start", "end", "across-chunks"])
def test_text_blob_with_a_term_is_refused_before_upload(tmp_path, terms, monkeypatch, where):
    import tracedb.blob as B
    st = open_store(str(tmp_path / "s"), cache_dir=str(tmp_path / "c"))
    f = tmp_path / "a.txt"
    if where == "start":
        f.write_text("Zorblax at the top\n" + "x " * 50000)
    elif where == "end":
        f.write_text("y " * 50000 + "\nends with zorblax")
    else:  # a 64 KiB chunk boundary falls inside the term
        orig = B._blob_redact_check
        monkeypatch.setattr(B, "_blob_redact_check", lambda red, local: orig(red, local, chunk=1 << 16))
        f.write_bytes(b"z " * ((B._redact.SNIFF + (1 << 16) - 3) // 2) + b"q Zorblax q\n" + b"w " * 1000)
    with pytest.raises(BlobHasTerms):
        put_blob(st, "x/a.txt", str(f))
    assert not [p for p in _files(tmp_path / "s") if p.startswith("blobs/")]


def test_clean_text_blob_uploads_and_binary_blob_is_counted(tmp_path, terms):
    st = open_store(str(tmp_path / "s"), cache_dir=str(tmp_path / "c"))
    t = tmp_path / "a.txt"; t.write_text("nothing to hide\n" * 1000)
    r = put_blob(st, "x/a.txt", str(t))
    assert r["uploaded"] and r["redact"] == {"binary_kept": 0}
    b = tmp_path / "b.bin"; b.write_bytes(b"\0\1Zorblax" + os.urandom(1000))
    r = put_blob(st, "x/b.bin", str(b))
    assert r["uploaded"] and r["redact"] == {"binary_kept": 1}
    assert get_blob(st, "x/b.bin", max_bytes=-1) == b.read_bytes()


def test_vault_blob_is_byte_exact_without_a_check(tmp_path, terms):
    vault = tmp_path / "v"
    env = tmp_path / "pwhome" / ".config/tracedb/env"
    env.parent.mkdir(parents=True); env.write_text(f"VAULT_STORE={vault}\n")
    st = open_store(str(vault), cache_dir=str(tmp_path / "c"))
    f = tmp_path / "k.txt"; f.write_text("key for Zorblax\n")
    r = put_blob(st, "home/k.txt", str(f))
    assert r["uploaded"] and "redact" not in r
    assert get_blob(st, "home/k.txt", max_bytes=-1) == f.read_bytes()


def test_overlap_covers_a_long_term():
    assert OVERLAP >= 1024
