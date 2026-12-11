import hashlib
import os

import pytest

from tracedb import Store, LocalBackend
from tracedb import redact


def alias(t, prefix="redacted-"):
    return prefix + hashlib.sha256(t.lower().encode()).hexdigest()[:8]


@pytest.fixture
def st(tmp_path):
    return Store(LocalBackend(tmp_path / "bucket"), cache_dir=str(tmp_path / "cache"), name="t")


@pytest.fixture
def terms(tmp_path, monkeypatch):
    p = tmp_path / "terms.txt"
    p.write_text("# made-up terms\nZorblax\tblock\nquuxco\n")
    monkeypatch.setenv("TRACEDB_REDACT_TERMS", str(p))
    for k in ("TRACEDB_REDACT_TERMS_SHA", "TRACEDB_REDACT_PATTERNS", "TRACEDB_REDACT_PATTERNS_SHA", "TRACEDB_REDACT_ALIAS"):
        monkeypatch.delenv(k, raising=False)
    return p


def test_off_by_default_keeps_bytes(st, monkeypatch):
    monkeypatch.delenv("TRACEDB_REDACT_TERMS", raising=False)
    st.put([("a/zorblax.txt", b"Zorblax ships", None)])
    assert st.read("a/zorblax.txt") == b"Zorblax ships"


def test_put_redacts_text_and_path(st, terms):
    st.put([("traces/zorblax/run.jsonl", b'{"who": "ZORBLAX", "via": "QuuxCo bot", "keep": "zorblaxian"}\n', None)])
    key = f"traces/{alias('zorblax')}/run.jsonl"
    assert st.locate("traces/zorblax/run.jsonl") is None
    assert st.read(key) == ('{"who": "%s", "via": "%s bot", "keep": "zorblaxian"}\n'
                            % (alias("ZORBLAX"), alias("QuuxCo"))).encode()



def test_redacted_name_finds_the_key_put_under_the_raw_name(st, terms):
    st.put([("repos/zorblax/.git-bundle/manifest.json", b"{}", None)])
    name = redact.load().text("zorblax")[0]
    assert name == alias("zorblax")
    assert st.locate(f"repos/{name}/.git-bundle/manifest.json") is not None

def test_camelcase_boundary(st, terms):
    st.put([("x.md", b"askZorblaxNow and myquuxco", None)])
    assert st.read("x.md") == f"ask{alias('zorblax')}Now and myquuxco".encode()


def test_non_utf8_bytes_kept_around_a_match(st, terms):
    st.put([("x.log", b"\xff\xfe Zorblax \xc3", None)])
    assert st.read("x.log") == b"\xff\xfe " + alias("zorblax").encode() + b" \xc3"


def test_binary_and_index_untouched(st, terms):
    gen = "index/v3/g-b1765000000-0123456789ab"
    st.put([("blob.bin", b"\0\0Zorblax", None), (gen + ".sqlite", b"Zorblax", None), (gen + ".files", b"x\tZorblax", None),
            ("index/v3/MANIFEST.json", b'{"lo": "Zorblax"}', None)])
    assert st.read("blob.bin") == b"\0\0Zorblax"
    assert st.read(gen + ".sqlite") == b"Zorblax"
    assert st.read(gen + ".files") == b"x\tZorblax"
    assert st.read("index/v3/MANIFEST.json") == b'{"lo": "Zorblax"}'


def test_other_keys_under_index_are_redacted(st, terms):
    st.put([("index/notes.md", b"Zorblax", None), ("index/v3/g-zorblax.sqlite", b"Zorblax", None)])
    assert st.read("index/notes.md") == alias("zorblax").encode()
    assert st.read(f"index/v3/g-{alias('zorblax')}.sqlite") == alias("zorblax").encode()


def test_alias_prefix_and_patterns(st, terms, tmp_path, monkeypatch):
    pat = tmp_path / "pat.txt"
    pat.write_text("P1\t\\b(Zrb-\\d+)\\b\n")
    monkeypatch.setenv("TRACEDB_REDACT_PATTERNS", str(pat))
    monkeypatch.setenv("TRACEDB_REDACT_ALIAS", "c-")
    st.put([("y.txt", b"see Zrb-42 for zorblax", None)])
    assert st.read("y.txt") == f"see {alias('Zrb-42', 'c-')} for {alias('zorblax', 'c-')}".encode()


@pytest.mark.parametrize("break_it", ["missing", "empty", "pin", "badpattern"])
def test_fail_closed_writes_nothing(st, terms, tmp_path, monkeypatch, break_it):
    if break_it == "missing":
        terms.unlink()
    elif break_it == "empty":
        terms.write_text("# nothing\n\n")
    elif break_it == "pin":
        monkeypatch.setenv("TRACEDB_REDACT_TERMS_SHA", "0" * 64)
    else:
        pat = tmp_path / "pat.txt"
        pat.write_text("P1\t(unclosed\n")
        monkeypatch.setenv("TRACEDB_REDACT_PATTERNS", str(pat))
    with pytest.raises(redact.RedactConfigError):
        st.put([("z.txt", b"plain text", None)])
    assert st.locate("z.txt") is None


def test_pin_match_allows(st, terms, monkeypatch):
    monkeypatch.setenv("TRACEDB_REDACT_TERMS_SHA", hashlib.sha256(terms.read_bytes()).hexdigest())
    st.put([("ok.txt", b"Zorblax", None)])
    assert st.read("ok.txt") == alias("zorblax").encode()


def test_result_counts_and_binary_kept_is_reported(st, terms):
    r = st.put([("a.txt", b"Zorblax and quuxco", None), ("b.bin", b"\0Zorblax", None), ("c.txt", b"plain", None)])
    assert r["redact"] == {"items": 1, "terms": 2, "binary_kept": 1}
    assert st.read("b.bin") == b"\0Zorblax"


def test_result_has_no_redact_key_when_off(st, monkeypatch):
    monkeypatch.delenv("TRACEDB_REDACT_TERMS", raising=False)
    assert "redact" not in st.put([("a.txt", b"x", None)])


def test_vault_store_is_never_redacted(tmp_path, terms, monkeypatch):
    from tracedb.store import open_store
    vault, other = str(tmp_path / "vault"), str(tmp_path / "other")
    _home_vault(tmp_path, vault + "/")
    v, o = open_store(vault, cache_dir=str(tmp_path / "cv")), open_store(other, cache_dir=str(tmp_path / "co"))
    assert "redact" not in v.put([("home/ssh/zorblax", b"key for Zorblax", None)])
    assert v.read("home/ssh/zorblax") == b"key for Zorblax"
    o.put([("a.txt", b"Zorblax", None)])
    assert o.read("a.txt") == alias("zorblax").encode()


def test_non_ascii_case_fold_still_redacts(st, tmp_path, monkeypatch):
    p = tmp_path / "t.txt"
    p.write_text("Fooks\n")  # made-up term ending in 's'
    monkeypatch.setenv("TRACEDB_REDACT_TERMS", str(p))
    for k in ("TRACEDB_REDACT_TERMS_SHA", "TRACEDB_REDACT_PATTERNS", "TRACEDB_REDACT_ALIAS"):
        monkeypatch.delenv(k, raising=False)
    st.put([("k.txt", "hi FOOK\u017f there".encode(), None)])  # U+017F long s folds to 's' under IGNORECASE
    assert st.read("k.txt") == f"hi {alias('FOOK\u017f')} there".encode()


def test_vault_set_to_main_store_still_redacts(tmp_path, terms, monkeypatch):
    from tracedb.store import open_store
    main = str(tmp_path / "main")
    monkeypatch.setenv("TRACEDB_STORE", main)
    _home_vault(tmp_path, main + "/")
    st = open_store(main, cache_dir=str(tmp_path / "c"))
    st.put([("a.txt", b"Zorblax", None)])
    assert st.read("a.txt") == alias("zorblax").encode()


def test_non_ascii_term_against_ascii_text(st, tmp_path, monkeypatch):
    p = tmp_path / "t.txt"
    p.write_text("Fook\u017f\n")  # made-up term spelled with U+017F; IGNORECASE matches it to ASCII "FOOKS"
    monkeypatch.setenv("TRACEDB_REDACT_TERMS", str(p))
    for k in ("TRACEDB_REDACT_TERMS_SHA", "TRACEDB_REDACT_PATTERNS", "TRACEDB_REDACT_ALIAS"):
        monkeypatch.delenv(k, raising=False)
    st.put([("k.txt", b"hi FOOKS there", None)])
    assert st.read("k.txt") == f"hi {alias('FOOKS')} there".encode()


def _bare(monkeypatch):
    for k in ("TRACEDB_REDACT_TERMS", "TRACEDB_REDACT_TERMS_SHA", "TRACEDB_REDACT_PATTERNS", "TRACEDB_REDACT_PATTERNS_SHA",
              "TRACEDB_REDACT_ALIAS"):
        monkeypatch.delenv(k, raising=False)


def test_bare_caller_reads_the_env_file(st, tmp_path, monkeypatch):
    """A caller that never sourced the env file (a bare systemd unit) still redacts, with the file's pin and alias."""
    _bare(monkeypatch)
    monkeypatch.setattr(redact, "_home", lambda: str(tmp_path))  # $HOME in the file means the account home
    t = tmp_path / "terms.txt"
    t.write_text("Zorblax\n")
    pat = tmp_path / "pat.txt"
    pat.write_text("P1\t\\b(Zrb-\\d+)\\b\n")
    env = tmp_path / "env"
    env.write_text("# tracedb env\nTRACEDB_STORE=s3://x/y\nONTOLOGY_DIR=$HOME/o\n"
                   "TRACEDB_REDACT_TERMS=$HOME/terms.txt\n"
                   f"export TRACEDB_REDACT_TERMS_SHA={hashlib.sha256(t.read_bytes()).hexdigest()}\n"
                   'TRACEDB_REDACT_PATTERNS="${HOME}/pat.txt"\n'
                   "TRACEDB_REDACT_ALIAS='c-'\n")
    monkeypatch.setenv("TRACEDB_ENV_FILE", str(env))
    st.put([("a.txt", b"Zorblax Zrb-7", None)])
    assert st.read("a.txt") == f"{alias('zorblax', 'c-')} {alias('Zrb-7', 'c-')}".encode()


def test_env_file_pin_is_enforced(st, tmp_path, monkeypatch):
    _bare(monkeypatch)
    t = tmp_path / "terms.txt"
    t.write_text("Zorblax\n")
    env = tmp_path / "env"
    env.write_text(f"TRACEDB_REDACT_TERMS={t}\nTRACEDB_REDACT_TERMS_SHA={'0' * 64}\n")
    monkeypatch.setenv("TRACEDB_ENV_FILE", str(env))
    with pytest.raises(redact.RedactConfigError):
        st.put([("z.txt", b"plain", None)])
    assert st.locate("z.txt") is None


def test_unreadable_env_file_fails_closed(st, tmp_path, monkeypatch):
    _bare(monkeypatch)
    monkeypatch.setenv("TRACEDB_ENV_FILE", str(tmp_path))  # a directory: exists, cannot be read as a file
    with pytest.raises(redact.RedactConfigError):
        st.put([("z.txt", b"plain", None)])
    assert st.locate("z.txt") is None


def test_process_env_wins_and_is_not_mixed_with_the_file(st, terms, tmp_path, monkeypatch):
    """TRACEDB_REDACT_TERMS set in the process: the file's pin/alias are ignored (no mixing of two sources)."""
    env = tmp_path / "env"
    env.write_text(f"TRACEDB_REDACT_TERMS_SHA={'0' * 64}\nTRACEDB_REDACT_ALIAS=file-\n")
    monkeypatch.setenv("TRACEDB_ENV_FILE", str(env))
    st.put([("a.txt", b"Zorblax", None)])
    assert st.read("a.txt") == alias("zorblax").encode()


def test_no_env_file_means_off(st, monkeypatch):
    _bare(monkeypatch)
    st.put([("a.txt", b"Zorblax", None)])
    assert st.read("a.txt") == b"Zorblax"


@pytest.mark.parametrize("how", ["no-env-file", "env-file-without-terms"])
def test_required_host_without_config_fails_closed(st, tmp_path, monkeypatch, how):
    """On a host with the require-redaction marker, a missing or incomplete env file refuses instead of writing raw."""
    _bare(monkeypatch)
    marker = tmp_path / "require-redaction"
    marker.write_text("")
    monkeypatch.setenv("TRACEDB_REDACT_REQUIRED_FILE", str(marker))
    if how == "env-file-without-terms":
        env = tmp_path / "env"
        env.write_text("TRACEDB_STORE=s3://x/y\n")
        monkeypatch.setenv("TRACEDB_ENV_FILE", str(env))
    with pytest.raises(redact.RedactConfigError):
        st.put([("a.txt", b"Zorblax", None)])
    assert st.locate("a.txt") is None


def test_required_host_with_config_redacts(st, terms, tmp_path, monkeypatch):
    marker = tmp_path / "require-redaction"
    marker.write_text("")
    monkeypatch.setenv("TRACEDB_REDACT_REQUIRED_FILE", str(marker))
    st.put([("a.txt", b"Zorblax", None)])
    assert st.read("a.txt") == alias("zorblax").encode()


def test_required_host_vault_store_still_exempt(tmp_path, monkeypatch):
    from tracedb.store import open_store
    _bare(monkeypatch)
    marker = tmp_path / "require-redaction"
    marker.write_text("")
    monkeypatch.setenv("TRACEDB_REDACT_REQUIRED_FILE", str(marker))
    vault = str(tmp_path / "vault")
    _home_vault(tmp_path, vault)
    v = open_store(vault, cache_dir=str(tmp_path / "cv"))
    v.put([("home/k", b"Zorblax", None)])
    assert v.read("home/k") == b"Zorblax"


def test_default_user_marker_fails_closed(st, tmp_path, monkeypatch):
    """The built-in user marker is <account home>/.local/share/tracedb/require-redaction (path pinned literally)."""
    _bare(monkeypatch)
    user = tmp_path / "pwhome" / ".local/share/tracedb/require-redaction"
    user.parent.mkdir(parents=True)
    user.write_text("")
    with pytest.raises(redact.RedactConfigError):
        st.put([("a.txt", b"Zorblax", None)])
    assert st.locate("a.txt") is None
    user.unlink()
    st.put([("a.txt", b"Zorblax", None)])
    assert st.read("a.txt") == b"Zorblax"


def test_etc_marker_fails_closed(st, tmp_path, monkeypatch):
    _bare(monkeypatch)
    etc = tmp_path / "etc-marker"
    etc.write_text("")
    monkeypatch.setattr(redact, "ETC_MARKER", str(etc))
    with pytest.raises(redact.RedactConfigError):
        st.put([("a.txt", b"Zorblax", None)])


def test_override_adds_a_marker_never_replaces_the_defaults(st, tmp_path, monkeypatch):
    """A mistyped TRACEDB_REDACT_REQUIRED_FILE must not switch off the built-in markers."""
    _bare(monkeypatch)
    user = tmp_path / "pwhome" / ".local/share/tracedb/require-redaction"
    user.parent.mkdir(parents=True)
    user.write_text("")
    monkeypatch.setenv("TRACEDB_REDACT_REQUIRED_FILE", str(tmp_path / "typo-no-such-file"))
    with pytest.raises(redact.RedactConfigError):
        st.put([("a.txt", b"Zorblax", None)])
    assert st.locate("a.txt") is None


def test_fake_home_env_does_not_hide_marker_or_env_file(st, tmp_path, monkeypatch):
    """A process run with another $HOME (a sandbox) still finds the account's marker and env file."""
    _bare(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path / "fake"))
    home = tmp_path / "pwhome"
    (home / ".local/share/tracedb").mkdir(parents=True)
    (home / ".local/share/tracedb/require-redaction").write_text("")
    with pytest.raises(redact.RedactConfigError):
        st.put([("a.txt", b"Zorblax", None)])
    t = tmp_path / "terms.txt"
    t.write_text("Zorblax\n")
    (home / ".config/tracedb").mkdir(parents=True)
    (home / ".config/tracedb/env").write_text(f"TRACEDB_REDACT_TERMS={t}\n")
    st.put([("a.txt", b"Zorblax", None)])
    assert st.read("a.txt") == alias("zorblax").encode()


def test_pw_home_ignores_home_env(monkeypatch, tmp_path):
    import pwd, os
    monkeypatch.setenv("HOME", str(tmp_path / "fake"))
    assert redact._pw_home() == pwd.getpwuid(os.getuid()).pw_dir



def test_env_file_export_line_is_read(st, tmp_path, monkeypatch):
    """'export KEY=...' lines count: a wrong pin on one must refuse, not be skipped (pin silently dropped)."""
    _bare(monkeypatch)
    t = tmp_path / "terms.txt"
    t.write_text("Zorblax\n")
    env = tmp_path / "env"
    env.write_text(f"TRACEDB_REDACT_TERMS={t}\nexport TRACEDB_REDACT_TERMS_SHA={'0' * 64}\n")
    monkeypatch.setenv("TRACEDB_ENV_FILE", str(env))
    with pytest.raises(redact.RedactConfigError):
        st.put([("z.txt", b"plain", None)])
    assert st.locate("z.txt") is None


# --- the main store is never written unredacted ------------------------------------------------------------------

def _main(tmp_path, name="main"):
    from tracedb.store import open_store
    spec = str(tmp_path / name)
    return spec, open_store(spec, cache_dir=str(tmp_path / ("c-" + name)))


def _written(tmp_path, name="main"):
    d = tmp_path / name
    return sorted(p.name for p in d.rglob("*") if p.is_file()) if d.exists() else []


def _home_vault(tmp_path, spec):
    """VAULT_STORE counts only from the account env file."""
    p = tmp_path / "pwhome" / ".config/tracedb/env"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(f"VAULT_STORE={spec}\n")


def _home_env(tmp_path, text):
    p = tmp_path / "pwhome" / ".config/tracedb/env"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def test_main_store_without_config_refuses(tmp_path, monkeypatch):
    _bare(monkeypatch)
    spec, m = _main(tmp_path)
    monkeypatch.setenv("TRACEDB_STORE", spec)
    with pytest.raises(redact.RedactConfigError, match="unredacted"):
        m.put([("a.txt", b"Zorblax", None)])
    assert _written(tmp_path) == []


def test_main_store_named_only_in_the_account_env_file_refuses_under_fake_home(tmp_path, monkeypatch):
    """A sandbox with another HOME, another env file and no TRACEDB_STORE still hits the guard."""
    _bare(monkeypatch)
    spec, m = _main(tmp_path)
    _home_env(tmp_path, f"export TRACEDB_STORE={spec}/\n")
    monkeypatch.delenv("TRACEDB_STORE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    other = tmp_path / "other.env"
    other.write_text("TRACEDB_STORE=/elsewhere\n")
    monkeypatch.setenv("TRACEDB_ENV_FILE", str(other))
    with pytest.raises(redact.RedactConfigError, match="unredacted"):
        m.put([("a.txt", b"Zorblax", None)])
    assert _written(tmp_path) == []


def test_main_store_named_in_the_override_env_file_refuses(tmp_path, monkeypatch):
    _bare(monkeypatch)
    spec, m = _main(tmp_path)
    monkeypatch.delenv("TRACEDB_STORE", raising=False)
    other = tmp_path / "other.env"
    other.write_text(f"TRACEDB_STORE={spec}\n")
    monkeypatch.setenv("TRACEDB_ENV_FILE", str(other))
    with pytest.raises(redact.RedactConfigError, match="unredacted"):
        m.put([("a.txt", b"Zorblax", None)])


def test_main_store_with_config_redacts(tmp_path, terms, monkeypatch):
    spec, m = _main(tmp_path)
    monkeypatch.setenv("TRACEDB_STORE", spec)
    m.put([("a.txt", b"Zorblax", None)])
    assert m.read("a.txt") == alias("zorblax").encode()


def test_other_store_without_config_still_writes(tmp_path, monkeypatch):
    _bare(monkeypatch)
    spec, _ = _main(tmp_path)
    monkeypatch.setenv("TRACEDB_STORE", spec)
    _, o = _main(tmp_path, "scratch")
    o.put([("a.txt", b"Zorblax", None)])
    assert o.read("a.txt") == b"Zorblax"


def test_opt_out_in_the_account_env_file_allows_unredacted(tmp_path, monkeypatch):
    _bare(monkeypatch)
    spec, m = _main(tmp_path)
    _home_env(tmp_path, f"TRACEDB_STORE={spec}\nTRACEDB_REDACT_OFF=1\n")
    m.put([("a.txt", b"Zorblax", None)])
    assert m.read("a.txt") == b"Zorblax"
    assert redact.for_store("s3://any-bucket/x") is None


@pytest.mark.parametrize("where", ["process-env", "override-env-file", "not-1"])
def test_opt_out_anywhere_else_is_ignored(tmp_path, monkeypatch, where):
    _bare(monkeypatch)
    spec, m = _main(tmp_path)
    monkeypatch.setenv("TRACEDB_STORE", spec)
    if where == "process-env":
        monkeypatch.setenv("TRACEDB_REDACT_OFF", "1")
    elif where == "override-env-file":
        other = tmp_path / "other.env"
        other.write_text("TRACEDB_REDACT_OFF=1\n")
        monkeypatch.setenv("TRACEDB_ENV_FILE", str(other))
    else:
        _home_env(tmp_path, "TRACEDB_REDACT_OFF=yes\n")
    with pytest.raises(redact.RedactConfigError, match="unredacted"):
        m.put([("a.txt", b"Zorblax", None)])
    assert _written(tmp_path) == []


def test_opt_out_never_beats_a_marker(tmp_path, monkeypatch):
    _bare(monkeypatch)
    spec, m = _main(tmp_path)
    _home_env(tmp_path, f"TRACEDB_STORE={spec}\nTRACEDB_REDACT_OFF=1\n")
    marker = tmp_path / "pwhome/.local/share/tracedb/require-redaction"
    marker.parent.mkdir(parents=True)
    marker.write_text("")
    with pytest.raises(redact.RedactConfigError):
        m.put([("a.txt", b"Zorblax", None)])
    assert _written(tmp_path) == []


def test_store_guard_rechecks_markers_itself(tmp_path, monkeypatch):
    """With the opt-out set, a marker still refuses in for_store even if load() let it through."""
    _bare(monkeypatch)
    _home_env(tmp_path, "TRACEDB_REDACT_OFF=1\n")
    monkeypatch.setattr(redact, "load", lambda: None)
    marker = tmp_path / "marker"
    marker.write_text("")
    monkeypatch.setenv("TRACEDB_REDACT_REQUIRED_FILE", str(marker))
    with pytest.raises(redact.RedactConfigError, match="unredacted"):
        redact.for_store("s3://bkt/store")


def test_vault_store_without_config_still_byte_exact(tmp_path, monkeypatch):
    _bare(monkeypatch)
    spec, _ = _main(tmp_path)
    monkeypatch.setenv("TRACEDB_STORE", spec)
    vspec, v = _main(tmp_path, "vault")
    _home_vault(tmp_path, vspec)
    v.put([("home/k", b"Zorblax", None)])
    assert v.read("home/k") == b"Zorblax"


@pytest.mark.parametrize("spelling", ["s3://bkt/store", "s3://bkt/store/", "s3://bkt//store", " s3://bkt/store?profile=x&region=y",
                                      "s3://bkt/store//?profile=x"])
def test_main_store_spellings_match(monkeypatch, spelling):
    monkeypatch.setenv("TRACEDB_STORE", "s3://bkt/store")
    assert redact._store_key(spelling) in redact.main_stores()


def test_other_bucket_or_prefix_does_not_match(monkeypatch):
    monkeypatch.setenv("TRACEDB_STORE", "s3://bkt/store")
    for s in ("s3://bkt/store2", "s3://bkt", "s3://other/store", "/bkt/store"):
        assert redact._store_key(s) not in redact.main_stores()


def test_store_built_directly_on_the_main_s3_store_refuses(tmp_path, monkeypatch):
    """Store(S3Backend(bucket, prefix)) has no .spec; the guard takes it from the backend (no network: it refuses first)."""
    from tracedb.backend import S3Backend
    _bare(monkeypatch)
    monkeypatch.setenv("TRACEDB_STORE", "s3://bkt/store?profile=x")
    be = S3Backend.__new__(S3Backend)
    be.bucket, be.prefix = "bkt", "store/"
    s = Store(be, cache_dir=str(tmp_path / "c"), name="direct")
    with pytest.raises(redact.RedactConfigError, match="unredacted"):
        s.put([("a.txt", b"Zorblax", None)])


def test_store_built_directly_on_the_main_local_store_refuses(tmp_path, monkeypatch):
    _bare(monkeypatch)
    monkeypatch.setenv("TRACEDB_STORE", str(tmp_path / "main") + "/")
    s = Store(LocalBackend(tmp_path / "main"), cache_dir=str(tmp_path / "c"), name="direct")
    with pytest.raises(redact.RedactConfigError, match="unredacted"):
        s.put([("a.txt", b"Zorblax", None)])
    assert _written(tmp_path) == []


def test_any_s3_store_refuses_with_nothing_configured(tmp_path, monkeypatch):
    """Empty account home, no env file, no TRACEDB_STORE, an explicit s3 spec: still refused (no network: refuses first)."""
    from tracedb.store import open_store
    _bare(monkeypatch)
    for k in ("TRACEDB_STORE", "VAULT_STORE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    for spec in ("s3://bkt/store", "s3://bkt/sibling", "s3://other-bucket", "s3://bkt//store/"):
        s = open_store(spec, cache_dir=str(tmp_path / "c"))
        with pytest.raises(redact.RedactConfigError, match="unredacted"):
            s.put([("a.txt", b"Zorblax", None)])


def test_s3_vault_store_is_exempt(tmp_path, monkeypatch):
    _bare(monkeypatch)
    monkeypatch.setenv("TRACEDB_STORE", "s3://bkt/store")
    _home_vault(tmp_path, "s3://vault-bkt/v")
    assert redact.for_store("s3://vault-bkt/v") is None
    with pytest.raises(redact.RedactConfigError):
        redact.for_store("s3://vault-bkt/v2")


def test_local_non_main_store_still_off(tmp_path, monkeypatch):
    _bare(monkeypatch)
    monkeypatch.setenv("TRACEDB_STORE", "s3://bkt/store")
    assert redact.for_store(str(tmp_path / "scratch")) is None


def test_direct_s3_vault_store_is_exempt_by_its_backend_spec(tmp_path, monkeypatch):
    """Store(S3Backend(vault bucket, prefix)) is the vault: its backend spec carries bucket and prefix, so it matches."""
    from tracedb.backend import S3Backend
    _bare(monkeypatch)
    monkeypatch.setenv("TRACEDB_STORE", "s3://bkt/store")
    _home_vault(tmp_path, "s3://vault-bkt/store")
    be = S3Backend.__new__(S3Backend)
    be.bucket, be.prefix = "vault-bkt", "store/"
    assert be.spec == "s3://vault-bkt/store/"
    assert redact.for_store(be.spec) is None


@pytest.mark.parametrize("vault", ["s3://bkt/store", "s3://bkt/store/", "s3://bkt/sibling"])
def test_caller_env_vault_store_never_exempts(tmp_path, monkeypatch, vault):
    """VAULT_STORE in the caller's own env (or the override env file) is not the vault: no raw write to S3 that way."""
    _bare(monkeypatch)
    monkeypatch.delenv("TRACEDB_STORE", raising=False)
    _home_env(tmp_path, "TRACEDB_STORE=s3://bkt/store\n")
    monkeypatch.setenv("VAULT_STORE", vault)
    other = tmp_path / "other.env"
    other.write_text(f"VAULT_STORE={vault}\n")
    monkeypatch.setenv("TRACEDB_ENV_FILE", str(other))
    with pytest.raises(redact.RedactConfigError, match="unredacted"):
        redact.for_store(vault)


@pytest.mark.parametrize("vault", ["s3://bkt/store", "s3://bkt/vault", "s3://bkt"])
def test_home_vault_in_a_main_bucket_never_exempts(tmp_path, monkeypatch, vault):
    """Even the account env file cannot make a store in a main-store bucket the vault (main named by any source)."""
    _bare(monkeypatch)
    monkeypatch.delenv("TRACEDB_STORE", raising=False)
    other = tmp_path / "other.env"
    other.write_text("TRACEDB_STORE=s3://bkt/store\n")
    monkeypatch.setenv("TRACEDB_ENV_FILE", str(other))
    _home_vault(tmp_path, vault)
    assert redact.exempt_store(vault) is False
    with pytest.raises(redact.RedactConfigError, match="unredacted"):
        redact.for_store(vault)


def test_home_vault_separate_bucket_is_exempt_with_terms_loaded(tmp_path, terms, monkeypatch):
    monkeypatch.setenv("TRACEDB_STORE", "s3://bkt/store")
    _home_vault(tmp_path, "s3://vault-bkt/store")
    assert redact.for_store("s3://vault-bkt/store?profile=x") is None
    assert redact.for_store("s3://bkt/store") is not None


@pytest.mark.parametrize("where", ["process-env", "override-env-file"])
def test_caller_named_vault_in_another_bucket_is_not_the_vault(tmp_path, monkeypatch, where):
    """A caller cannot make any bucket its raw-write vault: only the account env file names the vault."""
    _bare(monkeypatch)
    monkeypatch.setenv("TRACEDB_STORE", "s3://bkt/store")
    _home_vault(tmp_path, "s3://vault-bkt/store")
    if where == "process-env":
        monkeypatch.setenv("VAULT_STORE", "s3://drop-bkt/x")
    else:
        other = tmp_path / "other.env"
        other.write_text("VAULT_STORE=s3://drop-bkt/x\n")
        monkeypatch.setenv("TRACEDB_ENV_FILE", str(other))
    assert redact.exempt_store("s3://drop-bkt/x") is False
    with pytest.raises(redact.RedactConfigError, match="unredacted"):
        redact.for_store("s3://drop-bkt/x")


MULTI = "Glorp-Vantix"  # a made-up two-word term, listed with a hyphen
FORMS = ["glorp vantix", "glorp  vantix", "glorp_vantix", "glorpvantix", "glorp.vantix", "glorp/vantix", "glorp-vantix"]


@pytest.fixture
def multi(tmp_path, monkeypatch):
    p = tmp_path / "terms.txt"
    p.write_text(f"Zorblax\n{MULTI}\n")
    monkeypatch.setenv("TRACEDB_REDACT_TERMS", str(p))
    for k in ("TRACEDB_REDACT_TERMS_SHA", "TRACEDB_REDACT_PATTERNS", "TRACEDB_REDACT_PATTERNS_SHA", "TRACEDB_REDACT_ALIAS"):
        monkeypatch.delenv(k, raising=False)
    return redact.load()


@pytest.mark.parametrize("form", FORMS + [f.title() for f in FORMS] + ["GlorpVantix", "GLORP - VANTIX"])
def test_multi_word_term_redacts_every_separator_form_to_one_alias(multi, form):
    out, n = multi.text(f"call {form} today")
    assert (out, n) == (f"call {alias(MULTI)} today", 1)


@pytest.mark.parametrize("text", ["glorp    vantix", "glorp - - vantix", "vantix glorp", "glorpy vantix",
                                  "glorp vantixes", "myglorp vantix"])
def test_multi_word_term_leaves_far_apart_reordered_or_longer_words(multi, text):
    assert multi.text(text) == (text, 0)


def test_one_word_term_is_unchanged_by_the_multi_word_rule(multi):
    assert multi.text("Zorblax and zorb lax") == (f"{alias('Zorblax')} and zorb lax", 1)


def test_multi_word_variant_is_redacted_on_put(st, multi):
    st.put([("n.md", b"met glorp_vantix ops", None)])
    assert st.read("n.md") == f"met {alias(MULTI)} ops".encode()


def test_a_long_term_next_to_a_digit_is_redacted(terms):
    r = redact.load()
    for s in ("Zorblax2-tools", "v2zorblax", "repos/zorblax2/x", "ZORBLAX10"):
        assert alias("zorblax") in r.text(s)[0], s
    assert r.text("Zorblaxian and xzorblax")[1] == 0


def test_a_short_term_is_not_matched_next_to_a_digit(terms):
    terms.write_text("qzx\nZorblax\n")
    r = redact.load()
    assert r.text("a9qzx1b")[1] == 0
    assert r.text("the qzx/zorblax3 path") == (f"the {alias('qzx')}/{alias('zorblax')}3 path", 2)
    assert r.text("no terms here at all") == ("no terms here at all", 0)


def test_a_digit_joined_repo_name_is_put_and_found_under_its_alias(st, terms):
    st.put([("repos/zorblax2-tools/.git-bundle/manifest.json", b"{}", None)])
    name = redact.load().text("zorblax2-tools")[0]
    assert name == alias("zorblax") + "2-tools"
    assert st.locate(f"repos/{name}/.git-bundle/manifest.json") is not None
    assert st.locate("repos/zorblax2-tools/.git-bundle/manifest.json") is None


def _publish_ops():
    import importlib.util
    import pathlib
    spec = importlib.util.spec_from_file_location("publish_ops", pathlib.Path(__file__).parents[1] / "tools/publish_ops.py")
    po = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(po)
    return po


def test_publish_raw_term_in_local_page_is_not_a_conflict(st, terms, tmp_path, monkeypatch):
    """publish_root end to end (store and ontology stubbed): publish, edit the local page (still raw), publish again.
    The 2nd publish must put the edit, not report a conflict, and every path the store or the state file holds is aliased."""
    import sys
    import types
    po = _publish_ops()
    src = tmp_path / "ops-src"
    (src / "zorblax-box").mkdir(parents=True)
    page = src / "zorblax-box" / "README.md"
    monkeypatch.setattr(po, "STATE", tmp_path / "state")
    monkeypatch.setattr(po, "DSTS", [])
    monkeypatch.setitem(po.SOURCES, "ops", (src, "*/README.md", "ops"))
    store_mod = sys.modules[Store.__module__]   # publish_root imports open_store from the Store class's module
    monkeypatch.setattr(store_mod, "open_store", lambda _label: st)
    import inspect
    import re
    pkg = re.search(r"from (\w+)\.build import build", inspect.getsource(po.publish_root)).group(1)  # the ontology package
    onto = types.ModuleType(pkg)
    b, pu = types.ModuleType(pkg + ".build"), types.ModuleType(pkg + ".publish")
    b.build = lambda lines, **kw: ([], None)
    pu.publish = lambda *a, **kw: {"nodes": 0, "attempts": 1}
    for name, mod in ((pkg, onto), (pkg + ".build", b), (pkg + ".publish", pu)):
        monkeypatch.setitem(sys.modules, name, mod)
    puts = []
    real_put = st.put
    monkeypatch.setattr(st, "put", lambda items, **kw: (puts.append([i[0] for i in items]), real_put(items, **kw))[1])

    page.write_text("# x\nZorblaxBot runs here\n")
    po.publish_root("ops", dry_run=False)
    page.write_text("# x\nZorblaxBot runs here\nnew line\n")  # a local edit still holding the raw form
    assert po.publish_root("ops", dry_run=False) == []         # no conflict reported
    assert len(puts) == 2 and puts[0] == puts[1] and "orblax" not in puts[1][0].lower()
    [e] = st.ls("ops/", limit=100)
    assert e["path"] == puts[1][0] and b"Zorblax" not in st.read(e["path"]) and b"new line" in st.read(e["path"])
    state = (tmp_path / "state" / "ops.shas.json").read_text()
    assert "orblax" not in state.lower() and e["sha"] in state
    assert not page.with_name("README.md.remote").exists()


def test_state_file_is_private_from_creation_even_over_a_wider_old_file(tmp_path, monkeypatch):
    po = _publish_ops()
    d = tmp_path / "state"
    d.mkdir()
    f = d / "ops.shas.json"
    f.write_text("old")
    f.chmod(0o644)
    seen = []
    real = po.os.replace
    monkeypatch.setattr(po.os, "replace", lambda a, b: (seen.append(oct(os.stat(a).st_mode & 0o777)), real(a, b))[1])
    old = os.umask(0o022)
    try:
        po.write_private(f, '{"a": 1}')
    finally:
        os.umask(old)
    assert seen == ["0o600"]
    assert (oct(f.stat().st_mode & 0o777), f.read_text()) == ("0o600", '{"a": 1}')
    assert sorted(p.name for p in d.iterdir()) == ["ops.shas.json"]


class _FakeStore:
    def __init__(self, pages):
        self.pages = pages

    def locate(self, path):
        b = self.pages.get(path)
        return {"sha": hashlib.sha256(b).hexdigest()} if b is not None else None

    def read(self, path, max_bytes=-1):
        return self.pages[path]


class _Aliaser:
    def data(self, b):
        return b.replace(b"Qq", b"redacted-qq"), None


B = b"# x\nredacted-qq runs here\nsecond\n"   # the page as the store kept it at the last publish


@pytest.mark.parametrize("record, remote, local, conflict", [
    # the store only added a line and the local page holds it plus its own: put
    ({"body": B}, B + b"from elsewhere\n", B + b"from elsewhere\nnew line\n", False),
    # a line scrubbed on the store side (R = B minus a line), local added one: a put would undo the scrub
    ({"body": B}, b"# x\nredacted-qq runs here\n", B + b"new line\n", True),
    # the store holds a line twice, the local page once: a put would drop one
    ({"body": B}, B + b"second\n", B + b"new line\n", True),
    # a line only the store has
    ({"body": B}, B + b"edited elsewhere\n", B + b"new line\n", True),
    # a record without the body (before 2026-12-11) never merges
    ({}, B + b"from elsewhere\n", B + b"from elsewhere\nnew line\n", True),
    # the body was recorded with a raw term, which the store's term list now aliases: still the same line
    ({"body": b"# x\nQq runs here\nsecond\n"}, B + b"from elsewhere\n", B + b"from elsewhere\nnew line\n", False),
])
def test_guard_merges_only_when_no_line_is_lost_either_side(tmp_path, monkeypatch, record, remote, local, conflict):
    """Both the local page and the store's copy changed since the last publish (P). The local page is put only when
    the store side removed no line of the last published body and the local page keeps every line of the store's copy."""
    import json
    po = _publish_ops()
    monkeypatch.setattr(po, "STATE", tmp_path)
    path, f = "memory/p/README.md", tmp_path / "p.md"
    f.write_bytes(b"local")
    P = hashlib.sha256(b"an older text\n").hexdigest()
    rec = {"sha": P, "body": record["body"].decode()} if "body" in record else P
    (tmp_path / "memory.shas.json").write_text(json.dumps({path: rec}))
    fs = _FakeStore({path: remote})
    fs.redactor = lambda: _Aliaser()
    keep, last, _, conflicts = po.guard(fs, "memory", [(path, local, {})], [f])
    assert (conflicts, [k[0] for k in keep]) == (([path], []) if conflict else ([], [path]))
    assert f.with_name("p.md.remote").exists() == conflict
    assert f.read_bytes() == b"local"


def test_guard_records_the_body_and_reads_it_back(tmp_path, monkeypatch):
    """An unchanged page is recorded with its body; the next run merges against that body."""
    import json
    po = _publish_ops()
    monkeypatch.setattr(po, "STATE", tmp_path)
    path, f = "memory/p/README.md", tmp_path / "p.md"
    fs = _FakeStore({path: B})
    _, last, sp, _ = po.guard(fs, "memory", [(path, B, {})], [f])
    sp.write_text(json.dumps(last))
    assert json.loads(sp.read_text())[path] == {"sha": hashlib.sha256(B).hexdigest(), "body": B.decode()}
    fs.pages[path] = B + b"from elsewhere\n"
    keep, _, _, conflicts = po.guard(fs, "memory", [(path, B + b"from elsewhere\nmine\n", {})], [f])
    assert (conflicts, [k[0] for k in keep]) == ([], [path])


def test_a_conflict_skips_its_page_and_every_root_still_publishes(tmp_path, monkeypatch):
    """main: a root with a conflict does not stop the later roots; the conflicts are listed and the run exits nonzero."""
    import json
    import sys
    po = _publish_ops()
    monkeypatch.setattr(po, "STATE", tmp_path)
    monkeypatch.setattr(po, "STORE", "x")
    monkeypatch.setattr(po, "DSTS", ["d"])
    roots = list(po.SOURCES)
    ran = []
    monkeypatch.setattr(po, "publish_root", lambda r, dry: ran.append(r) or ([f"{r}/p/README.md"] if r == roots[0] else []))
    monkeypatch.setattr(sys, "argv", ["publish_ops.py", "--root", "all"])
    with pytest.raises(SystemExit) as ex:
        po.main()
    assert ex.value.code and "1 CONFLICT" in str(ex.value.code)   # nonzero: the unit fails and alerts
    assert ran == roots
    assert json.loads((tmp_path / "conflicts.json").read_text()) == [f"{roots[0]}/p/README.md"]
