import hashlib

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
    monkeypatch.setenv("VAULT_STORE", vault + "/")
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
    monkeypatch.setenv("VAULT_STORE", main + "/")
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
    monkeypatch.setenv("VAULT_STORE", vault)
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
