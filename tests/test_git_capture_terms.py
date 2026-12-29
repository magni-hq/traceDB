"""A repo bundle is uploaded as a blob, past Store.put's redaction: when the history holds a configured redaction term
(commit message, diff, ref name, tag message) the bundle goes to the vault store, never the main one."""
import json, os, subprocess, sys
from pathlib import Path
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))


def git(repo, *a):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a],
                   check=True, capture_output=True)


@pytest.fixture
def gc(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACEDB_WORK", str(tmp_path / "work"))
    (tmp_path / "work" / "logs").mkdir(parents=True)
    terms = tmp_path / "terms.txt"
    terms.write_text("Zorblax\n")  # made-up term
    monkeypatch.setenv("TRACEDB_REDACT_TERMS", str(terms))
    for k in ("TRACEDB_REDACT_TERMS_SHA", "TRACEDB_REDACT_PATTERNS", "TRACEDB_REDACT_PATTERNS_SHA", "TRACEDB_REDACT_ALIAS",
              "VAULT_STORE", "TRACEDB_STORE"):
        monkeypatch.delenv(k, raising=False)
    sys.modules.pop("git_capture", None)
    import git_capture
    return git_capture


def repo_with(tmp_path, where):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    (r / "a.txt").write_text("plain\n")
    git(r, "add", "a.txt")
    git(r, "commit", "-q", "-m", "fix for Zorblax" if where == "message" else "plain")
    if where == "diff":
        (r / "a.txt").write_text("see zorblax\n"); git(r, "commit", "-q", "-am", "plain 2")
        (r / "a.txt").write_text("gone\n"); git(r, "commit", "-q", "-am", "plain 3")
    elif where == "ref":
        git(r, "branch", "for-Zorblax")
    elif where == "merge":  # text only a merge commit introduces: plain `log -p` shows no merge diff
        git(r, "checkout", "-q", "-b", "side"); (r / "b.txt").write_text("b\n"); git(r, "add", "b.txt")
        git(r, "commit", "-q", "-m", "plain side"); git(r, "checkout", "-q", "main")
        (r / "c.txt").write_text("c\n"); git(r, "add", "c.txt"); git(r, "commit", "-q", "-m", "plain main")
        git(r, "merge", "-q", "--no-commit", "side"); (r / "a.txt").write_text("zorblax\n"); git(r, "add", "a.txt")
        git(r, "commit", "-q", "-m", "merge"); git(r, "branch", "-q", "-D", "side")
    elif where == "binattr":  # .gitattributes marks it binary: plain `log -p` prints only "Binary files differ"
        (r / ".gitattributes").write_text("*.txt binary\n"); (r / "a.txt").write_text("zorblax\n")
        git(r, "add", "."); git(r, "commit", "-q", "-m", "plain 2")
    elif where == "textconv":  # a diff driver that hides the text: log -p shows its output, not the file
        (r / ".gitattributes").write_text("*.txt diff=hide\n"); git(r, "config", "diff.hide.textconv", "true")
        (r / "a.txt").write_text("zorblax\n"); git(r, "add", "."); git(r, "commit", "-q", "-m", "plain 2")
    elif where == "realbinary":
        (r / "d.bin").write_bytes(b"\0\x01 Zorblax \0"); git(r, "add", "d.bin"); git(r, "commit", "-q", "-m", "plain 2")
    elif where == "committer":  # the default log format shows only the author
        (r / "a.txt").write_text("two\n"); git(r, "add", "a.txt")
        subprocess.run(["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q",
                        "-m", "plain 2"], check=True, capture_output=True,
                       env={**os.environ, "GIT_COMMITTER_NAME": "Zorblax bot", "GIT_COMMITTER_EMAIL": "c@example.invalid"})
    elif where == "tag":
        git(r, "tag", "-a", "v1", "-m", "release for Zorblax")
    return r


def run_capture(gc, tmp_path, r):
    from tracedb.store import open_store
    st, vt = (open_store(str(tmp_path / n), cache_dir=str(tmp_path / ("c" + n))) for n in ("main", "vault"))
    args = {"force": True, "dry": False, "maxscan": 60, "scratch": True}
    res = gc.capture(str(r / ".git"), [str(r)], "repos/x/.git-bundle/", st, vt, args, {})
    blobs = lambda root: [p for p in (tmp_path / root).rglob("*") if p.is_file() and "blobs" in p.parts]
    return res, st, vt, blobs


@pytest.mark.parametrize("where", ["message", "diff", "ref", "tag", "merge", "binattr", "textconv", "realbinary", "committer"])
def test_history_with_a_term_goes_to_the_vault(gc, tmp_path, where):
    res, st, vt, blobs = run_capture(gc, tmp_path, repo_with(tmp_path, where))
    assert res["scan_hits"] > 0 and res["bundle_location"] == "vault"
    assert vt.locate("repos/x/.git-bundle/repo.bundle") is not None
    assert st.locate("repos/x/.git-bundle/repo.bundle") is None and blobs("main") == []
    man = json.loads(st.read("repos/x/.git-bundle/manifest.json"))
    assert man["bundle"]["location"] == "vault" and b"Zorblax" not in st.read("repos/x/.git-bundle/commits.jsonl")


def test_clean_history_stays_in_main(gc, tmp_path):
    res, st, vt, blobs = run_capture(gc, tmp_path, repo_with(tmp_path, "none"))
    assert (res["scan_hits"], res["bundle_location"]) == (0, "main")
    assert st.locate("repos/x/.git-bundle/repo.bundle") is not None and blobs("main") != []


def test_broken_term_config_captures_nothing(gc, tmp_path, monkeypatch):
    monkeypatch.setenv("TRACEDB_REDACT_TERMS", str(tmp_path / "missing.txt"))
    from tracedb import redact
    with pytest.raises(redact.RedactConfigError):
        run_capture(gc, tmp_path, repo_with(tmp_path, "message"))


@pytest.mark.parametrize("where,seconds", [("none", 60), ("diff", 60), ("none", -1)])
def test_scan_reaps_log_and_closes_pipe(gc, tmp_path, monkeypatch, where, seconds):
    repo = repo_with(tmp_path, where)
    original = subprocess.Popen
    logs = []

    def track(cmd, *args, **kwargs):
        proc = original(cmd, *args, **kwargs)
        if "log" in cmd:
            logs.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", track)
    hits = gc.scan_history(str(repo), seconds)
    if seconds < 0:
        assert hits == -1
    elif where == "diff":
        assert hits > 0
    else:
        assert hits == 0
    log, = logs
    assert log.returncode is not None and log.stdout.closed
