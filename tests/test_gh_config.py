"""GitHub capture / harvest name no personal account in the public tree: gh_capture's owner is --owner, else
TRACEDB_GH_OWNER, else the organization magni-hq; git_capture's account-named home dirs come from
GITCAP_*_EXTRA; github_harvest reads its accounts from a machine-local JSON config; every GitHub URL in the docs is
the organization's."""
import importlib, json, os, re, subprocess, sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))


@pytest.fixture
def gh_capture(monkeypatch, tmp_path):
    monkeypatch.setenv("TRACEDB_WORK", str(tmp_path))
    monkeypatch.delenv("TRACEDB_GH_OWNER", raising=False)
    for m in ("gh_capture", "git_capture"):
        sys.modules.pop(m, None)
    import gh_capture as G
    calls = []

    def fake_run(args, **kw):
        calls.append(list(args))
        return subprocess.CompletedProcess(args, 1, "", "stop here")       # stop right after the owner is chosen
    monkeypatch.setattr(G.subprocess, "run", fake_run)
    G.calls = calls
    return G


def test_no_env_captures_the_organization(gh_capture, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["gh_capture.py"])
    gh_capture.main()
    assert gh_capture.calls[0][:4] == ["gh", "repo", "list", "magni-hq"]


def test_empty_env_still_means_the_organization(gh_capture, monkeypatch):
    monkeypatch.setenv("TRACEDB_GH_OWNER", "  ")
    monkeypatch.setattr(sys, "argv", ["gh_capture.py"])
    gh_capture.main()
    assert gh_capture.calls[0][3] == "magni-hq"


def test_owner_from_env(gh_capture, monkeypatch):
    monkeypatch.setenv("TRACEDB_GH_OWNER", "acct-from-env")
    monkeypatch.setattr(sys, "argv", ["gh_capture.py"])
    assert gh_capture.main() == 2                                               # the fake list call failed
    assert gh_capture.calls[0][:4] == ["gh", "repo", "list", "acct-from-env"]


def test_owner_flag_beats_env(gh_capture, monkeypatch):
    monkeypatch.setenv("TRACEDB_GH_OWNER", "acct-from-env")
    monkeypatch.setattr(sys, "argv", ["gh_capture.py", "--owner", "acct-from-flag"])
    gh_capture.main()
    assert gh_capture.calls[0][3] == "acct-from-flag"


def _git_capture(monkeypatch, tmp_path, **env):
    monkeypatch.setenv("TRACEDB_WORK", str(tmp_path))
    for k in ("GITCAP_RELEVANT_EXTRA", "GITCAP_IRRELEVANT_EXTRA"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    sys.modules.pop("git_capture", None)
    return importlib.import_module("git_capture")


def test_git_capture_extras_come_from_the_env(monkeypatch, tmp_path):
    G = _git_capture(monkeypatch, tmp_path)
    assert not G.RELEVANT.search("acct-home-x/") and not G.IRRELEVANT.search("year-acct-dir/")
    assert G.RELEVANT.search("traceDB/") and G.IRRELEVANT.search("src/")         # the built-in lists still work
    G = _git_capture(monkeypatch, tmp_path, GITCAP_RELEVANT_EXTRA="acct-home-x|other.name",
                     GITCAP_IRRELEVANT_EXTRA="year-acct-dir")
    assert G.RELEVANT.search("acct-home-x/") and G.RELEVANT.search("ACCT-HOME-X/sub/")   # RELEVANT is case-blind
    assert G.RELEVANT.search("other.name/") and not G.RELEVANT.search("otherXname/")     # names are literal
    assert G.IRRELEVANT.search("year-acct-dir/") and G.IRRELEVANT.search("src/")
    assert G.RELEVANT.search("traceDB/")


def _harvest(monkeypatch, cfg):
    monkeypatch.setenv("TRACEDB_GH_HARVEST_CONFIG", str(cfg))
    sys.modules.pop("github_harvest", None)
    return importlib.import_module("github_harvest")


def test_harvest_without_config_is_the_organization_only(monkeypatch, tmp_path):
    H = _harvest(monkeypatch, tmp_path / "missing.json")
    assert H.load_config() == ({"magni-hq": "*"}, [None])                      # None = gh's current login


def test_harvest_token_call_uses_the_login_only_when_named(monkeypatch, tmp_path):
    H = _harvest(monkeypatch, tmp_path / "missing.json")
    src = (TOOLS / "github_harvest.py").read_text()
    assert '["gh", "auth", "token"] + (["-u", acct] if acct else [])' in src


def test_harvest_reads_accounts_from_its_config(monkeypatch, tmp_path):
    cfg = tmp_path / "h.json"
    cfg.write_text(json.dumps({"include": {"org-a": "*", "user-b": "r1 r2", "user-c": ["r3"]}, "auth_accounts": ["login1"]}))
    H = _harvest(monkeypatch, cfg)
    inc, acc = H.load_config()
    assert inc == {"org-a": "*", "user-b": ["r1", "r2"], "user-c": ["r3"]} and acc == ["login1"]
    cfg.write_text(json.dumps({"include": {}, "auth_accounts": ["login1"]}))
    with pytest.raises(SystemExit, match="non-empty"):
        H.load_config()


@pytest.mark.parametrize("name", ["README.md", "README.spec.yml", "docs/SYNC_BOX.md"])
def test_doc_github_links_are_the_organizations(name):
    text = (ROOT / name).read_text()
    owners = set(re.findall(r"github\.com/([A-Za-z0-9_.-]+)/", text)) | set(re.findall(r"repo: ([A-Za-z0-9_.-]+)/", text))
    assert owners <= {"magni-hq"}, owners


def test_the_only_default_capture_owner_is_the_organization():
    src = (TOOLS / "gh_capture.py").read_text()
    assert re.findall(r'or "([A-Za-z0-9_.-]+)"\)', src) == ["magni-hq"]
