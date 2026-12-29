"""Bootstrap scripts reach AWS over TLS 1.3 only: s3get / aws13 / sts_who / secret_to_profile (tools/bootstrap.sh,
tools/box_bootstrap.sh), tools/s3_sync.py and tools/s3_manifests.py. The aws CLI only presigns and exports credentials
(a fake one here); curl and the floored Python client do the network part. Credentials never reach argv, files or logs."""
import json, os, re, shutil, socket, ssl, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import pytest

from test_tls13_floor import TLS13, HelloCapture, aws_env, cert  # noqa: F401  (fixtures + the ClientHello listener)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [ROOT / "tools" / "bootstrap.sh", ROOT / "tools" / "box_bootstrap.sh"]
LOGIN_AK, LOGIN_SK, LOGIN_TOKEN = "AKIDLOGINTEST", "loginSecret/abc+123", "loginToken+xyz/987="
KEY_ID, KEY_SECRET = "AKIDFROMSECRET", "secretFromVault/Q+42"
pytestmark = pytest.mark.skipif(not shutil.which("curl"), reason="needs curl")


def block(path, name):
    s = path.read_text()
    m = re.search(rf"^# --- {name}:.*?^# --- end {name} ---$", s, re.S | re.M)
    assert m, f"{path.name}: no {name} block"
    return m.group(0)


def code_lines(path):
    return [l for l in path.read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]


def fake_aws(d: Path, presign_url="https://127.0.0.1:9/k"):
    """A stand-in aws CLI: 'configure export-credentials' prints login credentials; 's3 presign' prints a URL; anything
    else (a network call) fails loudly."""
    (d / "aws").write_text(f"""#!/bin/sh
echo "$@" >> "{d}/aws.argv"
case "$1 $2" in
  "configure export-credentials") printf '%s' '{json.dumps({"Version": 1, "AccessKeyId": LOGIN_AK, "SecretAccessKey": LOGIN_SK, "SessionToken": LOGIN_TOKEN})}' ;;
  "s3 presign") cat "{d}/presign.url" ;;
  *) echo "fake aws: no network calls allowed: $*" >&2; exit 9 ;;
esac
""")
    (d / "aws").chmod(0o755)
    (d / "presign.url").write_text(presign_url + "\n", newline="")
    real = shutil.which("curl")
    (d / "curl").write_text(f'#!/bin/sh\nprintf "%s\\n" "$*" >> "{d}/curl.argv"\nexec "{real}" "$@"\n')
    (d / "curl").chmod(0o755)


def run_helper(tmp, script_body, env_extra=None, path=SCRIPTS[0]):
    helpers = block(path, "tls13 helpers") + ("\n" + block(path, "secret_to_profile") if path == SCRIPTS[0] else "")
    env = {"PATH": f"{tmp}:/usr/bin:/bin", "HOME": str(tmp / "home"), "LANG": "C", **(env_extra or {})}
    (tmp / "home").mkdir(exist_ok=True)
    return subprocess.run(["bash", "-c", "set -euo pipefail\n" + helpers + "\n" + script_body], capture_output=True,
                          text=True, env=env, timeout=60)


class Handler(BaseHTTPRequestHandler):
    routes = {}
    seen = []

    def _serve(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        Handler.seen.append({"path": self.path, "headers": dict(self.headers), "body": body.decode("utf-8", "replace")})
        code, data = Handler.routes.get(self.path.split("?")[0], (404, b"no"))
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = _serve

    def log_message(self, *a):
        pass


@pytest.fixture
def https(cert):
    """A loopback HTTPS server (TLS 1.3 max unless changed) with routes {path: (code, bytes)}."""
    servers = []

    def start(routes, max_version=ssl.TLSVersion.TLSv1_3):
        Handler.routes, Handler.seen = routes, []
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(*cert)
        ctx.maximum_version = max_version
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"https://127.0.0.1:{srv.server_address[1]}"
    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


# static: what the scripts may still contain
def test_the_helper_block_is_identical_in_both_scripts():
    assert block(SCRIPTS[0], "tls13 helpers") == block(SCRIPTS[1], "tls13 helpers")


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_no_aws_cli_network_call_and_every_curl_is_tls13(path):
    lines = code_lines(path)
    net = [l for l in lines if re.search(r"\baws\s+(s3\s+(cp|sync|ls|mv|rm)|sts|secretsmanager|ssm|ec2)\b", l)]
    assert net == []
    curls = [l for l in lines if re.search(r"(^|[|;&]|\$\(|\bthen|\bdo)\s*curl\s", l)]   # curl as a command
    assert curls and all("--tlsv1.3" in l for l in curls), [l for l in curls if "--tlsv1.3" not in l]
    assert all("--proto =https" in l for l in curls), [l for l in curls if "--proto =https" not in l]


def github_owners(text):
    return set(re.findall(r"github(?:usercontent)?\.com/([A-Za-z0-9_.-]+)/", text))


def foreign_owners(text):
    """GitHub URL owners other than the organization (empty = clean)."""
    return github_owners(text) - {"magni-hq"}


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_no_clone_from_a_personal_account(path):
    assert foreign_owners(path.read_text()) == set()                           # every GitHub URL is the org's
    if path.name == "box_bootstrap.sh":
        assert github_owners(path.read_text()) == {"magni-hq"}                 # it clones: the check is not vacuous


@pytest.mark.parametrize("url", ["https://github.com/someone-else/traceDB.git",
                                 "https://raw.githubusercontent.com/someone-else/traceDB/main/tools/box_bootstrap.sh"])
def test_the_owner_check_catches_a_foreign_owner(url):
    """Negative fixture: the check fires on a non-org owner (the real scripts are clean, so they never exercise it)."""
    text = f"git clone -q https://github.com/magni-hq/traceDB.git traceDB\ncurl -fsSL {url} | bash\n"
    assert foreign_owners(text) == {"someone-else"}


# wire: what each helper offers
def test_s3get_offers_tls13_only(tmp_path):
    cap = HelloCapture()
    fake_aws(tmp_path, f"https://127.0.0.1:{cap.port}/k")
    run_helper(tmp_path, "s3get s3://b/k - || true")
    assert cap.wait() == [TLS13]


def test_sts_who_offers_tls13_only(tmp_path):
    cap = HelloCapture()
    fake_aws(tmp_path)
    run_helper(tmp_path, "sts_who lab us-east-1 Account || true", {"STS_URL": f"https://127.0.0.1:{cap.port}/"})
    assert cap.wait() == [TLS13]


def test_s3get_refuses_a_tls12_only_server(tmp_path, https, cert):
    url = https({"/k": (200, b"payload")}, max_version=ssl.TLSVersion.TLSv1_2)
    fake_aws(tmp_path, f"{url}/k")
    r = run_helper(tmp_path, "s3get s3://b/k -", {"CURL_CA_BUNDLE": cert[0]})
    assert r.returncode != 0 and "payload" not in r.stdout
    assert Handler.seen == []


def test_s3get_fetches_over_tls13(tmp_path, https, cert):
    url = https({"/k": (200, b"payload")})
    fake_aws(tmp_path, f"{url}/k")
    r = run_helper(tmp_path, "s3get s3://b/k -", {"CURL_CA_BUNDLE": cert[0]})
    assert (r.returncode, r.stdout) == (0, "payload")
    assert "s3 presign s3://b/k --expires-in 300" in (tmp_path / "aws.argv").read_text()


def test_s3get_refuses_a_presign_that_is_not_https(tmp_path):
    fake_aws(tmp_path, "http://127.0.0.1:9/k")
    r = run_helper(tmp_path, "s3get s3://b/k -")
    assert r.returncode != 0 and "presign gave no https URL" in r.stderr


def test_sts_who_signs_with_the_exported_credentials_and_parses_the_field(tmp_path, https, cert):
    xml = b"<GetCallerIdentityResponse><GetCallerIdentityResult><Arn>arn:aws:sts::1:assumed-role/r/i</Arn>" \
          b"<Account>123456789012</Account></GetCallerIdentityResult></GetCallerIdentityResponse>"
    url = https({"/": (200, xml)})
    fake_aws(tmp_path)
    r = run_helper(tmp_path, "sts_who lab us-east-1 Account; sts_who '' us-east-1 Arn",
                   {"CURL_CA_BUNDLE": cert[0], "STS_URL": url + "/"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["123456789012", "arn:aws:sts::1:assumed-role/r/i"]
    h = Handler.seen[0]["headers"]
    assert h["Authorization"].startswith(f"AWS4-HMAC-SHA256 Credential={LOGIN_AK}/") and "/us-east-1/sts/aws4_request" in h["Authorization"]
    assert h["x-amz-security-token"] == LOGIN_TOKEN
    argv = (tmp_path / "aws.argv").read_text().splitlines()
    assert argv == ["configure export-credentials --profile lab --format process",
                    "configure export-credentials --format process"]


def test_secret_to_profile_writes_only_the_credentials_file(tmp_path, https, cert):
    resp = json.dumps({"Name": "s", "SecretString": json.dumps({"AccessKeyId": KEY_ID, "SecretAccessKey": KEY_SECRET})})
    url = https({"/": (200, resp.encode())})
    fake_aws(tmp_path)
    r = run_helper(tmp_path, 'secret_to_profile lab "my/secret" us-east-1 lab-key',
                   {"CURL_CA_BUNDLE": cert[0], "SECRETS_URL": url + "/"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "wrote profile lab-key (key not shown)"
    cred = tmp_path / "home" / ".aws" / "credentials"
    assert oct(cred.stat().st_mode & 0o777) == "0o600"
    assert KEY_SECRET in cred.read_text() and KEY_ID in cred.read_text()
    req = Handler.seen[0]
    assert json.loads(req["body"]) == {"SecretId": "my/secret"}
    assert req["headers"]["X-Amz-Target"] == "secretsmanager.GetSecretValue"
    assert "/us-east-1/secretsmanager/aws4_request" in req["headers"]["Authorization"]
    # no secret (the vault key, the login secret, the login token) in output, argv or any other file
    for s in (KEY_SECRET, LOGIN_SK, LOGIN_TOKEN):
        assert s not in r.stdout and s not in r.stderr
        for p in tmp_path.rglob("*"):
            if p.is_file() and p not in (cred, tmp_path / "aws"):                # the fake CLI holds the test creds
                assert s not in p.read_text(errors="replace"), (s, p)
    assert LOGIN_SK not in cred.read_text() and LOGIN_TOKEN not in cred.read_text()
    assert (tmp_path / "curl.argv").exists()                                     # the argv log was written


def test_secret_to_profile_fails_closed_on_a_tls12_only_server(tmp_path, https, cert):
    url = https({"/": (200, b"{}")}, max_version=ssl.TLSVersion.TLSv1_2)
    fake_aws(tmp_path)
    r = run_helper(tmp_path, 'secret_to_profile lab s us-east-1 lab-key', {"CURL_CA_BUNDLE": cert[0], "SECRETS_URL": url + "/"})
    assert r.returncode != 0
    assert not (tmp_path / "home" / ".aws" / "credentials").exists()


def test_box_script_helpers_run_the_same(tmp_path):
    cap = HelloCapture()
    fake_aws(tmp_path, f"https://127.0.0.1:{cap.port}/k")
    run_helper(tmp_path, "s3get s3://b/k - || true", path=SCRIPTS[1])
    assert cap.wait() == [TLS13]


# tools/s3_sync.py and tools/s3_manifests.py: the floored Python client
def _py_env(tmp_path, endpoint):
    cfg = tmp_path / "aws.cfg"
    cfg.write_text("[profile lab]\naws_access_key_id = AKIDTEST\naws_secret_access_key = t\nregion = us-east-1\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AWS_", "HTTPS_PROXY", "https_proxy"))}
    env.update(AWS_CONFIG_FILE=str(cfg), AWS_SHARED_CREDENTIALS_FILE=str(cfg), AWS_ENDPOINT_URL_S3=endpoint,
               AWS_EC2_METADATA_DISABLED="true", AWS_DEFAULT_REGION="us-east-1", AWS_ACCESS_KEY_ID="AKIDTEST",
               AWS_SECRET_ACCESS_KEY="t", AWS_MAX_ATTEMPTS="1", PYTHONDONTWRITEBYTECODE="1")
    return env


def test_s3_sync_offers_tls13_only(tmp_path):
    cap = HelloCapture()
    subprocess.run([sys.executable, str(ROOT / "tools" / "s3_sync.py"), "s3://bkt/ontology/", str(tmp_path / "o")],
                   env=_py_env(tmp_path, f"https://127.0.0.1:{cap.port}"), capture_output=True, timeout=60)
    assert cap.wait() == [TLS13]


def test_s3_manifests_offers_tls13_only(tmp_path):
    cap = HelloCapture()
    subprocess.run([sys.executable, str(ROOT / "tools" / "s3_manifests.py"), str(tmp_path / "out")],
                   env=_py_env(tmp_path, f"https://127.0.0.1:{cap.port}") | {"AWS_PROFILE": "lab", "AWS_ACCOUNT_ID": "123456789012"},
                   capture_output=True, timeout=60)
    assert cap.wait() == [TLS13]


def test_s3_manifests_account_lookup_offers_tls13_only(tmp_path):
    cap = HelloCapture()   # no AWS_ACCOUNT_ID: the account comes from STS, which must also hold the TLS 1.3 floor
    subprocess.run([sys.executable, str(ROOT / "tools" / "s3_manifests.py"), str(tmp_path / "out")],
                   env=_py_env(tmp_path, "https://127.0.0.1:9") | {"AWS_PROFILE": "lab", "AWS_ENDPOINT_URL_STS": f"https://127.0.0.1:{cap.port}"},
                   capture_output=True, timeout=60)
    assert cap.wait() == [TLS13]


def test_s3_sync_plan():
    sys.path.insert(0, str(ROOT / "tools"))
    import datetime
    import s3_sync
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "same").write_bytes(b"12345")
    (d / "small").write_bytes(b"1")
    (d / "old").write_bytes(b"12345")
    os.utime(d / "old", (0, 0))
    t = datetime.datetime.fromtimestamp(1_000_000, datetime.timezone.utc)
    objs = [({"Key": f"p/{n}", "Size": 5, "LastModified": t}, n)
            for n in ("same", "small", "old", "missing", "catalog.jsonl.gz", "overlays/x/y", "dir/")]
    got = [rel for _, rel, _ in s3_sync.plan(objs, str(d), ["catalog.jsonl.gz", "overlays/*"])]
    assert got == ["small", "old", "missing"]


PRESIGN_TOKEN = "".join(["fake", "presign", os.urandom(8).hex()])               # built at run time, never a literal


def presigned(base):
    return (f"{base}/k?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential={LOGIN_AK}%2F20261207%2Fus-east-1%2Fs3%2Faws4_request"
            f"&X-Amz-Expires=300&X-Amz-Security-Token={PRESIGN_TOKEN}&X-Amz-Signature=deadbeef")


def test_s3get_presigned_url_never_reaches_argv(tmp_path, https, cert):
    url = https({"/k": (200, b"payload")})
    fake_aws(tmp_path, presigned(url))
    r = run_helper(tmp_path, "s3get s3://b/k -", {"CURL_CA_BUNDLE": cert[0]})
    assert (r.returncode, r.stdout) == (0, "payload"), r.stderr
    assert PRESIGN_TOKEN in Handler.seen[0]["path"]                              # control: the token was sent
    for f in ("curl.argv", "aws.argv"):
        text = (tmp_path / f).read_text()
        assert PRESIGN_TOKEN not in text and "X-Amz-Signature" not in text and LOGIN_AK not in text, f
    assert PRESIGN_TOKEN not in r.stderr


@pytest.mark.parametrize("bad", ['https://127.0.0.1:9/k" -o /tmp/x "', "https://127.0.0.1:9/k\\t", "https://127.0.0.1:9/k\rx",
                                 "https://127.0.0.1:9/k\noutput = /tmp/elsewhere"], ids=["quote", "backslash", "cr", "newline"])
def test_s3get_refuses_a_presign_that_could_break_the_curl_config(tmp_path, bad):
    fake_aws(tmp_path, bad)
    r = run_helper(tmp_path, "s3get s3://b/k -")
    assert r.returncode != 0 and "presign gave no https URL" in r.stderr


def test_secret_to_profile_creates_the_aws_dir_0700(tmp_path, https, cert):
    resp = json.dumps({"SecretString": json.dumps({"AccessKeyId": KEY_ID, "SecretAccessKey": KEY_SECRET})})
    url = https({"/": (200, resp.encode())})
    fake_aws(tmp_path)
    r = run_helper(tmp_path, 'secret_to_profile lab s us-east-1 lab-key', {"CURL_CA_BUNDLE": cert[0], "SECRETS_URL": url + "/"})
    assert r.returncode == 0, r.stderr
    assert oct((tmp_path / "home" / ".aws").stat().st_mode & 0o777) == "0o700"


class FakeS3:
    """list_objects_v2 paginator + get_object over an in-memory {key: bytes}."""
    def __init__(self, objs):
        import datetime
        self.objs, self.t = objs, datetime.datetime.now(datetime.timezone.utc)

    def get_paginator(self, name):
        me = self
        class P:
            def paginate(self, Bucket, Prefix):
                yield {"Contents": [{"Key": k, "Size": len(v), "LastModified": me.t} for k, v in me.objs.items()
                                    if k.startswith(Prefix)]}
        return P()

    def get_object(self, Bucket, Key):
        import io
        return {"Body": io.BytesIO(self.objs[Key])}


def _sync():
    sys.path.insert(0, str(ROOT / "tools"))
    import s3_sync
    return s3_sync


@pytest.mark.parametrize("bad", ["../escape.txt", "a/../../escape.txt", "/abs/escape.txt", "./x", "a//b", "a/./b",
                                 "a\\..\\escape.txt", ".."])
def test_s3_sync_refuses_a_key_that_could_leave_the_root(tmp_path, bad):
    root = tmp_path / "root"
    root.mkdir()
    fake = FakeS3({"pfx/ok.txt": b"ok", "pfx/" + bad: b"evil"})
    with pytest.raises(SystemExit, match="REFUSED"):
        _sync().sync("s3://b/pfx/", str(root), client=fake)
    assert [p for p in tmp_path.rglob("*") if p.is_file() and p.name != "empty"] == []   # refused before ANY write


def test_s3_sync_refuses_a_symlinked_directory_out_of_the_root(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir(); outside.mkdir()
    (root / "link").symlink_to(outside)
    with pytest.raises(SystemExit, match="resolves outside"):
        _sync().sync("s3://b/pfx/", str(root), client=FakeS3({"pfx/link/escape.txt": b"evil"}))
    assert list(outside.iterdir()) == []


def test_s3_sync_writes_inside_and_keeps_local_files(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "local-only.txt").write_text("mine")
    got = _sync().sync("s3://b/pfx/", str(root), client=FakeS3({"pfx/a/b.txt": b"B", "pfx/c.txt": b"C"}))
    assert sorted(got) == ["a/b.txt", "c.txt"]
    assert (root / "a" / "b.txt").read_bytes() == b"B" and (root / "local-only.txt").read_text() == "mine"


def _secret_server(https):
    resp = json.dumps({"SecretString": json.dumps({"AccessKeyId": KEY_ID, "SecretAccessKey": KEY_SECRET})})
    return https({"/": (200, resp.encode())})


def test_a_leftover_0644_tmp_file_never_makes_the_credentials_0644(tmp_path, https, cert):
    url = _secret_server(https)
    fake_aws(tmp_path)
    aws = tmp_path / "home" / ".aws"
    aws.mkdir(parents=True, mode=0o755)
    aws.chmod(0o755)                                                             # a pre-existing 0755 dir
    (aws / "credentials.tmp").write_text("leftover")
    (aws / "credentials.tmp").chmod(0o644)
    r = run_helper(tmp_path, 'secret_to_profile lab s us-east-1 lab-key', {"CURL_CA_BUNDLE": cert[0], "SECRETS_URL": url + "/"})
    assert r.returncode == 0, r.stderr
    assert oct((aws / "credentials").stat().st_mode & 0o777) == "0o600"
    assert oct(aws.stat().st_mode & 0o777) == "0o700"


def test_s3_sync_refuses_an_over_long_segment_before_any_write(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(SystemExit, match="longer than 255 bytes"):
        _sync().sync("s3://b/pfx/", str(root), client=FakeS3({"pfx/ok.txt": b"ok", "pfx/" + "a" * 256: b"x"}))
    assert list(root.iterdir()) == []


def test_s3_sync_makes_no_directory_outside_the_root(tmp_path):
    """A parent swapped for a symlink after the plan: refused BEFORE any directory is made through it."""
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir(); outside.mkdir()
    s3_sync = _sync()
    real_plan = s3_sync.plan

    def plan_then_swap(*a, **k):
        out = real_plan(*a, **k)
        (root / "d").symlink_to(outside)
        return out
    s3_sync.plan = plan_then_swap
    try:
        with pytest.raises(SystemExit, match="resolves outside"):
            s3_sync.sync("s3://b/pfx/", str(root), client=FakeS3({"pfx/d/sub/deeper/escape.txt": b"evil"}))
    finally:
        s3_sync.plan = real_plan
    assert list(outside.iterdir()) == []                                         # not even an empty directory


def test_s3_sync_rechecks_after_making_directories(tmp_path, monkeypatch):
    """A parent swapped for a symlink WHILE the directories are made: refused before the open."""
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir(); (outside / "sub").mkdir(parents=True)
    s3_sync = _sync()
    real_makedirs = os.makedirs

    def makedirs_then_swap(p, *a, **k):
        real_makedirs(p, *a, **k)
        if (root / "d").is_dir() and not (root / "d").is_symlink():
            (root / "d").rename(tmp_path / "moved")
            (root / "d").symlink_to(outside)
    monkeypatch.setattr(s3_sync.os, "makedirs", makedirs_then_swap)
    with pytest.raises(SystemExit, match="resolves outside"):
        s3_sync.sync("s3://b/pfx/", str(root), client=FakeS3({"pfx/d/sub/escape.txt": b"evil"}))
    assert list((outside / "sub").iterdir()) == []


def test_s3_sync_rechecks_right_before_each_write(tmp_path):
    """A subdir swapped for a symlink after the plan (a local race) is refused at write time."""
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir(); outside.mkdir()
    s3_sync = _sync()
    real_plan = s3_sync.plan

    def plan_then_swap(*a, **k):
        out = real_plan(*a, **k)
        (root / "d").symlink_to(outside)                                         # after the check, before the write
        return out
    s3_sync.plan = plan_then_swap
    try:
        with pytest.raises(SystemExit, match="resolves outside"):
            s3_sync.sync("s3://b/pfx/", str(root), client=FakeS3({"pfx/d/escape.txt": b"evil"}))
    finally:
        s3_sync.plan = real_plan
    assert list(outside.iterdir()) == []
