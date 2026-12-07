"""tools/*.sh reach AWS only through tools/tls13_client.py (the floored client) or the bootstrap helpers: no aws CLI network
call is left. Each tls13_client subcommand offers TLS 1.3 only on the wire; its S3 / STS / SSM / CloudWatch calls are checked
against a fake client (rm runs only on a scratch prefix inside the fake, never a real one)."""
import datetime, io, os, re, subprocess, sys
from pathlib import Path
import pytest

pytest.importorskip("boto3")
from test_tls13_floor import TLS13, HelloCapture, aws_env  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))
import tls13_client as T13  # noqa: E402

AWS_NET = re.compile(r"\baws\s+(s3\s+(cp|sync|ls|mv|rm|mb|rb)|s3api|sts|secretsmanager|ssm|ec2|cloudwatch|kms|iam)\b")
SUBCOMMANDS = {"get", "put", "put-dir", "sync-down", "ls", "rm", "whoami", "ssm-run", "metric"}
# the one aws CLI string left: the command SSM runs ON the wiki box (that box's CLI; named limit in rebuild_auto.sh)
def _remote_only():
    """The one aws CLI string left: the command SSM runs ON the wiki host (that host's CLI; named limit in
    rebuild_auto.sh). Read from the script (the quoted argument on the line after the ssm-run call), never spelled here."""
    lines = (TOOLS / "rebuild_auto.sh").read_text().splitlines()
    i = next(n for n, l in enumerate(lines) if "tls13_client.py ssm-run" in l)
    m = re.search(r'("aws s3 cp [^"]+")', lines[i + 1])
    assert m, "the remote command is not on the line after ssm-run"
    return m.group(1)


REMOTE_ONLY = _remote_only()


def code_lines(p):
    return [l for l in p.read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]


@pytest.mark.parametrize("path", sorted(TOOLS.glob("*.sh")), ids=lambda p: p.name)
def test_no_aws_cli_network_call_in_any_tool_script(path):
    bad = [l for l in code_lines(path) if AWS_NET.search(l.replace(REMOTE_ONLY, ""))]
    assert bad == []


def test_every_tls13_client_use_in_the_scripts_is_a_real_subcommand():
    uses = []
    for p in TOOLS.glob("*.sh"):
        for l in code_lines(p):
            uses += re.findall(r"(?:tls13_client\.py\"?|tls13c)\s+([a-z-]+)", l)
    assert uses and set(uses) <= SUBCOMMANDS, set(uses) - SUBCOMMANDS
    assert set(uses) == SUBCOMMANDS                                               # every subcommand has a caller


# wire: what each subcommand offers
ENDPOINT_ENV = {"s3": "AWS_ENDPOINT_URL_S3", "sts": "AWS_ENDPOINT_URL_STS", "ssm": "AWS_ENDPOINT_URL_SSM",
                "cloudwatch": "AWS_ENDPOINT_URL_CLOUDWATCH"}
CASES = [("s3", ["get", "s3://bkt/k", "-"]), ("s3", ["put", "{f}", "s3://bkt/k"]), ("s3", ["put-dir", "{d}", "s3://bkt/p/"]),
         ("s3", ["sync-down", "s3://bkt/p/", "{o}"]), ("s3", ["ls", "s3://bkt/p/"]),
         ("s3", ["rm", "s3://bkt/scratch-test/", "--recursive"]), ("sts", ["whoami"]),
         ("ssm", ["ssm-run", "us-east-1", "i-0", "true"]), ("cloudwatch", ["metric", "us-east-1", "NS", "M", "1"])]


@pytest.mark.parametrize("service,argv", CASES, ids=lambda x: x if isinstance(x, str) else x[0])
def test_each_subcommand_offers_tls13_only(tmp_path, service, argv):
    (tmp_path / "f").write_text("x")
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "a").write_text("a")
    cap = HelloCapture()
    env = {k: v for k, v in os.environ.items() if not k.lower().startswith(("https_proxy", "http_proxy"))}
    env.update({ENDPOINT_ENV[service]: f"https://127.0.0.1:{cap.port}", "AWS_MAX_ATTEMPTS": "1",
                "PYTHONDONTWRITEBYTECODE": "1"})
    argv = [a.format(f=tmp_path / "f", d=tmp_path / "d", o=tmp_path / "o") for a in argv]
    subprocess.run([sys.executable, str(TOOLS / "tls13_client.py"), *argv], env=env, capture_output=True, timeout=60)
    assert cap.wait() == [TLS13]


# behaviour, on a fake client
class Fake:
    def __init__(self, objs=None):
        self.objs, self.calls = dict(objs or {}), []
        self.t = datetime.datetime(2026, 12, 7, 1, 2, 3, tzinfo=datetime.timezone.utc)

    def get_paginator(self, name):
        me = self
        class P:
            def paginate(self, Bucket, Prefix):
                yield {"Contents": [{"Key": k, "Size": len(v), "LastModified": me.t} for k, v in sorted(me.objs.items())
                                    if k.startswith(Prefix)]}
        return P()

    def get_object(self, Bucket, Key):
        from botocore.exceptions import ClientError
        if Key == "denied":
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "denied"}}, "GetObject")
        if Key not in self.objs:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "GetObject")
        return {"Body": io.BytesIO(self.objs[Key])}

    def put_object(self, Bucket, Key, Body, **kw):
        self.objs[Key] = Body.read()
        self.calls.append(("put", Key, kw))

    def delete_objects(self, Bucket, Delete):
        for o in Delete["Objects"]:
            del self.objs[o["Key"]]
        self.calls.append(("delete", [o["Key"] for o in Delete["Objects"]]))

    def get_caller_identity(self):
        return {"Account": "123456789012", "Arn": "arn:aws:sts::123456789012:assumed-role/r/i"}

    def send_command(self, **kw):
        self.calls.append(("ssm", kw))
        return {"Command": {"CommandId": "cmd-1"}}

    def put_metric_data(self, **kw):
        self.calls.append(("metric", kw))


@pytest.fixture
def fake(monkeypatch):
    f, seen = Fake(), []
    monkeypatch.setattr(T13, "client", lambda service, region=None: seen.append((service, region)) or f)
    f.seen = seen
    return f


def test_rm_deletes_only_under_a_scratch_prefix_the_test_made(fake):
    fake.objs.update({"scratch-test-x/a": b"1", "scratch-test-x/b/c": b"2", "keep/a": b"3", "scratch-test-xy": b"4"})
    T13.main(["rm", "s3://bkt/scratch-test-x/", "--recursive"])
    assert sorted(fake.objs) == ["keep/a", "scratch-test-xy"]


@pytest.mark.parametrize("url", ["s3://bkt/", "s3://bkt//", "s3://bkt"])
def test_rm_refuses_a_whole_bucket(fake, url):
    fake.objs["keep/a"] = b"1"
    with pytest.raises(SystemExit):
        T13.main(["rm", url, "--recursive"])
    assert fake.objs == {"keep/a": b"1"}


def test_rm_needs_recursive(fake):
    fake.objs["scratch-test-x/a"] = b"1"
    with pytest.raises(SystemExit):
        T13.main(["rm", "s3://bkt/scratch-test-x/"])
    assert fake.objs == {"scratch-test-x/a": b"1"}


def test_put_get_and_content_type(fake, tmp_path, capsysbinary):
    (tmp_path / "hb.json").write_bytes(b'{"ok":1}')
    T13.main(["put", str(tmp_path / "hb.json"), "s3://bkt/health/heartbeat.json", "--content-type", "application/json"])
    assert fake.calls[-1] == ("put", "health/heartbeat.json", {"ContentType": "application/json"})
    T13.main(["get", "s3://bkt/health/heartbeat.json", str(tmp_path / "back.json")])
    assert (tmp_path / "back.json").read_bytes() == b'{"ok":1}' and not list(tmp_path.glob("*.T13.tmp"))
    T13.main(["get", "s3://bkt/health/heartbeat.json", "-"])
    assert capsysbinary.readouterr().out == b'{"ok":1}'


def test_put_dir_keys_mirror_the_tree(fake, tmp_path):
    (tmp_path / "s" / "src").mkdir(parents=True)
    (tmp_path / "s" / "SETUP.md").write_text("a")
    (tmp_path / "s" / "src" / "traceDB.bundle").write_text("b")
    T13.main(["put-dir", str(tmp_path / "s") + "/", "s3://bkt/setup"])
    assert sorted(fake.objs) == ["setup/SETUP.md", "setup/src/traceDB.bundle"]


def test_ls_lists_every_object_under_the_prefix(fake, capsys):
    fake.objs.update({"p/a": b"12", "p/b/c": b"3", "q/x": b"9"})
    T13.main(["ls", "s3://bkt/p/"])
    assert capsys.readouterr().out.splitlines() == ["2026-12-07 01:02:03          2 p/a", "2026-12-07 01:02:03          1 p/b/c"]


def test_sync_down_keeps_the_root_guard(fake, tmp_path):
    fake.objs.update({"o/a-first": b"1", "o/z/../../escape": b"2"})                # the good key is listed first
    with pytest.raises(SystemExit, match="REFUSED"):
        T13.main(["sync-down", "s3://bkt/o/", str(tmp_path / "out"), "--exclude", "x"])
    assert not (tmp_path / "escape").exists()
    assert not (tmp_path / "out" / "a-first").exists()                          # refused before ANY write


def test_whoami_ssm_metric(fake, capsys):
    T13.main(["whoami", "Account"]); T13.main(["whoami"])
    assert capsys.readouterr().out.splitlines() == ["123456789012", "arn:aws:sts::123456789012:assumed-role/r/i"]
    with pytest.raises(SystemExit):
        T13.main(["whoami", "UserId"])
    T13.main(["ssm-run", "us-east-2", "i-0c", "echo hi"])
    assert fake.calls[-1] == ("ssm", {"InstanceIds": ["i-0c"], "DocumentName": "AWS-RunShellScript",
                                      "Parameters": {"commands": ["echo hi"]}})
    T13.main(["metric", "us-east-1", "Tracedb/Sync", "SyncOK", "1"])
    assert fake.calls[-1] == ("metric", {"Namespace": "Tracedb/Sync", "MetricData": [{"MetricName": "SyncOK", "Value": 1.0}]})
    assert ("ssm", "us-east-2") in fake.seen and ("cloudwatch", "us-east-1") in fake.seen


def test_client_is_floored():
    import ssl
    c = T13.client("s3", "us-east-1")
    assert c._endpoint.http_session._manager.connection_pool_kw["ssl_context"].minimum_version == ssl.TLSVersion.TLSv1_3


def test_unknown_or_malformed_command_refused(fake):
    for argv in (["cp", "a", "b"], ["get", "s3://bkt/k"], ["put", "f", "s3://bkt/k", "--acl", "x"], ["get", "notS3", "-"]):
        with pytest.raises(SystemExit):
            T13.main(argv)


def test_the_remote_exemption_is_exactly_the_one_ssm_command():
    hits = [(p.name, i, l) for p in TOOLS.glob("*.sh") for i, l in enumerate(p.read_text().splitlines()) if REMOTE_ONLY in l]
    assert len(hits) == 1 and hits[0][0] == "rebuild_auto.sh"
    prev = (TOOLS / "rebuild_auto.sh").read_text().splitlines()[hits[0][1] - 1]
    assert "tls13_client.py ssm-run" in prev


def test_get_exits_3_only_when_the_object_does_not_exist(fake, tmp_path):
    with pytest.raises(SystemExit) as e:
        T13.main(["get", "s3://bkt/missing", str(tmp_path / "x")])
    assert e.value.code == 3 and not (tmp_path / "x").exists()
    from botocore.exceptions import ClientError
    with pytest.raises(ClientError):                                            # any other failure is NOT exit 3
        T13.main(["get", "s3://bkt/denied", str(tmp_path / "x")])
    assert not (tmp_path / "x").exists()


def test_get_other_failure_exits_1_from_the_command_line(tmp_path):
    """A TLS-floor refusal / denied / unreachable store: exit 1 (never 3), so callers do not start from empty."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
    env.update(AWS_ENDPOINT_URL_S3="https://127.0.0.1:9", AWS_ACCESS_KEY_ID="AKIDTEST", AWS_SECRET_ACCESS_KEY="t",
               AWS_DEFAULT_REGION="us-east-1", AWS_MAX_ATTEMPTS="1", AWS_EC2_METADATA_DISABLED="true",
               PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, str(TOOLS / "tls13_client.py"), "get", "s3://bkt/k", str(tmp_path / "x")],
                       env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "tls13_client:" in r.stderr


def _fetch_or_default(tmp_path, stub_rc, default):
    s = (TOOLS / "rebuild_ontology.sh").read_text()
    m = re.search(r"^# --- fetch_or_default:.*?^# --- end fetch_or_default ---$", s, re.S | re.M)
    assert m, "fetch_or_default block missing"
    dest = tmp_path / "prev.jsonl"
    dest.write_text("before\n")
    script = (f"set -u\ntls13c() {{ [ {stub_rc} -eq 0 ] && echo fetched > \"$3\"; return {stub_rc}; }}\n"
              + m.group(0) + f"\nfetch_or_default s3://b/ontology.jsonl {dest} '{default}'\necho CONTINUED\n")
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
    return r, dest.read_text()


@pytest.mark.parametrize("default,want", [("", ""), ("{}", "{}\n")], ids=["ontology-empty", "meta-braces"])
def test_rebuild_starts_from_the_default_only_when_the_object_is_missing(tmp_path, default, want):
    r, text = _fetch_or_default(tmp_path, 3, default)
    assert r.returncode == 0 and "CONTINUED" in r.stdout and text == want


@pytest.mark.parametrize("rc", [1, 2, 255])
def test_rebuild_stops_on_any_other_get_failure(tmp_path, rc):
    r, text = _fetch_or_default(tmp_path, rc, "")
    assert r.returncode == rc and "CONTINUED" not in r.stdout
    assert "refusing to start from an empty carried copy" in r.stderr
    assert text == "before\n"                                                  # the carried copy is NOT emptied


def test_rebuild_keeps_a_fetched_copy(tmp_path):
    r, text = _fetch_or_default(tmp_path, 0, "")
    assert r.returncode == 0 and "CONTINUED" in r.stdout


def test_rebuild_ontology_uses_fetch_or_default_for_both_carried_files():
    s = (TOOLS / "rebuild_ontology.sh").read_text()
    assert 'fetch_or_default "${CANON}ontology.jsonl" prev/ontology.jsonl ""' in s
    assert "fetch_or_default \"${CANON}meta.json\" prev/meta.json '{}'" in s
    assert "2>/dev/null || : > prev/ontology.jsonl" not in s


def test_sync_down_honours_exclude(fake, tmp_path):
    fake.objs.update({"o/a": b"1", "o/overlays/x.jsonl": b"2", "o/catalog.jsonl.gz": b"3"})
    T13.main(["sync-down", "s3://bkt/o/", str(tmp_path / "out"), "--exclude", "overlays/*", "--exclude", "catalog.jsonl.gz"])
    assert sorted(p.relative_to(tmp_path / "out").as_posix() for p in (tmp_path / "out").rglob("*") if p.is_file()) == ["a"]
