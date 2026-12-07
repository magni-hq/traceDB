"""TLS 1.3 floor on every S3 client (tracedb/tls.py): what the client offers on the wire, and real handshakes."""
import socket, ssl, subprocess, threading
import pytest

boto3 = pytest.importorskip("boto3")
from botocore.config import Config
from botocore.exceptions import SSLError
from tracedb import health
from tracedb.backend import S3Backend
from tracedb.tls import s3_client, tls13_floor

TLS12, TLS13 = 0x0303, 0x0304


@pytest.fixture(autouse=True)
def aws_env(monkeypatch, tmp_path):
    for k in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3", "AWS_CA_BUNDLE",
              "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "NO_PROXY", "no_proxy", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    (tmp_path / "empty").write_text("")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "empty"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "empty"))
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDTEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")


def _read_exact(conn, n):
    b = b""
    while len(b) < n:
        chunk = conn.recv(n - len(b))
        if not chunk:
            raise EOFError
        b += chunk
    return b


def offered_versions(conn):
    """supported_versions (extension 43) from the ClientHello read off conn; [] if the extension is absent."""
    rec = _read_exact(conn, 5)
    assert rec[0] == 22, "not a TLS handshake record"
    body = _read_exact(conn, int.from_bytes(rec[3:5], "big"))
    assert body[0] == 1, "not a ClientHello"
    i = 4 + 2 + 32
    i += 1 + body[i]                                         # session id
    i += 2 + int.from_bytes(body[i:i + 2], "big")            # cipher suites
    i += 1 + body[i]                                         # compression
    end = i + 2 + int.from_bytes(body[i:i + 2], "big")
    i += 2
    while i < end:
        typ, ln = int.from_bytes(body[i:i + 2], "big"), int.from_bytes(body[i + 2:i + 4], "big")
        if typ == 43:
            d = body[i + 4:i + 4 + ln]
            return [int.from_bytes(d[1 + j:3 + j], "big") for j in range(0, d[0], 2)]
        i += 4 + ln
    return []


class HelloCapture:
    """Loopback listener that records the first ClientHello's offered versions. proxy=True: answers an HTTP
    CONNECT first (an HTTPS_PROXY), then reads the ClientHello from the tunnel."""

    def __init__(self, proxy=False):
        self.proxy, self.got, self.ev = proxy, None, threading.Event()
        self.s = socket.socket()
        self.s.bind(("127.0.0.1", 0))
        self.s.listen(8)
        self.port = self.s.getsockname()[1]
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                c, _ = self.s.accept()
            except OSError:
                return
            with c:
                try:
                    if self.proxy:
                        req = b""
                        while b"\r\n\r\n" not in req:
                            req += c.recv(4096)
                        assert req.startswith(b"CONNECT ")
                        c.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
                    v = offered_versions(c)
                except Exception:  # noqa: BLE001
                    continue
                if self.got is None:
                    self.got = v
                    self.ev.set()

    def wait(self):
        assert self.ev.wait(30), "no ClientHello reached the listener"
        self.s.close()
        return self.got


def _swallow(fn):
    try:
        fn()
    except Exception:  # noqa: BLE001 - the listener hangs up after the ClientHello; only the hello matters
        pass


def _fast():
    return Config(retries={"max_attempts": 1}, connect_timeout=5, read_timeout=5, s3={"addressing_style": "path"})


def test_backend_offers_tls13_only(monkeypatch):
    cap = HelloCapture()
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", f"https://127.0.0.1:{cap.port}")
    be = S3Backend("bkt")
    _swallow(lambda: be.get("k"))
    assert cap.wait() == [TLS13]


def test_control_plain_boto3_client_offers_tls12_too():
    cap = HelloCapture()
    c = boto3.Session().client("s3", endpoint_url=f"https://127.0.0.1:{cap.port}", config=_fast())
    _swallow(lambda: c.list_objects_v2(Bucket="bkt"))
    assert cap.wait() == [TLS13, TLS12]


def test_proxy_tunnel_offers_tls13_only(monkeypatch):
    cap = HelloCapture(proxy=True)
    monkeypatch.setenv("HTTPS_PROXY", f"http://127.0.0.1:{cap.port}")
    c = s3_client(endpoint_url="https://s3.us-east-1.amazonaws.com", config=_fast())
    _swallow(lambda: c.list_objects_v2(Bucket="bkt"))
    assert cap.wait() == [TLS13]


def test_health_client_offers_tls13_only(monkeypatch):
    cap = HelloCapture()
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", f"https://127.0.0.1:{cap.port}")
    rc, out = health.check("s3://bkt")
    assert cap.wait() == [TLS13]
    assert rc == 3 and "cannot read" in out["error"]


@pytest.fixture(scope="module")
def cert(tmp_path_factory):
    d = tmp_path_factory.mktemp("tls")
    r = subprocess.run(["/usr/bin/openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256",
                        "-nodes", "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1",
                        "-days", "1", "-keyout", str(d / "k.pem"), "-out", str(d / "c.pem")], capture_output=True)
    if r.returncode != 0:
        pytest.skip("no /usr/bin/openssl to make a test certificate")
    return str(d / "c.pem"), str(d / "k.pem")


LIST_OK = (b'<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
           b"<Name>bkt</Name><KeyCount>0</KeyCount><MaxKeys>1000</MaxKeys><IsTruncated>false</IsTruncated>"
           b"</ListBucketResult>")


class TLSServer:
    """One-shot loopback HTTPS server with a chosen max TLS version; records the handshake outcome."""

    def __init__(self, cert, max_version):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(*cert)
        ctx.maximum_version = max_version
        self.ctx, self.result, self.ev = ctx, None, threading.Event()
        self.s = socket.socket()
        self.s.bind(("127.0.0.1", 0))
        self.s.listen(4)
        self.port = self.s.getsockname()[1]
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:                                          # every client attempt (retries included) is served
            try:
                c, _ = self.s.accept()
            except OSError:
                return
            try:
                with self.ctx.wrap_socket(c, server_side=True) as t:
                    res = t.version()
                    req = b""
                    while b"\r\n\r\n" not in req:
                        req += t.recv(4096)
                    t.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/xml\r\nContent-Length: %d\r\n"
                              b"Connection: close\r\n\r\n" % len(LIST_OK) + LIST_OK)
            except (ssl.SSLError, OSError) as e:
                res = f"handshake failed: {type(e).__name__}"
            if self.result is None:
                self.result = res
            self.ev.set()

    def wait(self):
        assert self.ev.wait(30)
        self.s.close()
        return self.result


def _client(port, cert, floor):
    sess = boto3.Session()
    kw = dict(endpoint_url=f"https://127.0.0.1:{port}", verify=cert[0], config=_fast())
    return s3_client(sess, **kw) if floor else sess.client("s3", **kw)


def test_tls12_only_server_is_refused(cert):
    srv = TLSServer(cert, ssl.TLSVersion.TLSv1_2)
    with pytest.raises(SSLError):
        _client(srv.port, cert, floor=True).list_objects_v2(Bucket="bkt")
    assert srv.wait().startswith("handshake failed")


def test_control_tls12_only_server_accepted_without_floor(cert):
    srv = TLSServer(cert, ssl.TLSVersion.TLSv1_2)
    _client(srv.port, cert, floor=False).list_objects_v2(Bucket="bkt")
    assert srv.wait() == "TLSv1.2"


def test_tls13_server_works_with_floor(cert):
    srv = TLSServer(cert, ssl.TLSVersion.TLSv1_3)
    r = _client(srv.port, cert, floor=True).list_objects_v2(Bucket="bkt")
    assert srv.wait() == "TLSv1.3"
    assert r["KeyCount"] == 0


def test_refuses_a_client_it_cannot_floor():
    with pytest.raises(RuntimeError, match="cannot set the TLS 1.3 floor"):
        tls13_floor(object())


def test_refuses_a_client_that_already_has_a_proxy_manager():
    c = boto3.Session().client("s3", config=_fast())
    c._endpoint.http_session._get_proxy_manager("http://127.0.0.1:9")
    with pytest.raises(RuntimeError, match="cannot set the TLS 1.3 floor"):
        tls13_floor(c)


def test_refuses_a_client_without_a_pool_ssl_context():
    c = boto3.Session().client("s3", config=_fast())
    c._endpoint.http_session._manager.connection_pool_kw["ssl_context"] = None
    with pytest.raises(RuntimeError, match="cannot set the TLS 1.3 floor"):
        tls13_floor(c)


def test_put_file_on_a_crt_optimized_host_stays_on_the_floored_client(monkeypatch, tmp_path):
    """On the instance types awscrt is optimized for, boto3's 'auto' picks the CRT transfer client, whose own TLS
    skips the floor. put_file must use the classic client there too: its ClientHello offers TLS 1.3 only."""
    awscrt_s3 = pytest.importorskip("awscrt.s3")
    import boto3.s3.transfer as bt
    monkeypatch.setattr(awscrt_s3, "is_optimized_for_system", lambda: True)
    assert bt._should_use_crt(bt.TransferConfig()), "precondition: 'auto' would pick the CRT client on this host"
    made = []
    real = bt.create_transfer_manager
    monkeypatch.setattr(bt, "create_transfer_manager", lambda *a, **k: made.append(real(*a, **k)) or made[-1])
    cap = HelloCapture()
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", f"https://127.0.0.1:{cap.port}")
    be = S3Backend("bkt")
    monkeypatch.setattr(be, "size", lambda key: None)
    f = tmp_path / "blob"
    f.write_bytes(b"x" * 1024)
    _swallow(lambda: be.put_file("k", str(f)))
    assert made and type(made[0]).__module__ == "s3transfer.manager"
    assert cap.wait() == [TLS13]
