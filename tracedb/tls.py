"""TLS 1.3 floor for every S3 client traceDB builds.

Python's ssl module sets each context's minimum version itself (TLS 1.2), so an OpenSSL config file
(MinProtocol = TLSv1.3) does not raise the floor for boto3. botocore builds its ssl contexts in
URLLib3Session._get_ssl_context: one for the pool manager at construction, and one more for each
proxy manager on first use (none exists before the first request; a client that already has one is
refused). tls13_floor() raises the floor on the existing context and on every later one, so the
ClientHello offers TLS 1.3 only and a TLS 1.2-only peer (or a downgrade) fails the handshake.

Managed transfers (upload_file) must pin preferred_transfer_client="classic": on the instance types
awscrt is optimized for, boto3's default ("auto") switches to the CRT client, which makes its own TLS
connections outside these contexts and so outside the floor.

If botocore's internals ever change shape, tls13_floor() raises instead of returning a client without
the floor.
"""
import ssl


def tls13_floor(client):
    """Return `client` (a botocore client) with every TLS connection it makes requiring TLS 1.3."""
    hs = getattr(getattr(client, "_endpoint", None), "http_session", None)
    manager = getattr(hs, "_manager", None)
    make_ctx = getattr(hs, "_get_ssl_context", None)
    pool_kw = getattr(manager, "connection_pool_kw", None)
    proxies = getattr(hs, "_proxy_managers", None)
    if not callable(make_ctx) or not isinstance(pool_kw, dict) or proxies != {} \
            or not isinstance(pool_kw.get("ssl_context"), ssl.SSLContext):
        raise RuntimeError("tracedb: cannot set the TLS 1.3 floor on this botocore client "
                           f"(http session {type(hs).__name__}); refusing to connect without it")

    def floored():
        ctx = make_ctx()
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        return ctx

    hs._get_ssl_context = floored
    pool_kw["ssl_context"].minimum_version = ssl.TLSVersion.TLSv1_3
    return client


def s3_client(session=None, **kwargs):
    """boto3 S3 client with the TLS 1.3 floor. session: a boto3.Session (default: a new default one)."""
    if session is None:
        import boto3
        session = boto3.Session()
    return tls13_floor(session.client("s3", **kwargs))
