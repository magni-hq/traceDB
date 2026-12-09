"""Object-store backends. Same tiny surface for local dir and S3.

All writes are create-only (put_if_absent) except HEAD, which is a compare-and-swap.
"""
from __future__ import annotations
import os, time, tempfile, threading, hashlib
from typing import Iterable, Optional


class CASConflict(Exception):
    pass


class Backend:
    def put_if_absent(self, key: str, data: bytes) -> bool: ...
    def get(self, key: str, start: Optional[int] = None, end: Optional[int] = None) -> bytes: ...
    def size(self, key: str) -> Optional[int]: ...
    def get_head(self) -> tuple[Optional[bytes], Optional[str]]: ...
    def cas_head(self, data: bytes, etag: Optional[str]) -> str: ...
    def list(self, prefix: str) -> Iterable[tuple[str, int]]: ...
    def list_mtime(self, prefix: str) -> Iterable[tuple[str, int, float]]:
        """Like list() but yields (key, size, mtime_epoch_seconds). list() stays 2-tuples for compatibility."""
        raise NotImplementedError

    def touch(self, key: str) -> None:
        """Refresh an existing object's mtime so GC's grace period protects it."""

    def delete(self, key: str) -> None:
        """Delete one object; missing key is not an error. Never used on HEAD."""
        raise NotImplementedError

    def warm(self, n: int) -> None:
        """Open n connections ahead of time (no-op for local)."""

    def put_file(self, key: str, path: str) -> bool:
        """Create-only upload of a local file of any size (streamed, no whole-file RAM). False if key already exists."""
        raise NotImplementedError


class LocalBackend(Backend):
    """Directory-as-bucket. Used for tests, benchmarks and as a local mirror."""
    HEAD = "HEAD"

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self._lock = threading.Lock()

    @property
    def spec(self) -> str:
        """The open_store() spec naming this store (redaction's main-store guard compares it)."""
        return self.root

    def _p(self, key):
        return os.path.join(self.root, key)

    def put_if_absent(self, key, data):
        p = self._p(key)
        if os.path.exists(p):
            return False
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(p), prefix=".tmp-")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, p)  # atomic create-only
            created = True
        except FileExistsError:
            created = False
        os.unlink(tmp)
        return created

    def get(self, key, start=None, end=None):
        with open(self._p(key), "rb") as f:
            if start is None:
                return f.read()
            f.seek(start)
            return f.read(None if end is None else end - start)

    def size(self, key):
        try:
            return os.path.getsize(self._p(key))
        except FileNotFoundError:
            return None

    def get_head(self):
        try:
            d = self.get(self.HEAD)
        except FileNotFoundError:
            return None, None
        return d, hashlib.sha256(d).hexdigest()

    def cas_head(self, data, etag):
        with self._lock:
            cur, cur_etag = self.get_head()
            if cur_etag != etag:
                raise CASConflict()
            fd, tmp = tempfile.mkstemp(dir=self.root, prefix=".tmp-head-")
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self._p(self.HEAD))
            return hashlib.sha256(data).hexdigest()

    def list(self, prefix):
        for key, size, _ in self.list_mtime(prefix):
            yield key, size

    def list_mtime(self, prefix):
        base = self._p(prefix)
        for dp, _, fs in os.walk(base if os.path.isdir(base) else os.path.dirname(base)):
            for f in fs:
                full = os.path.join(dp, f)
                key = os.path.relpath(full, self.root)
                if key.startswith(prefix) and not f.startswith(".tmp-"):
                    try:
                        st = os.stat(full)
                    except FileNotFoundError:
                        continue
                    yield key, st.st_size, st.st_mtime

    def touch(self, key):
        try:
            os.utime(self._p(key))
        except FileNotFoundError:
            pass

    def put_file(self, key, path):
        import shutil
        p = self._p(key)
        if os.path.exists(p):
            return False
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(p), prefix=".tmp-"); os.close(fd)
        shutil.copyfile(path, tmp)
        try:
            os.link(tmp, p); return True
        except FileExistsError:
            return False
        finally:
            os.unlink(tmp)

    def delete(self, key):
        if key == self.HEAD:
            raise ValueError("refusing to delete HEAD")
        try:
            os.unlink(self._p(key))
        except FileNotFoundError:
            pass


class S3Backend(Backend):
    """boto3 backend. Create-only PUT via If-None-Match, HEAD via If-Match CAS."""

    def __init__(self, bucket: str, prefix: str = "", profile: Optional[str] = None,
                 region: Optional[str] = None, pool: int = 32):
        import boto3
        from botocore.config import Config
        from .tls import s3_client
        sess = boto3.Session(profile_name=profile, region_name=region)
        self.c = s3_client(sess, config=Config(max_pool_connections=pool,
                                               retries={"max_attempts": 5, "mode": "adaptive"},
                                               tcp_keepalive=True))
        self.bucket = bucket
        self.prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""

    @property
    def spec(self) -> str:
        """The open_store() spec naming this store (redaction's main-store guard compares it)."""
        return f"s3://{self.bucket}/{self.prefix}"

    def _k(self, key):
        return self.prefix + key

    def put_if_absent(self, key, data):
        from botocore.exceptions import ClientError
        try:
            self.c.put_object(Bucket=self.bucket, Key=self._k(key), Body=data, IfNoneMatch="*")
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] in ("PreconditionFailed", "412", "ConditionalRequestConflict"):
                return False
            raise

    def get(self, key, start=None, end=None):
        kw = {}
        if start is not None:
            kw["Range"] = f"bytes={start}-{'' if end is None else end - 1}"
        return self.c.get_object(Bucket=self.bucket, Key=self._k(key), **kw)["Body"].read()

    def size(self, key):
        from botocore.exceptions import ClientError
        try:
            return self.c.head_object(Bucket=self.bucket, Key=self._k(key))["ContentLength"]
        except ClientError as e:
            if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return None
            raise

    def get_head(self):
        from botocore.exceptions import ClientError
        try:
            r = self.c.get_object(Bucket=self.bucket, Key=self._k("HEAD"))
            return r["Body"].read(), r["ETag"]
        except ClientError as e:
            if e.response["Error"]["Code"] in ("NoSuchKey", "404"):
                return None, None
            raise

    def cas_head(self, data, etag):
        from botocore.exceptions import ClientError
        kw = {"IfMatch": etag} if etag else {"IfNoneMatch": "*"}
        try:
            r = self.c.put_object(Bucket=self.bucket, Key=self._k("HEAD"), Body=data, **kw)
            return r["ETag"]
        except ClientError as e:
            if e.response["Error"]["Code"] in ("PreconditionFailed", "412", "ConditionalRequestConflict"):
                raise CASConflict()
            raise

    def put_file(self, key, path):
        from boto3.s3.transfer import TransferConfig
        if self.size(key) is not None:
            return False
        self.c.upload_file(path, self.bucket, self._k(key), Config=TransferConfig(
            multipart_threshold=64 << 20, multipart_chunksize=64 << 20, max_concurrency=16,
            preferred_transfer_client="classic"))      # never the CRT client: its own TLS skips the 1.3 floor
        return True

    def warm(self, n):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(n) as ex:
            list(ex.map(lambda _: self.c.head_bucket(Bucket=self.bucket), range(n)))

    def list(self, prefix):
        pg = self.c.get_paginator("list_objects_v2")
        for page in pg.paginate(Bucket=self.bucket, Prefix=self._k(prefix)):
            for o in page.get("Contents", []):
                yield o["Key"][len(self.prefix):], o["Size"]

    def list_mtime(self, prefix):
        pg = self.c.get_paginator("list_objects_v2")
        for page in pg.paginate(Bucket=self.bucket, Prefix=self._k(prefix)):
            for o in page.get("Contents", []):
                yield o["Key"][len(self.prefix):], o["Size"], o["LastModified"].timestamp()

    def touch(self, key):
        k = self._k(key)
        self.c.copy_object(Bucket=self.bucket, Key=k, CopySource={"Bucket": self.bucket, "Key": k},
                           MetadataDirective="REPLACE", Metadata={"touched": str(int(time.time()))})

    def delete(self, key):
        if key == "HEAD":
            raise ValueError("refusing to delete HEAD")
        self.c.delete_object(Bucket=self.bucket, Key=self._k(key))
