#!/usr/bin/env python3
"""Download-only sync of an S3 prefix into a local directory over TLS 1.3 only (tracedb.tls), for the places that
used `aws s3 sync` (the aws CLI offers TLS 1.0-1.3). usage: s3_sync.py s3://bucket/prefix/ DIR [--exclude GLOB ...]

An object is fetched when the local file is missing, its size differs, or the object is newer than the local file
(the aws s3 sync rule for downloads). Files are written to a temp name and renamed; nothing is deleted locally.

Every destination is checked to stay inside the root at plan time, before its directories are made, and again right
before the write (the temp file opens with O_NOFOLLOW). Named residual: a process with write access to the root that
swaps a PARENT directory for a symlink between that last check and the open can still redirect one write (O_NOFOLLOW
covers the final path component only)."""
import argparse
import fnmatch
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tracedb.tls import s3_client  # noqa: E402


def safe_dest(root, rel):
    """root/rel, or SystemExit (refused by name) when rel could leave root: absolute, a '..' / '.' / empty segment,
    a backslash, or a real path outside root (a symlinked directory inside root included)."""
    segs = rel.split("/")
    if rel.startswith("/") or "\\" in rel or any(s in ("", ".", "..") for s in segs):
        raise SystemExit(f"s3_sync: REFUSED: object key remainder {rel!r} is not a plain relative path")
    if any(len(s.encode()) > 255 for s in segs):
        raise SystemExit(f"s3_sync: REFUSED: object key remainder {rel!r} has a segment longer than 255 bytes")
    real_root = os.path.realpath(root)
    dest = os.path.join(real_root, *segs)
    if os.path.commonpath([real_root, os.path.realpath(dest)]) != real_root:
        raise SystemExit(f"s3_sync: REFUSED: object key remainder {rel!r} resolves outside {root}")
    return dest


def plan(objects, root, excludes):
    """[(key, rel, dest)] for the listed objects ({Key, Size, LastModified}) this sync must download. Every key is
    checked first: one that could write outside root refuses the whole sync before any file is written."""
    out = []
    for o, rel in objects:
        if not rel or rel.endswith("/") or any(fnmatch.fnmatch(rel, g) for g in excludes):
            continue
        dest = safe_dest(root, rel)
        try:
            st = os.stat(dest)
            if st.st_size == o["Size"] and st.st_mtime >= o["LastModified"].timestamp():
                continue
        except FileNotFoundError:
            pass
        out.append((o["Key"], rel, dest))
    return out


def sync(src, root, excludes=(), client=None):
    assert src.startswith("s3://"), "source must be s3://bucket/prefix/"
    bucket, _, prefix = src[5:].partition("/")
    c = client or s3_client()
    objs = []
    for page in c.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        objs += [(o, o["Key"][len(prefix):]) for o in page.get("Contents", [])]
    todo = plan(objs, root, excludes)
    for key, rel, dest in todo:
        dest = safe_dest(root, rel)                       # again, BEFORE any mkdir or write: a dir swapped for a
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)   # symlink since the plan is refused here
        dest = safe_dest(root, rel)                       # and after the mkdir, right before the open
        tmp = dest + ".s3sync.tmp"
        body = c.get_object(Bucket=bucket, Key=key)["Body"]
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "wb") as f:
            for chunk in iter(lambda: body.read(1 << 20), b""):
                f.write(chunk)
        os.replace(tmp, dest)
    return [rel for _, rel, _ in todo]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("dest")
    ap.add_argument("--exclude", action="append", default=[])
    a = ap.parse_args(argv)
    got = sync(a.src, a.dest, a.exclude)
    print(f"s3_sync: {len(got)} file(s) downloaded into {a.dest}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
