#!/usr/bin/env python3
"""AWS calls over TLS 1.3 only (tracedb.tls), for the tools that used the aws CLI (it offers TLS 1.0-1.3).

    tls13_client.py get S3URL DEST|-                     one object (DEST - = stdout); exit 3 = the object does not exist
    tls13_client.py put FILE S3URL [--content-type CT]   one object
    tls13_client.py put-dir DIR S3PREFIX                 every file under DIR (aws s3 cp --recursive, upload)
    tls13_client.py sync-down S3PREFIX DIR [--exclude G] download-only sync (tools/s3_sync.py rules)
    tls13_client.py ls S3PREFIX                          every object under the prefix: "<date> <time> <size> <key>"
    tls13_client.py rm S3PREFIX --recursive              delete every object under a prefix (bucket + at least one key segment)
    tls13_client.py whoami [Account|Arn]                 STS GetCallerIdentity
    tls13_client.py ssm-run REGION INSTANCE COMMAND      SSM SendCommand AWS-RunShellScript; prints the command id
    tls13_client.py metric REGION NAMESPACE NAME VALUE   CloudWatch PutMetricData

Credentials and region come from the normal chain (AWS_PROFILE, instance role, ...). Exit 1 with the error class on failure."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tracedb.tls import tls13_floor  # noqa: E402


def client(service, region=None):
    import boto3
    return tls13_floor(boto3.Session().client(service, **({"region_name": region} if region else {})))


def split(url):
    if not url.startswith("s3://") or "/" not in url[5:]:
        raise SystemExit(f"tls13_client: {url!r} is not s3://bucket/key")
    b, _, k = url[5:].partition("/")
    return b, k


def keys(c, bucket, prefix):
    for page in c.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        yield from page.get("Contents", [])


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if not a:
        raise SystemExit(__doc__)
    cmd, args = a[0], a[1:]
    if cmd == "get" and len(args) == 2:
        from botocore.exceptions import ClientError
        b, k = split(args[0])
        try:
            body = client("s3").get_object(Bucket=b, Key=k)["Body"]
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in ("NoSuchKey", "404", "NotFound"):
                print(f"tls13_client: no such object {args[0]}", file=sys.stderr)
                raise SystemExit(3)            # distinct: callers may start from empty on THIS only
            raise
        out = sys.stdout.buffer if args[1] == "-" else open(args[1] + ".tls13.tmp", "wb")
        for chunk in iter(lambda: body.read(1 << 20), b""):
            out.write(chunk)
        if args[1] != "-":
            out.close()
            os.replace(args[1] + ".tls13.tmp", args[1])
    elif cmd == "put" and len(args) in (2, 4) and (len(args) == 2 or args[2] == "--content-type"):
        b, k = split(args[1])
        extra = {"ContentType": args[3]} if len(args) == 4 else {}
        with open(args[0], "rb") as f:
            client("s3").put_object(Bucket=b, Key=k, Body=f, **extra)
    elif cmd == "put-dir" and len(args) == 2:
        b, k = split(args[1])
        k = k if not k or k.endswith("/") else k + "/"
        c, root = client("s3"), args[0]
        for d, _, files in os.walk(root):
            for n in sorted(files):
                p = os.path.join(d, n)
                with open(p, "rb") as f:
                    c.put_object(Bucket=b, Key=k + os.path.relpath(p, root).replace(os.sep, "/"), Body=f)
    elif cmd == "sync-down" and len(args) >= 2:
        import s3_sync
        ex = [args[i + 1] for i in range(2, len(args) - 1) if args[i] == "--exclude"]
        s3_sync.sync(args[0], args[1], ex, client=client("s3"))
    elif cmd == "ls" and len(args) == 1:
        b, k = split(args[0])
        for o in keys(client("s3"), b, k):
            print(f"{o['LastModified']:%Y-%m-%d %H:%M:%S} {o['Size']:>10} {o['Key']}")
    elif cmd == "rm" and len(args) == 2 and args[1] == "--recursive":
        b, k = split(args[0])
        if not k.strip("/"):
            raise SystemExit(f"tls13_client: REFUSED: rm needs a key prefix below the bucket (got {args[0]!r})")
        c, batch = client("s3"), []
        for o in keys(c, b, k):
            batch.append({"Key": o["Key"]})
            if len(batch) == 1000:
                c.delete_objects(Bucket=b, Delete={"Objects": batch, "Quiet": True}); batch = []
        if batch:
            c.delete_objects(Bucket=b, Delete={"Objects": batch, "Quiet": True})
    elif cmd == "whoami" and len(args) <= 1:
        field = args[0] if args else "Arn"
        if field not in ("Account", "Arn"):
            raise SystemExit("tls13_client: whoami Account|Arn")
        print(client("sts").get_caller_identity()[field])
    elif cmd == "ssm-run" and len(args) == 3:
        r = client("ssm", args[0]).send_command(InstanceIds=[args[1]], DocumentName="AWS-RunShellScript",
                                                Parameters={"commands": [args[2]]})
        print(r["Command"]["CommandId"])
    elif cmd == "metric" and len(args) == 4:
        client("cloudwatch", args[0]).put_metric_data(Namespace=args[1],
                                                      MetricData=[{"MetricName": args[2], "Value": float(args[3])}])
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"tls13_client: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
        sys.exit(1)
