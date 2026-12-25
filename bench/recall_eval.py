"""Use next-test text as a proxy query for the finding it accompanied."""
import json
from pathlib import Path
import tempfile
from time import perf_counter_ns

import numpy as np
from tracedb.recall import Recall, build, reviews


def run(root):
    records = list(reviews())
    fp = build(root, [(s, t) for s, t, _ in records])
    index = Recall(root)
    times = {name: [] for name in ("keyword", "hybrid", "fp_scan", "q8_scan")}
    hits = dict(keyword=0, hybrid=0)
    overlap = []
    queries = [(i, query) for i, (_, _, query) in enumerate(records) if query.strip()]
    for rep in range(4):
        for i, query in queries:
            start = perf_counter_ns()
            lex = index.lexical(query, 5)
            mid = perf_counter_ns()
            results = index.search(query)
            end = perf_counter_ns()
            if rep:
                times["keyword"].append(mid-start)
                times["hybrid"].append(end-mid)
            else:
                hits["keyword"] += i in lex
                hits["hybrid"] += any(r["id"] == i for r in results)
            x = index.encode(query)
            if x is None:
                continue
            start = perf_counter_ns()
            ref = fp @ x
            mid = perf_counter_ns()
            scores = index.scores(x)
            end = perf_counter_ns()
            if rep:
                times["fp_scan"].append(mid-start)
                times["q8_scan"].append(end-mid)
            else:
                top = lambda a: set(np.argsort(-a, kind="stable")[:5])
                overlap.append(len(top(ref) & top(scores))/5)
    print(json.dumps(dict(rows=len(fp), queries=len(queries), encoded=len(overlap),
        hits_at_5=hits, top5_overlap=np.mean(overlap), native=bool(index.scan),
        fp_bytes=fp.nbytes, q8_bytes=index.q.nbytes+index.scales.nbytes,
        snapshot_bytes=sum(p.stat().st_size for p in root.iterdir()),
        warm_us_p50_p95={k: (np.percentile(v,[50,95])/1000).round(2).tolist()
                         for k,v in times.items()}), indent=2))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp)/"snapshot")
