# Local recall

From the traceDB checkout, install with `pip install -e '.[recall]'` for the
`tracedb-recall` entry point, or use the module directly.

```sh
uv run --no-project --with scikit-learn python -m tracedb.recall ~/reviews-v1 magsys
uv run --no-project --with numpy python -m tracedb.recall ~/reviews-v1 query 'throughput by load'
uv run --no-project --with scikit-learn python -m tracedb.recall ~/traces-v1 store /path/to/store logs/run.txt notes.md
```

Use a new directory for each refresh. Snapshots contain plaintext findings or
selected trace chunks. Keep them private. The MAGSYS adapter reads local review
events only. Source suffixes are event sequence numbers or trace byte offsets.
Existing ask and campaign routing stay unchanged.

FTS5 BM25 and positive cosine rankings are combined by reciprocal rank fusion.
The local TF-IDF / truncated SVD model learns corpus associations without a
pretrained encoder. Unknown words have no vector representation. Build requires
at least two documents and two distinct vocabulary terms. The build fits in RAM.
Queries scan all rows and sort scores. The vocabulary, projection and FTS index
can dominate space on small corpora. Q8 here uses separate signed bytes and
FP16 scales per 32 values, with zero padding. It is not a GGUF file.

Optional Apple Silicon scan from a trusted checkout only, in a private directory:

```sh
libdir=$(mktemp -d)
cc -O3 -dynamiclib bench/recall_neon.c -o "$libdir/scan.dylib"
export TRACEDB_RECALL_LIB="$libdir/scan.dylib"
uv run --no-project --with scikit-learn python -m bench.recall_eval
unset TRACEDB_RECALL_LIB
```

The benchmark pairs each finding with its next-test text, excluded from the
index. This proxy can miss other relevant answers. It measures warm in-process
calls without CLI startup or JSON printing. The lexical baseline uses this
snapshot's FTS query, not the full traceDB ask pipeline. Vector overlap compares
Q8 and FP32 with the same projection. No serving or large-corpus claim follows.
