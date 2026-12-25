import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")
from tracedb.recall import Recall, build, chunks, pack


def test_recall(tmp_path):
    root = tmp_path/"index"
    rows = [(str(i), f"kernel{i} speed throughput token{i}") for i in range(72)]
    fp = build(root, rows)
    index = Recall(root)
    assert isinstance(index.q, np.memmap)
    assert index.search("kernel19")[0]["source"] == "19"
    assert index.search('""" |||') == []
    assert index.search("zzzzunknown") == []
    with pytest.raises(FileExistsError):
        build(root, rows)
    x = index.encode("kernel19 throughput")
    expanded = (index.q.astype(np.float32)*index.scales[:, :, None]).reshape(fp.shape)
    np.testing.assert_allclose(index.scores(x), expanded @ x, atol=1e-5)
    np.testing.assert_allclose(expanded, fp, atol=.005)
    q, s = pack(np.zeros((1, 32)))
    assert not q.any() and not s.any()


def test_chunks():
    class Store:
        def read(self, path):
            return b"short trace\n"
    assert list(chunks(Store(), ["run.txt"]))[0][0] == "run.txt@0"
