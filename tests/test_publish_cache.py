"""Coverage of local cache reuse on index publication."""
import hashlib
from inspect import getmodule
from unittest.mock import Mock

from test_index import build_index

ix = getmodule(build_index)


def test_cache_published(tmp_path):
    source = tmp_path / "staged"
    source.write_bytes(b"example")
    digest = hashlib.sha256(b"example").hexdigest()
    dest = Mock(dir=str(tmp_path))
    limit = 64 << 20
    shard = dict(file=str(source), bytes=limit)
    cache = tmp_path / f"idx-{digest[:16]}.sqlite"
    ix._cache_published(dest, "id", shard, digest)
    dest.locate.assert_not_called()
    shard["bytes"] += 1
    for entry in (None, {"sha": digest[:16] + "different"}):
        dest.locate.return_value = entry
        ix._cache_published(dest, "id", shard, digest)
        assert not cache.exists()
    dest.locate.return_value = {"sha": digest}
    ix._cache_published(dest, "id", shard, digest)
    assert cache.samefile(source)
    ix._cache_published(dest, "id", shard, digest)
    assert cache.samefile(source)


def test_cache_published_before_manifest(tmp_path):
    source = tmp_path / "staged"
    source.write_bytes(b"example")
    digest = hashlib.sha256(b"example").hexdigest()
    dest = Mock(dir=str(tmp_path))
    cache = tmp_path / f"idx-{digest[:16]}.sqlite"
    key = f"{ix.PREFIX_KEY}g-test-{digest[:12]}.sqlite"
    shard = dict(file=str(source), bytes=100 << 20, lo="", hi="", files=0, chunks=0)
    dest.locate.return_value = {"sha": digest}

    def publish(items):
        if items[0][0] == ix.MANIFEST:
            assert cache.read_bytes() == b"example"
        else:
            assert items[0][0] == key and not cache.exists()

    dest.put.side_effect = publish
    m = ix._publish(dest, [shard], {}, "test", "base", [], None, [""], "digest")
    assert m["gens"][0]["key"] == key
    dest.locate.assert_called_once_with(key)
    assert cache.read_bytes() == b"example"
    assert not source.exists()
