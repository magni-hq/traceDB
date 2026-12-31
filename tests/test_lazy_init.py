"""Tests for lazy top-level exports in tracedb.__init__."""
import json
import os
import subprocess
import sys

import pytest

import tracedb


def _run_py(code: str) -> dict:
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(tracedb.__file__)))
    out = subprocess.check_output([sys.executable, "-B", "-c", code], env=env, text=True)
    return json.loads(out)


def test_import_cli_and_serve_skip_store_and_backend():
    res = _run_py(
        "import json, sys, tracedb.cli, tracedb.serve\n"
        "print(json.dumps({"
        "'store': 'tracedb.store' in sys.modules, "
        "'backend': 'tracedb.backend' in sys.modules"
        "}))"
    )
    assert res == {"store": False, "backend": False}


def test_lazy_backend_export_skips_store_and_caches_in_module_dict():
    res = _run_py(
        "import json, sys, tracedb\n"
        "before = 'LocalBackend' in tracedb.__dict__\n"
        "cls = tracedb.LocalBackend\n"
        "from tracedb import backend\n"
        "print(json.dumps({"
        "'before': before, "
        "'after': 'LocalBackend' in tracedb.__dict__, "
        "'same': cls is backend.LocalBackend, "
        "'store_loaded': 'tracedb.store' in sys.modules, "
        "'backend_loaded': 'tracedb.backend' in sys.modules"
        "}))"
    )
    assert res == {
        "before": False,
        "after": True,
        "same": True,
        "store_loaded": False,
        "backend_loaded": True,
    }


def test_all_store_and_backend_exports_resolve_and_match_all():
    store_names = ["Store", "open_store", "BudgetExceeded", "NotFound", "Plan"]
    backend_names = ["LocalBackend", "S3Backend", "CASConflict"]
    assert tracedb.__all__ == store_names + backend_names

    from tracedb import backend, store

    for name in store_names:
        val = getattr(tracedb, name)
        assert val is getattr(store, name)
        assert tracedb.__dict__[name] is val

    for name in backend_names:
        val = getattr(tracedb, name)
        assert val is getattr(backend, name)
        assert tracedb.__dict__[name] is val


def test_unknown_attribute_raises_attribute_error_with_name():
    assert tracedb.__getattr__("Store").__name__ == "Store"
    assert tracedb.__getattr__("LocalBackend").__name__ == "LocalBackend"
    with pytest.raises(AttributeError) as exc:
        getattr(tracedb, "no_such_export")
    assert exc.value.args == ("no_such_export",)
