"""Package exports; store and backend load lazily so CLI fast paths skip them."""

_STORE = ("Store", "open_store", "BudgetExceeded", "NotFound", "Plan")
_BACKEND = ("LocalBackend", "S3Backend", "CASConflict")
__all__ = [*_STORE, *_BACKEND]


def __getattr__(name: str):
    if name in _STORE:
        from . import store
        val = getattr(store, name)
    elif name in _BACKEND:
        from . import backend
        val = getattr(backend, name)
    else:
        raise AttributeError(name)
    globals()[name] = val
    return val

