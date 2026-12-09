"""Term redaction applied by Store.put to every text write: a configured list of terms becomes a stable alias.

Off unless TRACEDB_REDACT_TERMS names a terms file. The file lives outside this repo; this module holds no terms.
When TRACEDB_REDACT_TERMS is not in the process environment, the five TRACEDB_REDACT_* settings are read from the
tracedb env file ($TRACEDB_ENV_FILE, default <home>/.config/tracedb/env), so a caller that never sourced it (a bare systemd
unit) still redacts. All five come from one source, never a mix. An env file that exists but cannot be read fails closed.
A host that must never write unredacted has a marker file, /etc/tracedb/require-redaction or
<home>/.local/share/tracedb/require-redaction ($TRACEDB_REDACT_REQUIRED_FILE names one more; it never replaces these):
there, finding no TRACEDB_REDACT_TERMS anywhere (env file missing, mistyped, or without the line) raises
RedactConfigError instead of turning redaction off. <home> is the account's home from the password database, never
$HOME or '~': a process run with another HOME still finds the env file and the marker.
  TRACEDB_REDACT_TERMS         path: one term per line (text after a TAB is ignored), '#' comments
  TRACEDB_REDACT_TERMS_SHA     optional sha256 pin of that file
  TRACEDB_REDACT_PATTERNS      optional path: '<id>\\t<regex>' per line; group 1 (or the whole match) is aliased
  TRACEDB_REDACT_PATTERNS_SHA  optional sha256 pin of that file
  TRACEDB_REDACT_ALIAS         alias prefix (default 'redacted-'); alias = prefix + sha256(term.lower())[:8]
The vault store ($VAULT_STORE, opened by spec) is never redacted: its files are credentials that must stay byte-exact.
Fail closed: when TRACEDB_REDACT_TERMS is set but the file is missing, unreadable, off its pin or empty (or a pattern does
not compile), load() raises RedactConfigError and Store.put writes nothing.
A term matches case-insensitively at a word boundary or a lower->Upper CamelCase transition on each side. Data that looks
binary (a NUL in the first 8 KiB) is left as is; text is handled with surrogateescape, so bytes around a match are kept.
"""
from __future__ import annotations

import hashlib
import os
import pwd
import re
from typing import Optional

SNIFF = 8192


class RedactConfigError(RuntimeError):
    pass


class Redactor:
    def __init__(self, rxs: list, prefix: str, terms: tuple = ()):
        self.rxs, self.prefix, self.terms = rxs, prefix, tuple(t.lower() for t in terms)
        self.fast = bool(self.terms) and all(t.isascii() for t in terms)  # substring test is exact only ASCII-to-ASCII

    def alias(self, term: str) -> str:
        return self.prefix + hashlib.sha256(term.lower().encode()).hexdigest()[:8]

    def text(self, s: str) -> tuple[str, int]:
        n = 0
        rxs = self.rxs
        # rxs[0] is the term regex: skip it when no term occurs at all. Only when terms and text are both ASCII: re's
        # IGNORECASE folds some non-ASCII letters (U+017F long s, U+212A Kelvin) onto ASCII ones that str.lower() does not.
        if self.fast and s.isascii():
            low = s.lower()
            if not any(t in low for t in self.terms):
                rxs = rxs[1:]
        for rx in rxs:
            s, k = rx.subn(lambda m: self.alias(m.group(1) if rx.groups else m.group(0)), s)
            n += k
        return s, n

    def data(self, b: bytes) -> tuple[bytes, int]:
        if b"\0" in b[:SNIFF]:
            return b, 0
        s, n = self.text(b.decode("utf-8", "surrogateescape"))
        return (s.encode("utf-8", "surrogateescape"), n) if n else (b, 0)


def term_regex(terms: list[str]) -> re.Pattern:
    alt = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    return re.compile(r"(?:(?<![A-Za-z0-9])|(?<=[a-z0-9])(?=[A-Z]))((?i:" + alt + r"))(?:(?![A-Za-z0-9])|(?<=[a-z])(?=[A-Z]))")


def _read_pinned(path: str, pin: Optional[str]) -> str:
    try:
        raw = open(path, "rb").read()
    except OSError as e:
        raise RedactConfigError(f"redact: cannot read {path} ({e.__class__.__name__}); refusing to write (fail closed)")
    pin = (pin or "").strip().lower()
    if pin and hashlib.sha256(raw).hexdigest() != pin:
        raise RedactConfigError(f"redact: {path} does not match its sha256 pin; refusing to write (fail closed)")
    return raw.decode("utf-8")


_cache: dict = {}
# Host markers: any one present means "never write unredacted here". The user-level one sits outside
# <home>/.config/tracedb, so a missing or mistyped env file is still caught.
ETC_MARKER = "/etc/tracedb/require-redaction"
USER_MARKER = ".local/share/tracedb/require-redaction"  # under _home()


def _pw_home() -> str:
    """The account's home from the password database; $HOME (a sandbox may set any) is not consulted."""
    return pwd.getpwuid(os.getuid()).pw_dir


_home = _pw_home  # tests point this at a tmp dir


def required_markers() -> list:
    extra = os.environ.get("TRACEDB_REDACT_REQUIRED_FILE")
    return [ETC_MARKER, os.path.join(_home(), USER_MARKER)] + ([extra] if extra else [])
_KEYS = ("TRACEDB_REDACT_TERMS", "TRACEDB_REDACT_TERMS_SHA", "TRACEDB_REDACT_PATTERNS", "TRACEDB_REDACT_PATTERNS_SHA",
         "TRACEDB_REDACT_ALIAS")


def _settings() -> dict:
    """The TRACEDB_REDACT_* settings: from the process environment when it names a terms file, else from the env file
    (shell KEY=VALUE lines; 'export ', quotes and $HOME / ~ in a value are handled)."""
    if os.environ.get("TRACEDB_REDACT_TERMS", "").strip():
        return {k: os.environ.get(k) for k in _KEYS}
    path = os.environ.get("TRACEDB_ENV_FILE") or os.path.join(_home(), ".config/tracedb/env")
    try:
        raw = open(path, encoding="utf-8").read()
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError) as e:
        raise RedactConfigError(f"redact: cannot read the env file ({e.__class__.__name__}); refusing to write (fail closed)")
    out = {}
    for l in raw.splitlines():
        l = l.strip()
        if l.startswith("export "):
            l = l[7:].lstrip()
        k, eq, v = l.partition("=")
        if eq and k in _KEYS:
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                v = v[1:-1]
            for h in ("${HOME}", "$HOME", "~"):
                if v == h or v.startswith(h + "/"):
                    v = _home() + v[len(h):]
                    break
            out[k] = v
    return out


def load() -> Optional[Redactor]:
    """The configured Redactor, None when redaction is off. Cached per (file, size, mtime)."""
    cfg = _settings()
    tp = (cfg.get("TRACEDB_REDACT_TERMS") or "").strip()
    if not tp:
        if any(os.path.lexists(m) for m in required_markers()):
            raise RedactConfigError("redact: this host requires redaction but no TRACEDB_REDACT_TERMS is configured "
                                    "(env file missing or without it); refusing to write (fail closed)")
        return None
    pp = (cfg.get("TRACEDB_REDACT_PATTERNS") or "").strip()
    try:
        key = tuple((p, os.stat(p).st_size, os.stat(p).st_mtime_ns) for p in (tp, pp) if p)
    except OSError as e:
        raise RedactConfigError(f"redact: cannot stat a redaction file ({e.__class__.__name__}); refusing to write (fail closed)")
    key += (cfg.get("TRACEDB_REDACT_TERMS_SHA"), cfg.get("TRACEDB_REDACT_PATTERNS_SHA"), cfg.get("TRACEDB_REDACT_ALIAS"))
    if key in _cache:
        return _cache[key]
    terms = [l.split("\t", 1)[0].strip() for l in _read_pinned(tp, cfg.get("TRACEDB_REDACT_TERMS_SHA")).splitlines()
             if l.strip() and not l.startswith("#")]
    terms = [t for t in terms if t]
    if not terms:
        raise RedactConfigError(f"redact: {tp} has no terms; refusing to write (an empty list is never 'nothing to redact')")
    rxs = [term_regex(terms)]
    if pp:
        for l in _read_pinned(pp, cfg.get("TRACEDB_REDACT_PATTERNS_SHA")).splitlines():
            if not l.strip() or l.startswith("#"):
                continue
            pid, _, rx = l.partition("\t")
            try:
                rxs.append(re.compile(rx))
            except re.error:
                raise RedactConfigError(f"redact: pattern {pid.strip()!r} does not compile; refusing to write (fail closed)")
    r = Redactor(rxs, cfg.get("TRACEDB_REDACT_ALIAS") or "redacted-", tuple(terms))
    _cache.clear()
    _cache[key] = r
    return r


# Keys the index writes (index.py _publish/build): SQLite gens, their zlib .files state, the manifest, the legacy file.
_INDEX_KEY = re.compile(r"index/(?:fts\.sqlite|v3/MANIFEST\.json|v3/g-[a-z]\d+-[0-9a-f]{12}\.(?:sqlite|files))")


def exempt_store(spec: Optional[str]) -> bool:
    """True for the vault store ($VAULT_STORE): credentials are stored byte-exact. Never for the main store
    ($TRACEDB_STORE), even when VAULT_STORE is mis-set to it."""
    def norm(x):
        return (x or "").strip().rstrip("/")
    v, s = norm(os.environ.get("VAULT_STORE")), norm(spec)
    return bool(s and v) and s == v and s != norm(os.environ.get("TRACEDB_STORE"))


def applies(path: str) -> bool:
    """False only for the index's own keys (built from already-redacted text; a zlib .files blob need not hold a NUL,
    so rewriting it could corrupt it). Any other key under index/ is redacted like everything else."""
    return not _INDEX_KEY.fullmatch(path)
