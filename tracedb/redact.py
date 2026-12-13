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
On every host, Store.put with redaction off refuses every s3:// store (any bucket or prefix, named or not) and a local
store that is the main store (TRACEDB_STORE from the process, $TRACEDB_ENV_FILE or <home>/.config/tracedb/env); only the
vault is exempt (for_store()). The one escape: TRACEDB_REDACT_OFF=1 in <home>/.config/tracedb/env (never the process
environment or $TRACEDB_ENV_FILE) on a host with no require-redaction marker.
  TRACEDB_REDACT_TERMS         path: one term per line (text after a TAB is ignored), '#' comments
  TRACEDB_REDACT_TERMS_SHA     optional sha256 pin of that file
  TRACEDB_REDACT_PATTERNS      optional path: '<id>\\t<regex>' per line; group 1 (or the whole match) is aliased
  TRACEDB_REDACT_PATTERNS_SHA  optional sha256 pin of that file
  TRACEDB_REDACT_ALIAS         alias prefix (default 'redacted-'); alias = prefix + sha256(term.lower())[:8]
The vault store (VAULT_STORE in <home>/.config/tracedb/env, never the process env; never in a main-store bucket) is not
redacted: its files are credentials that must stay byte-exact.
Fail closed: when TRACEDB_REDACT_TERMS is set but the file is missing, unreadable, off its pin or empty (or a pattern does
not compile), load() raises RedactConfigError and Store.put writes nothing.
A term matches case-insensitively at a word boundary or a lower->Upper CamelCase transition on each side; a term
longer than SHORT_MAX also matches next to a digit (term2, v2term), the same boundaries the leak scanner uses. Data that looks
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
    def __init__(self, rxs: list, prefix: str, terms: tuple = (), nterm: int = 1):
        self.rxs, self.prefix, self.terms, self.nterm = rxs, prefix, tuple(t.lower() for t in terms), nterm
        # a multi-word term also matches its words with other separators (term_regex), so the cheap pre-test looks
        # for the first word only; every written form maps to the alias of the term as listed
        self.needles = tuple(term_words(t)[0] if term_words(t) else t for t in self.terms)
        self.canon = {_squash(t): t for t in self.terms}
        self.fast = bool(self.terms) and all(t.isascii() for t in terms)  # substring test is exact only ASCII-to-ASCII

    def alias(self, term: str) -> str:
        term = self.canon.get(_squash(term), term.lower())
        return self.prefix + hashlib.sha256(term.encode()).hexdigest()[:8]

    def text(self, s: str) -> tuple[str, int]:
        n = 0
        rxs = self.rxs
        # rxs[:nterm] are the term regexes: skip them when no term occurs at all. Only when terms and text are both ASCII: re's
        # IGNORECASE folds some non-ASCII letters (U+017F long s, U+212A Kelvin) onto ASCII ones that str.lower() does not.
        if self.fast and s.isascii():
            low = s.lower()
            if not any(t in low for t in self.needles):
                rxs = rxs[self.nterm:]
        for rx in rxs:
            s, k = rx.subn(lambda m: self.alias(m.group(1) if rx.groups else m.group(0)), s)
            n += k
        return s, n

    def data(self, b: bytes) -> tuple[bytes, int]:
        if b"\0" in b[:SNIFF]:
            return b, 0
        s, n = self.text(b.decode("utf-8", "surrogateescape"))
        return (s.encode("utf-8", "surrogateescape"), n) if n else (b, 0)


def term_words(term: str) -> list[str]:
    return [w for w in re.split(r"[\W_]+", term.lower()) if w]


def _squash(s: str) -> str:
    return re.sub(r"[\W_]+", "", s.lower())


def _term_alt(term: str) -> str:
    """A term of 2+ words matches its words joined by any run of 0-3 separators (space, underscore, dot, slash,
    nothing, ...), not only the separator in the list; a 1-word term matches as written."""
    w = term_words(term)
    return SEP.join(map(re.escape, w)) if len(w) > 1 else re.escape(term)


SEP = r"[^A-Za-z0-9]{0,3}"


SHORT_MAX = 3  # a term this short or shorter is not matched next to a digit (in ids and encoded runs it is noise)
_DS, _DE = r"|(?<=[0-9])(?=[A-Za-z])", r"|(?<=[A-Za-z])(?=[0-9])"
# raw JSON keeps escapes as text: in "\n<name>" the char before the name is the "n" of "\n", a letter, so a term
# right after a JSON escape (\n \t \r \b \f or \uXXXX) also has a left boundary
_JE = r"|(?<=\\[nrtbf])|(?<=\\u[0-9A-Fa-f]{4})"


def term_regex(terms: list[str], digits: bool = False) -> re.Pattern:
    alt = "|".join(_term_alt(t) for t in sorted(terms, key=len, reverse=True))
    return re.compile(r"(?:(?<![A-Za-z0-9])|(?<=[a-z0-9])(?=[A-Z])" + _JE + (_DS if digits else "") + r")((?i:" + alt
                      + r"))(?:(?![A-Za-z0-9])|(?<=[a-z])(?=[A-Z])" + (_DE if digits else "") + r")")


def term_regexes(terms: list[str]) -> list[re.Pattern]:
    """Long terms with digit boundaries first, then short terms without."""
    long, short = [t for t in terms if len(t) > SHORT_MAX], [t for t in terms if len(t) <= SHORT_MAX]
    return [term_regex(g, d) for g, d in ((long, True), (short, False)) if g]


def _read_pinned(path: str, pin: Optional[str]) -> str:
    try:
        with open(path, "rb") as f:
            raw = f.read()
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
OFF_KEY = "TRACEDB_REDACT_OFF"  # '1' in <home>/.config/tracedb/env only, on a host with no marker
_KEYS = ("TRACEDB_REDACT_TERMS", "TRACEDB_REDACT_TERMS_SHA", "TRACEDB_REDACT_PATTERNS", "TRACEDB_REDACT_PATTERNS_SHA",
         "TRACEDB_REDACT_ALIAS")


def _env_file(path: str) -> dict:
    """KEY=VALUE lines of a tracedb env file ('export ', quotes and $HOME / ~ in a value are handled); {} when absent.
    A file that exists but cannot be read fails closed."""
    try:
        with open(path, encoding="utf-8") as f:
            raw = f.read()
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
        if eq and (k in _KEYS or k in ("TRACEDB_STORE", "VAULT_STORE", OFF_KEY)):
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                v = v[1:-1]
            for h in ("${HOME}", "$HOME", "~"):
                if v == h or v.startswith(h + "/"):
                    v = _home() + v[len(h):]
                    break
            out[k] = v
    return out


def _home_env_file() -> str:
    return os.path.join(_home(), ".config/tracedb/env")


def _settings() -> dict:
    """The TRACEDB_REDACT_* settings: from the process environment when it names a terms file, else from the env file."""
    if os.environ.get("TRACEDB_REDACT_TERMS", "").strip():
        return {k: os.environ.get(k) for k in _KEYS}
    f = _env_file(os.environ.get("TRACEDB_ENV_FILE") or _home_env_file())
    return {k: f[k] for k in _KEYS if k in f}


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
    rxs = term_regexes(terms)
    nterm = len(rxs)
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
    r.nterm = nterm
    _cache.clear()
    _cache[key] = r
    return r


# Keys the index writes (index.py _publish/build): SQLite gens, their zlib .files state, the manifest, the legacy file.
_INDEX_KEY = re.compile(r"index/(?:fts\.sqlite|v3/MANIFEST\.json|v3/g-[a-z]\d+-[0-9a-f]{12}\.(?:sqlite|files))")


def _store_key(spec: Optional[str]) -> str:
    """One spelling per store: query (?profile=..) dropped, repeated and trailing '/' collapsed; local paths resolved."""
    s = (spec or "").strip().partition("?")[0]
    if not s:
        return ""
    if s.startswith("s3://"):
        return "s3://" + re.sub(r"/+", "/", s[5:]).strip("/")
    return os.path.realpath(os.path.expanduser(s))


def _bucket(key: str) -> str:
    return "s3://" + key[5:].split("/", 1)[0] if key.startswith("s3://") else key


def exempt_store(spec: Optional[str]) -> bool:
    """True for the vault store: credentials are stored byte-exact. The vault is VAULT_STORE in
    <home>/.config/tracedb/env only (never the process environment or $TRACEDB_ENV_FILE, so a caller cannot name the main
    store its vault), and a store in the bucket of any main store is never the vault."""
    k = _store_key(spec)
    v = _store_key(_env_file(_home_env_file()).get("VAULT_STORE"))
    if not k or k != v:
        return False
    return _bucket(k) not in {_bucket(m) for m in main_stores()}


def main_stores() -> set:
    """The main store as this account knows it: $TRACEDB_STORE, and TRACEDB_STORE in $TRACEDB_ENV_FILE and in
    <home>/.config/tracedb/env (read even when the process names another env file or HOME)."""
    vals = [os.environ.get("TRACEDB_STORE")]
    for path in {os.environ.get("TRACEDB_ENV_FILE") or "", _home_env_file()} - {""}:
        vals.append(_env_file(path).get("TRACEDB_STORE"))
    return {k for k in map(_store_key, vals) if k}


def for_store(spec: Optional[str]) -> Optional[Redactor]:
    """The Redactor Store.put uses for a store: None for the vault store, or for a local non-main store with redaction
    off; raises RedactConfigError when redaction is off and the store is on S3 (any bucket: the main store, a sibling
    prefix, or a bucket nobody named in an env file) or is the main store, unless <home>/.config/tracedb/env sets
    TRACEDB_REDACT_OFF=1 and the host has no marker. The opt-out is read from that one file only, so a caller cannot
    turn the guard off through its own environment."""
    if exempt_store(spec):
        return None
    red = load()
    if red is not None:
        return red
    key = _store_key(spec)
    if key.startswith("s3://") or (key and key in main_stores()):
        off = _env_file(_home_env_file()).get(OFF_KEY, "").strip() == "1"
        if off and not any(os.path.lexists(m) for m in required_markers()):
            return None
        raise RedactConfigError("redact: refusing to write an S3 or main store unredacted: no TRACEDB_REDACT_TERMS is "
                                "configured (set it, write through a host that has it, or set TRACEDB_REDACT_OFF=1 in the "
                                "account env file on a host allowed to write unredacted)")
    return None


def applies(path: str) -> bool:
    """False only for the index's own keys (built from already-redacted text; a zlib .files blob need not hold a NUL,
    so rewriting it could corrupt it). Any other key under index/ is redacted like everything else."""
    return not _INDEX_KEY.fullmatch(path)
