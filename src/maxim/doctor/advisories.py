"""Published security advisories against this interpreter's pymaxim (#1295 piece 1).

The spec is ``docs/plans/advisory_check_approach.md`` (design rounds 1 to 6, owner decisions D1–D13). In short:

- **The feed** is the repository's own advisory list, read WITHOUT credentials through ``utils/http`` (a registered
  endpoint with no ``auth_provider``, the ``public`` address policy, a fixed generic User-Agent, no redirects). A
  token would also return drafts, so a response holding any entry that is not ``published`` or ``withdrawn`` is
  refused whole and nothing from it is cached.
- **The floor**: a list with fewer than :data:`MIN_PUBLISHED_ADVISORIES` published-plus-withdrawn entries is "could
  not check (feed incomplete)", on every judgment, cache reads included.
- **The version rule** (:func:`judge_advisory`): the range test OR the patched test; anything that cannot be read
  is "could not check advisory X", never skipped and never clean.
- **The cache** (``util/advisory_cache.json`` in the data home, default ``~/.maxim``) keeps the filtered list, its
  fetch time and when the install last had a good check, never a verdict. Only ``maxim doctor`` refreshes it, at
  most once per :data:`CACHE_TTL_S` by the fetch time alone (X9: Windows included).
- **A good check** (X1) is a list that met the floor, fetched no later than now, in this user's own file (B9, D13),
  that judged EVERY published advisory and found none affecting the install. Anything less is "could not check",
  aged by D5 from the last good check.
- **Callers**: ``maxim doctor`` fetches (``allow_fetch=True``); ``maxim.diagnose()`` and a run's start read the
  cache only and never fetch (D3, D10).

Nothing about the install leaves the machine: the request carries no version, and the comparison is local.
"""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from maxim.utils.net import redact_urls

logger = logging.getLogger(__name__)

# ─── constants ──────────────────────────────────────────────────────────────

FEED_ENDPOINT = "maxim_security_advisories"
FEED_BASE_URL = "https://api.github.com"
FEED_PATH = "/repos/dennys246/Maxim/security-advisories"
FEED_HOST = "api.github.com"
USER_AGENT = "maxim-advisory-check"
"""Fixed and generic (GitHub requires a User-Agent): no version, host or mesh detail."""

PER_PAGE = 30
MAX_PAGES = 10
MAX_PAGE_BYTES = 1 << 20

MIN_PUBLISHED_ADVISORIES = 7
"""Published-plus-withdrawn advisories the feed must list, or it is "feed incomplete" (D9). Raised by hand when an
advisory is published; LOWERED in a release if GitHub Support deletes one (a stale value only weakens the check, but
a value above the live count makes every install read "could not check"; round 5 F3). Live count on 2026-12-21: 7."""

CACHE_FILE = "advisory_cache.json"
CACHE_FILE_TYPE = "advisory_cache"
CACHE_TTL_S = 24 * 3600.0
GOOD_CHECK_MAX_AGE_S = 7 * 24 * 3600.0
"""D5: "could not check" is WARN while the last good check is younger than this, then FAIL."""
RATE_LIMIT_WAIT_CAP_S = 3600.0
_MAX_CACHE_BYTES = 4 << 20

PACKAGE_ECOSYSTEM = "pip"
PACKAGE_NAME = "pymaxim"
_ACCEPTED_STATES = frozenset({"published", "withdrawn"})


# ─── errors and results ─────────────────────────────────────────────────────


class FeedUnavailable(Exception):
    """The feed could not be read or used: the reason is shown as "could not check (<reason>)"."""

    def __init__(self, reason: str, *, rate_limited_until: float | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.rate_limited_until = rate_limited_until


@dataclass(frozen=True)
class AdvisoryJudgment:
    """One advisory judged against the installed versions. Runtime-only, never persisted (CC3 does not apply)."""

    ghsa_id: str
    severity: str
    patched: str | None
    affected: bool
    unchecked_reason: str | None = None


@dataclass(frozen=True)
class ListVerdict:
    """A whole list judged. Runtime-only, never persisted (CC3 does not apply)."""

    affected: tuple[AdvisoryJudgment, ...] = ()
    unchecked: tuple[AdvisoryJudgment, ...] = ()
    incomplete_reason: str | None = None

    @property
    def clean(self) -> bool:
        return not self.affected and not self.unchecked and self.incomplete_reason is None


@dataclass(frozen=True)
class CacheRead:
    """What the cache file held. Runtime-only, never persisted (CC3 does not apply).

    ``owner_verified`` is False on a platform with no ``getuid`` (Windows, D13): an affected list still counts, a
    clean one is never a good check. ``problem`` names why the file was ignored (other owner, symlink, shape)."""

    fetched_at: float | None = None
    advisories: list[dict[str, Any]] | None = None
    rate_limited_until: float | None = None
    last_good_at: float | None = None
    owner_verified: bool = True
    problem: str | None = None


@dataclass(frozen=True)
class InstallVersions:
    """The version reads of this interpreter's install (D6). Runtime-only (CC3 does not apply).

    ``error`` set with ``versions`` empty: nothing could be judged. ``error`` set with ``versions`` holding
    ``maxim.__version__`` alone (reading 2: the package metadata is missing): that read is judged and any advisory
    it hits is named, but the row stays FAIL "could not check the install"."""

    versions: tuple[Any, ...] = ()  # packaging Versions
    shown: str = ""
    notes: tuple[str, ...] = ()
    upgrade: str = ""
    error: str | None = None


@dataclass(frozen=True)
class AdvisoryOutcome:
    """The check's answer, before it becomes a doctor row. Runtime-only (CC3 does not apply)."""

    status: Literal["ok", "warn", "fail", "info"]
    message: str
    fix: str | None = None
    notes: tuple[str, ...] = field(default=())
    affected: tuple[str, ...] = ()


# ─── the version rule ───────────────────────────────────────────────────────

_CLAUSE = re.compile(r"^(<=|>=|==|<|>|=)\s*(\S+)$")
_LOWER_BOUND_OPS = frozenset({">", ">=", "=="})


def _version_module() -> Any:
    """``packaging.version`` (a core dependency, D7); raises ``OptionalDependencyError`` when it is missing."""
    import importlib

    from maxim.utils.optional_deps import require_optional_dependency

    # Probe the distribution's import name so the hint reads ``pip install packaging`` (X8), then the submodule.
    require_optional_dependency("packaging", feature="the security advisory check")
    return importlib.import_module("packaging.version")


def _parse_version(text: str) -> Any:
    """A PEP 440 ``Version``. Raises ``ValueError`` (``InvalidVersion`` is one; so is a number over 4300 digits)."""
    return _version_module().Version(text)


def _parse_range(text: str) -> list[tuple[str, Any]]:
    """``"> 1.0, <= 1.3.4"`` as ``[(op, Version)]``; GitHub's ``=`` is ``==``. Raises ``ValueError`` when unreadable."""
    clauses = [part.strip() for part in text.split(",")]
    if not clauses or any(not part for part in clauses):
        raise ValueError(f"unreadable range {text[:80]!r}")
    parsed: list[tuple[str, Any]] = []
    for part in clauses:
        match = _CLAUSE.match(part)
        if match is None:
            raise ValueError(f"unreadable range clause {part[:80]!r}")
        op = "==" if match.group(1) == "=" else match.group(1)
        parsed.append((op, _parse_version(match.group(2))))
    return parsed


def _holds(op: str, installed: Any, bound: Any) -> bool:
    if op == "<":
        return bool(installed < bound)
    if op == "<=":
        return bool(installed <= bound)
    if op == ">":
        return bool(installed > bound)
    if op == ">=":
        return bool(installed >= bound)
    return bool(installed == bound)


def _all_hold(clauses: list[tuple[str, Any]], installed: Any) -> bool:
    """Every clause holds for the raw version, or every clause for its release segment (epoch kept, F4)."""
    segment = _parse_version(installed.base_version)
    return all(_holds(op, installed, b) for op, b in clauses) or all(_holds(op, segment, b) for op, b in clauses)


def _single_patched_version(value: str) -> Any | None:
    """``None`` for no fixed release yet (empty); the one ``Version``; ``ValueError`` for a range or a list (E1)."""
    text = value.strip()
    if not text:
        return None
    if "," in text or any(ch.isspace() for ch in text) or text[0] in "<>=!~":
        raise ValueError(f"patched_versions is not one version: {text[:80]!r}")
    return _parse_version(text)


def entry_matches(range_value: Any, patched_value: Any, installed: Any) -> bool:
    """Whether one ``vulnerabilities[]`` entry flags ``installed`` (the note's "## The version rule").

    The range test: every clause holds for the raw version or for its release segment. The patched test, with one
    patched version ``P``: the raw version is below ``P`` and every lower-bound clause (``>``, ``>=``, and ``==``,
    which bounds from below too, G2) holds, read the same way. Either test is enough (F1). Raises ``ValueError`` or
    ``TypeError`` when the entry cannot be read; a non-string value is refused before any parsing (G1).
    """
    if not isinstance(range_value, str):
        raise TypeError(f"vulnerable_version_range is {type(range_value).__name__}, not a string")
    if patched_value is not None and not isinstance(patched_value, str):
        raise TypeError(f"patched_versions is {type(patched_value).__name__}, not a string")
    clauses = _parse_range(range_value)
    if _all_hold(clauses, installed):
        return True
    patched = _single_patched_version(patched_value) if patched_value is not None else None
    if patched is None:
        return False
    lower = [(">=" if op == "==" else op, bound) for op, bound in clauses if op in _LOWER_BOUND_OPS]
    return bool(installed < patched) and _all_hold(lower, installed)


def _names_this_package(vuln: dict[str, Any]) -> bool:
    package = vuln.get("package")
    if not isinstance(package, dict):
        return False
    ecosystem, name = package.get("ecosystem"), package.get("name")
    if not isinstance(ecosystem, str) or not isinstance(name, str):
        return False
    normalized = re.sub(r"[-_.]+", "-", name).lower()
    return ecosystem.lower() == PACKAGE_ECOSYSTEM and normalized == PACKAGE_NAME


def _display_patched(vulns: list[dict[str, Any]]) -> str | None:
    values = [v.get("patched_versions") for v in vulns]
    shown = [v.strip() for v in values if isinstance(v, str) and v.strip()]
    return ", ".join(shown) if shown else None


def judge_advisory(entry: dict[str, Any], installed: tuple[Any, ...]) -> AdvisoryJudgment:
    """One advisory against every installed version read (D6: affected if ANY read is)."""
    ghsa_id = str(entry.get("ghsa_id"))
    raw_severity = entry.get("severity")
    severity = raw_severity if isinstance(raw_severity, str) else "unknown"
    raw_vulns = entry.get("vulnerabilities")
    vulns = (
        [v for v in raw_vulns if isinstance(v, dict) and _names_this_package(v)] if isinstance(raw_vulns, list) else []
    )
    patched = _display_patched(vulns)
    if not vulns:
        return AdvisoryJudgment(ghsa_id, severity, patched, False, f"no {PACKAGE_ECOSYSTEM}/{PACKAGE_NAME} entry")
    unchecked: str | None = None
    for vuln in vulns:
        for version in installed:
            try:
                if entry_matches(vuln.get("vulnerable_version_range"), vuln.get("patched_versions"), version):
                    return AdvisoryJudgment(ghsa_id, severity, patched, True)
            except (ValueError, TypeError) as e:  # InvalidVersion is a ValueError; so is a 4300+ digit number (F2)
                unchecked = redact_urls(str(e))[:160]
    return AdvisoryJudgment(ghsa_id, severity, patched, False, unchecked)


def judge_list(advisories: list[dict[str, Any]], installed: tuple[Any, ...]) -> ListVerdict:
    """The whole list: the floor (on every judgment), then each published advisory. Withdrawn ones count toward the
    floor and never toward the verdict (A6)."""
    incomplete = None
    if len(advisories) < MIN_PUBLISHED_ADVISORIES:
        incomplete = (
            f"feed incomplete: {len(advisories)} published or withdrawn advisories listed, "
            f"at least {MIN_PUBLISHED_ADVISORIES} expected"
        )
    affected: list[AdvisoryJudgment] = []
    unchecked: list[AdvisoryJudgment] = []
    for entry in advisories:
        if entry.get("state") != "published":
            continue
        judgment = judge_advisory(entry, installed)
        if judgment.affected:
            affected.append(judgment)
        elif judgment.unchecked_reason is not None:
            unchecked.append(judgment)
    return ListVerdict(tuple(affected), tuple(unchecked), incomplete)


# ─── the feed ───────────────────────────────────────────────────────────────


def _ensure_endpoint() -> None:
    from maxim.utils import http

    if http.is_registered(FEED_ENDPOINT):
        return
    http.register_endpoint(
        http.HTTPEndpoint(
            name=FEED_ENDPOINT,
            base_url=FEED_BASE_URL,
            default_headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"},
            auth_provider=None,  # never with credentials: a token also returns drafts
            timeouts=http.TimeoutPolicy(connect_s=3.0, read_s=10.0, pool_s=15.0),
            max_pool_connections=1,
            internal=False,
            address_policy="public",
        )
    )


def _header(headers: Any, name: str) -> str:
    if not headers:
        return ""
    for key, value in dict(headers).items():
        if str(key).lower() == name:
            return str(value)
    return ""


def _rate_limit_reset(headers: Any, now: float) -> float:
    """When the rate limit lifts, from ``x-ratelimit-reset`` (epoch) or ``retry-after`` (s), capped at 1 h."""
    candidates: list[float] = []
    for name, base in (("x-ratelimit-reset", 0.0), ("retry-after", now)):
        raw = _header(headers, name).strip()
        try:
            candidates.append(base + float(raw))
        except ValueError:
            continue
    until = max(candidates) if candidates else now + RATE_LIMIT_WAIT_CAP_S
    return min(max(until, now), now + RATE_LIMIT_WAIT_CAP_S)


def _http_failure(e: Exception, now: float) -> FeedUnavailable:
    """An ``HTTPError`` from the feed as "could not check": a 403 with no requests left, or any 429, is rate limited
    (GitHub's unauthenticated limit arrives as 403); any other status is named."""
    from maxim.utils import http

    response = getattr(e, "response", None)
    headers = response.headers if response is not None else {}
    status = getattr(e, "status", None)
    if isinstance(e, http.HTTPRateLimited) or (
        isinstance(e, http.HTTPAuthError) and status == 403 and _header(headers, "x-ratelimit-remaining").strip() == "0"
    ):
        until = _rate_limit_reset(headers, now)
        return FeedUnavailable("rate limited by api.github.com", rate_limited_until=until)
    if status is not None:
        return FeedUnavailable(f"HTTP {status} from {FEED_HOST}")
    return FeedUnavailable(redact_urls(f"{type(e).__name__}: {getattr(e, 'fix_hint', '') or e}")[:200])


def _has_next_link(headers: Any) -> bool:
    return any('rel="next"' in part for part in _header(headers, "link").split(","))


def _filter_entry(entry: Any) -> dict[str, Any]:
    """Only the fields the check reads (A7). Raises ``FeedUnavailable`` on a shape error or a non-public state."""
    if not isinstance(entry, dict):
        raise FeedUnavailable("unexpected response shape: an entry is not an object")
    state = entry.get("state")
    if state not in _ACCEPTED_STATES:
        # Never name the entry: it may be a draft (an authenticated path returns them).
        raise FeedUnavailable("the response held an entry that is not published or withdrawn; nothing from it was used")
    ghsa_id = entry.get("ghsa_id")
    vulns = entry.get("vulnerabilities")
    if not isinstance(ghsa_id, str) or not ghsa_id or not isinstance(vulns, list):
        raise FeedUnavailable("unexpected response shape: an advisory without an id or a vulnerabilities list")
    kept: list[dict[str, Any]] = []
    for vuln in vulns:
        if not isinstance(vuln, dict):
            raise FeedUnavailable("unexpected response shape: a vulnerability is not an object")
        package = vuln.get("package")
        kept.append(
            {
                "package": {
                    "ecosystem": package.get("ecosystem") if isinstance(package, dict) else None,
                    "name": package.get("name") if isinstance(package, dict) else None,
                },
                "vulnerable_version_range": vuln.get("vulnerable_version_range"),
                "patched_versions": vuln.get("patched_versions"),
            }
        )
    published_at = entry.get("published_at")
    severity = entry.get("severity")
    return {
        "ghsa_id": ghsa_id,
        "state": state,
        "severity": severity if isinstance(severity, str) else None,
        "published_at": published_at if isinstance(published_at, str) else None,
        "vulnerabilities": kept,
    }


def _fetch_page(page: int, now: float) -> tuple[list[Any], bool]:
    """One page: ``(entries, more)``. Only ever ``page=N`` of the registered endpoint, never a URL the response names."""
    from maxim.utils import http

    try:
        response = http.get(
            FEED_ENDPOINT,
            FEED_PATH,
            params={"per_page": PER_PAGE, "page": page},
            max_bytes=MAX_PAGE_BYTES,
        )
    except http.HTTPError as e:
        raise _http_failure(e, now) from e
    if response.status != 200:  # a 3xx: redirects are off, so a moved or renamed repo reads as empty otherwise
        raise FeedUnavailable(f"HTTP {response.status} from {FEED_HOST}")
    if response.truncated:
        raise FeedUnavailable(f"a page of the feed is over {MAX_PAGE_BYTES} bytes")
    try:
        data = response.json()
    except ValueError as e:
        raise FeedUnavailable("unexpected response: not JSON") from e
    if not isinstance(data, list):
        raise FeedUnavailable("unexpected response shape: not a list")
    return data, len(data) >= PER_PAGE or _has_next_link(response.headers)


def fetch_feed(now: float) -> list[dict[str, Any]]:
    """Every published or withdrawn advisory, filtered (A7). Raises :class:`FeedUnavailable`; may raise
    ``OfflineRefusal`` when the offline latch engages mid-fetch (the caller judges its cache then)."""
    _ensure_endpoint()
    entries: list[dict[str, Any]] = []
    for page in range(1, MAX_PAGES + 1):
        raw, more = _fetch_page(page, now)
        entries.extend(_filter_entry(item) for item in raw)
        if not more:
            return entries
    raise FeedUnavailable(f"the feed is longer than {MAX_PAGES} pages of {PER_PAGE}")


# ─── the cache ──────────────────────────────────────────────────────────────

_MAX_TIMESTAMP = 1e11  # year ~5138: anything later is not a time this cache could hold (X7)


def cache_path() -> Path:
    """Doctor's cache path; resolving it creates the data home (doctor writes there)."""
    from maxim.utils.paths import data_home

    return data_home() / "util" / CACHE_FILE


def _cache_path_no_create() -> Path:
    """The same path for a reader that must never create the data home or exit on an unwritable one (a run's start)."""
    from maxim.utils.paths import data_home_path

    return data_home_path() / "util" / CACHE_FILE


def _number(value: Any) -> float | None:
    """A finite timestamp in ``[0, _MAX_TIMESTAMP]``, else None (X7)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if 0.0 <= number <= _MAX_TIMESTAMP else None  # NaN fails both comparisons


def _current_uid() -> int | None:
    """This user's uid; ``None`` where there is no ``getuid`` (Windows, D13)."""
    getuid = getattr(os, "getuid", None)
    return getuid() if getuid is not None else None


def _open_owned(path: Path) -> tuple[int | None, bool, str | None]:
    """``(fd, owner_verified, problem)``: opened without following a symlink and without blocking (a FIFO would
    hang the open, X2), the type and owner read off the descriptor (B9)."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None, True, None
    except OSError as e:
        return None, True, f"the cache could not be opened ({type(e).__name__}; a symlink is refused)"
    try:
        st = os.fstat(fd)
    except OSError as e:
        os.close(fd)
        return None, True, f"the cache could not be read ({type(e).__name__})"
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        return None, True, "the cache is not a regular file and was ignored"
    uid = _current_uid()
    if uid is None:  # Windows (D13): the owner cannot be verified
        return fd, False, None
    if st.st_uid != uid:
        os.close(fd)
        return None, True, "the cache is owned by another user and was ignored"
    return fd, True, None


def read_cache(path: Path | None = None) -> CacheRead:
    """The cache as it stands; never raises for a bad file (it is reported as ``problem`` and ignored)."""
    from maxim.utils.format_version import check_format_version

    path = cache_path() if path is None else path
    fd, verified, problem = _open_owned(path)
    if fd is None:
        return CacheRead(problem=problem)
    try:
        with os.fdopen(fd, "rb") as handle:
            raw = handle.read(_MAX_CACHE_BYTES + 1)
    except OSError as e:
        return CacheRead(problem=f"the cache could not be read ({type(e).__name__})")
    if len(raw) > _MAX_CACHE_BYTES:
        return CacheRead(problem="the cache is too large and was ignored")
    try:
        data = json.loads(raw)
    except ValueError:
        return CacheRead(problem="the cache is not valid JSON and was ignored")
    if not isinstance(data, dict):
        return CacheRead(problem="the cache is not a JSON object and was ignored")
    check_format_version(data, CACHE_FILE_TYPE, log=logger)
    advisories = data.get("advisories")
    if advisories is not None and not (isinstance(advisories, list) and all(isinstance(a, dict) for a in advisories)):
        return CacheRead(problem="the cache's advisory list has the wrong shape and was ignored")
    return CacheRead(
        fetched_at=_number(data.get("fetched_at")) if advisories is not None else None,
        advisories=advisories,
        rate_limited_until=_number(data.get("rate_limited_until")),
        last_good_at=_number(data.get("last_good_at")),
        owner_verified=verified,
    )


def write_cache(
    *,
    fetched_at: float | None,
    advisories: list[dict[str, Any]] | None,
    rate_limited_until: float | None,
    last_good_at: float | None = None,
) -> None:
    from maxim.utils.atomic_io import atomic_write_json
    from maxim.utils.format_version import with_format_version

    path = cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fetched_at": fetched_at,
        "advisories": advisories,
        "rate_limited_until": rate_limited_until,
        "last_good_at": last_good_at,
    }
    atomic_write_json(str(path), with_format_version(payload))


def _write_noted(**fields: Any) -> str | None:
    """Write the cache AFTER the row is judged (X3): a failed write is a note on the row, never its verdict."""
    try:
        write_cache(**fields)
    except OSError as e:
        return f"the advisory cache could not be written ({type(e).__name__}); the next doctor run fetches again"
    return None


def _list_trusted(cache: CacheRead, now: float) -> bool:
    """A list met the floor and its fetch time is not in the future (B6)."""
    return (
        cache.advisories is not None
        and cache.fetched_at is not None
        and cache.fetched_at <= now
        and len(cache.advisories) >= MIN_PUBLISHED_ADVISORIES
    )


def is_good(cache: CacheRead, now: float, install: InstallVersions) -> bool:
    """A good check (X1): the floor met, ``fetched_at`` not in the future (B6), this user's file (B9, D13), and a clean
    verdict: every published advisory judged and none affecting this install."""
    if not (_list_trusted(cache, now) and cache.owner_verified):
        return False
    assert cache.advisories is not None
    return judge_list(cache.advisories, install.versions).clean


def _last_good_at(cache: CacheRead, now: float, install: InstallVersions) -> float | None:
    """When this install last had a good check, for D5's clock: the cached list's own fetch when it is clean now,
    else the recorded ``last_good_at`` (never after the fetch it rides on). An unverified owner (Windows) still
    ages here, so a recent clean cache there reads WARN, never ok (D13)."""
    if not _list_trusted(cache, now):
        return None
    assert cache.advisories is not None and cache.fetched_at is not None
    if install.error is None and judge_list(cache.advisories, install.versions).clean:
        return cache.fetched_at
    recorded = cache.last_good_at
    return recorded if recorded is not None and recorded <= cache.fetched_at else None


# ─── the install ────────────────────────────────────────────────────────────


def _upgrade_command(editable: bool, claimed: bool) -> str:
    """How this install upgrades (A10), read from files only: no subprocess."""
    if editable or not claimed:
        return "`git pull` in the checkout, then `pip install -e .`"
    prefix = Path(sys.prefix)
    if (prefix / "uv-receipt.toml").is_file():
        return f"`uv tool upgrade {PACKAGE_NAME}`"
    if "pipx" in prefix.parts and "venvs" in prefix.parts:
        return f"`pipx upgrade {PACKAGE_NAME}`"
    installer = ""
    try:
        from importlib import metadata

        installer = (metadata.distribution(PACKAGE_NAME).read_text("INSTALLER") or "").strip().lower()
    except (ImportError, OSError, ValueError) as e:
        logger.debug("advisory check: INSTALLER unreadable (%s)", type(e).__name__)
    if installer == "uv":
        return f"`uv pip install -U {PACKAGE_NAME}`"
    return f"`{sys.executable} -m pip install -U {PACKAGE_NAME}`"


def _is_editable() -> bool:
    from importlib import metadata

    try:
        text = metadata.distribution(PACKAGE_NAME).read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return False
    if not text:
        return False
    try:
        info = json.loads(text)
    except ValueError:
        return False
    return isinstance(info, dict) and isinstance(info.get("dir_info"), dict) and bool(info["dir_info"].get("editable"))


def read_install_versions() -> InstallVersions:
    """Both version reads (A9, D6), with ``check_maxim_install``'s shadow detection reused (no subprocess)."""
    from importlib import metadata

    import maxim
    from maxim.utils.child_env import claimed_by_a_distribution, own_site_dirs

    imported = Path(maxim.__file__).resolve().parent
    in_site = any(imported.is_relative_to(Path(root)) for root in own_site_dirs())
    claimed = in_site and claimed_by_a_distribution(imported)
    editable = _is_editable()
    notes: list[str] = []
    if in_site and not claimed:
        notes.append(f"maxim is imported from {imported}, which no installed package claims (a stray copy)")
    elif not in_site or editable:
        notes.append("source checkout: its version is the last published one, and the verdict is unchanged")
    upgrade = _upgrade_command(editable, claimed)
    module_version = getattr(maxim, "__version__", None)
    try:
        meta_version: str | None = metadata.version(PACKAGE_NAME)
    except metadata.PackageNotFoundError:
        meta_version = None
    if not isinstance(module_version, str):
        return InstallVersions(error="maxim.__version__ is missing", notes=tuple(notes), upgrade=upgrade)
    try:
        module_parsed = _parse_version(module_version)
        meta_parsed = _parse_version(meta_version) if meta_version is not None else None
    except ValueError as e:
        error = f"the installed version does not parse ({redact_urls(str(e))[:120]})"
        return InstallVersions(error=error, notes=tuple(notes), upgrade=upgrade)
    if meta_parsed is None:  # reading 2: judge maxim.__version__ alone, and still say the install was not checked
        return InstallVersions(
            versions=(module_parsed,),
            shown=module_version,
            notes=tuple(notes),
            upgrade=upgrade,
            error=f"{PACKAGE_NAME}'s package metadata is missing",
        )
    shown = module_version if module_version == meta_version else f"{module_version}, metadata says {meta_version}"
    return InstallVersions(versions=(module_parsed, meta_parsed), shown=shown, notes=tuple(notes), upgrade=upgrade)


# ─── the judgment ───────────────────────────────────────────────────────────


def _utc(ts: float) -> str:
    try:
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except (OverflowError, OSError, ValueError):  # X7: an out-of-range time is shown, never raised
        return f"an unreadable time ({ts!r})"


def _age(seconds: float) -> str:
    if seconds < 3600:
        return f"{int(seconds // 60)} min"
    if seconds < 2 * 86400:
        return f"{seconds / 3600:.0f} h"
    return f"{seconds / 86400:.0f} days"


def _affected_outcome(verdict: ListVerdict, install: InstallVersions, notes: list[str]) -> AdvisoryOutcome:
    hits = tuple(
        f"{j.ghsa_id} ({j.severity}, {'fixed in ' + j.patched if j.patched else 'no fixed release yet'})"
        for j in verdict.affected
    )
    extra = [f"could not check advisory {j.ghsa_id}: {j.unchecked_reason}" for j in verdict.unchecked]
    if verdict.incomplete_reason is not None:
        extra.append(verdict.incomplete_reason)
    return AdvisoryOutcome(
        status="fail",
        message=f"this interpreter's install ({install.shown}) is affected by {len(hits)} published "
        f"advisory(ies): {'; '.join(hits)}",
        fix=f"Upgrade: {install.upgrade}",
        notes=tuple(notes + extra),
        affected=hits,
    )


def _not_clean_reason(verdict: ListVerdict) -> str:
    if verdict.incomplete_reason is not None:
        return verdict.incomplete_reason
    return "; ".join(f"could not check advisory {j.ghsa_id}: {j.unchecked_reason}" for j in verdict.unchecked)


def _could_not_check(reason: str, last_good_at: float | None, now: float, notes: list[str]) -> AdvisoryOutcome:
    """D5 and D12: WARN while the last good check is under 7 days old; FAIL at 7 days, or when there never was one."""
    fix = (
        f"Run `maxim doctor` where {FEED_HOST} is reachable, or turn the check off: "
        "`maxim config set doctor.advisory_check false`"
    )
    if last_good_at is not None and now - last_good_at < GOOD_CHECK_MAX_AGE_S:
        return AdvisoryOutcome(
            status="warn",
            message=f"could not check ({reason}); the last good check, {_age(now - last_good_at)} ago "
            f"({_utc(last_good_at)}), judged every advisory and found none affecting this install",
            fix=fix,
            notes=tuple(notes),
        )
    since = f"since {_utc(last_good_at)}" if last_good_at is not None else "ever"
    return AdvisoryOutcome(
        status="fail",
        message=f"could not check ({reason}); no successful advisory check {since}",
        fix=fix,
        notes=tuple(notes),
    )


def _judge_cached(
    cache: CacheRead, install: InstallVersions, now: float, notes: list[str], *, why: str | None
) -> AdvisoryOutcome:
    """The cached list as this run's answer (doctor within 24 h of the last fetch, or offline, rate limited or after
    a failed fetch; ``diagnose()`` always). An affected list is FAIL (offline included); a fresh good one is ok;
    anything else is D5 on the last good check. ``why`` says why there was no live fetch."""
    if cache.problem:
        notes = notes + [cache.problem]
    if cache.advisories is None:
        return _could_not_check(why or "no cached advisory list", None, now, notes)
    verdict = judge_list(cache.advisories, install.versions)
    when = f"from the cache fetched {_utc(cache.fetched_at)}" if cache.fetched_at is not None else "from the cache"
    if verdict.affected:
        return _affected_outcome(verdict, install, notes + [when + (f" ({why})" if why else "")])
    future = cache.fetched_at is not None and cache.fetched_at > now
    fresh = cache.fetched_at is not None and not future and now - cache.fetched_at < CACHE_TTL_S
    if fresh and is_good(cache, now, install):
        assert cache.fetched_at is not None
        return AdvisoryOutcome(
            status="ok",
            message=f"none published as of {_utc(cache.fetched_at)} affects this interpreter's install "
            f"({install.shown}); source: {FEED_HOST}",
            notes=tuple(notes + [when]),
        )
    reasons = [why] if why and not fresh else []
    if not verdict.clean:
        reasons.append(_not_clean_reason(verdict))
    if not cache.owner_verified:
        reasons.append("the cache's owner cannot be verified on this platform, so it is not a good check")
    if future:
        reasons.append("the cache's fetch time is in the future, so it is not a good check")
    if not reasons:
        reasons.append(why or "the cached list is out of date")
    return _could_not_check("; ".join(reasons), _last_good_at(cache, now, install), now, notes)


def _rate_limit_pending(cache: CacheRead, now: float) -> bool:
    until = cache.rate_limited_until
    return until is not None and now < until <= now + RATE_LIMIT_WAIT_CAP_S


def _with_note(outcome: AdvisoryOutcome, note: str | None) -> AdvisoryOutcome:
    if note is None:
        return outcome
    from dataclasses import replace

    return replace(outcome, notes=(*outcome.notes, note))


def _judge_live(
    advisories: list[dict[str, Any]], cache: CacheRead, install: InstallVersions, now: float, notes: list[str]
) -> AdvisoryOutcome:
    """A fetched list that met the floor: judged first, then cached (X3)."""
    verdict = judge_list(advisories, install.versions)
    # Y3: a clean verdict on one version read (metadata missing, only ``__version__`` judged) is no good check.
    last_good = now if verdict.clean and install.error is None else _last_good_at(cache, now, install)
    if verdict.affected:
        outcome = _affected_outcome(verdict, install, notes)
    elif not verdict.clean:  # X1/X4: an unreadable advisory is never ok, and this fetch is no good check
        outcome = _could_not_check(_not_clean_reason(verdict), last_good, now, notes)
    else:
        outcome = AdvisoryOutcome(
            status="ok",
            message=f"none published as of {_utc(now)} affects this interpreter's install ({install.shown}); "
            f"source: {FEED_HOST}",
            notes=tuple(notes),
        )
    written = _write_noted(fetched_at=now, advisories=advisories, rate_limited_until=None, last_good_at=last_good)
    return _with_note(outcome, written)


def _refresh(cache: CacheRead, install: InstallVersions, now: float, notes: list[str]) -> AdvisoryOutcome:
    """Doctor's fetch: a good result is cached; a failure judges the cache. Offline is never a fetch."""
    from maxim import _offline

    if _offline.is_offline():
        return _judge_cached(cache, install, now, notes, why="offline mode")
    if _rate_limit_pending(cache, now):
        assert cache.rate_limited_until is not None
        why = f"rate limited by {FEED_HOST} until {_utc(cache.rate_limited_until)}"
        return _judge_cached(cache, install, now, notes, why=why)
    try:
        advisories = fetch_feed(now)
    except _offline.OfflineRefusal:  # the latch engaged mid-check (A2, B2): judge the cache, never INFO
        return _judge_cached(cache, install, now, notes, why="offline mode")
    except FeedUnavailable as e:
        outcome = _judge_cached(cache, install, now, notes, why=e.reason)
        if e.rate_limited_until is None or cache.problem is not None:
            return outcome
        written = _write_noted(
            fetched_at=cache.fetched_at,
            advisories=cache.advisories,
            rate_limited_until=e.rate_limited_until,
            last_good_at=cache.last_good_at,
        )
        return _with_note(outcome, written)
    if len(advisories) < MIN_PUBLISHED_ADVISORIES:  # never cached; an affected entry in it still counts (X6)
        verdict = judge_list(advisories, install.versions)
        if verdict.affected:
            return _affected_outcome(verdict, install, notes)
        return _judge_cached(cache, install, now, notes, why=verdict.incomplete_reason or "feed incomplete")
    return _judge_live(advisories, cache, install, now, notes)


def _recently_fetched(cache: CacheRead, now: float) -> bool:
    """X9: doctor fetches at most once per 24 h, throttled by the cache's fetch time alone (Windows included)."""
    return cache.fetched_at is not None and 0.0 <= now - cache.fetched_at < CACHE_TTL_S


def _install_unreadable(install: InstallVersions, outcome: AdvisoryOutcome | None) -> AdvisoryOutcome:
    """Reading 2: FAIL "could not check the install", still naming what the readable version read hits."""
    message = f"could not check the install: {install.error}"
    fix = f"Reinstall: {install.upgrade}" if install.upgrade else None
    if outcome is not None and outcome.affected:
        message += f"; maxim.__version__ ({install.shown}) alone is affected by: {'; '.join(outcome.affected)}"
        fix = f"Upgrade: {install.upgrade}"
    notes = install.notes if outcome is None else outcome.notes
    return AdvisoryOutcome(
        status="fail", message=message, fix=fix, notes=notes, affected=outcome.affected if outcome else ()
    )


def judge(*, allow_fetch: bool, now: float | None = None) -> AdvisoryOutcome:
    """The check: doctor (``allow_fetch=True``) fetches when the cache is older than 24 h; otherwise, and for a
    library caller (``allow_fetch=False``), the cached list is judged."""
    from maxim.utils.optional_deps import OptionalDependencyError

    now = time.time() if now is None else now
    try:
        _version_module()
    except OptionalDependencyError as e:  # `pip install --no-deps` (D7); the hint is given once, as the fix (X8)
        return AdvisoryOutcome(
            status="fail", message=f"could not check the install: {e.import_name} is not installed", fix=e.fix_hint
        )
    install = read_install_versions()
    if install.error is not None and not install.versions:
        return _install_unreadable(install, None)
    notes = list(install.notes)
    cache = read_cache()
    if allow_fetch and not _recently_fetched(cache, now):
        outcome = _refresh(cache, install, now, notes)
    else:
        why = None if allow_fetch else "cache only: this caller never fetches; `maxim doctor` refreshes it"
        outcome = _judge_cached(cache, install, now, notes, why=why)
    return outcome if install.error is None else _install_unreadable(install, outcome)


# ─── the config switch ──────────────────────────────────────────────────────


def check_enabled() -> tuple[bool, str | None]:
    """``doctor.advisory_check`` (config-only, default on). An unreadable config means ON, and says so."""
    from maxim.exceptions import ConfigurationError
    from maxim.runtime.config_loader import get_config, resolve_setting

    try:
        value, _source = resolve_setting("doctor.advisory_check", config=get_config())
    except ConfigurationError as e:
        return True, f"config.json is unreadable ({redact_urls(str(e))[:160]}), so the check stays on"
    return bool(value), None


# ─── a run's start (D3): cache only, never a fetch ─────────────────────────

_run_start_read_done = False


def _run_start_message(now: float) -> str | None:
    enabled, _note = check_enabled()
    if not enabled:
        return None
    install = read_install_versions()
    cache = read_cache(_cache_path_no_create())
    if cache.advisories is not None and install.versions:
        verdict = judge_list(cache.advisories, install.versions)
        if verdict.affected:
            ids = ", ".join(f"{j.ghsa_id} ({j.severity})" for j in verdict.affected)
            return f"this install ({install.shown}) is affected by published security advisories: {ids}"
        if install.error is None and is_good(cache, now, install) and cache.fetched_at is not None:
            if now - cache.fetched_at < GOOD_CHECK_MAX_AGE_S:
                return None
    if install.error is not None:
        return f"could not check the install against published security advisories: {install.error}"
    return f"no successful security advisory check in {int(GOOD_CHECK_MAX_AGE_S // 86400)} days or ever"


def warn_at_run_start(log: logging.Logger | None = None) -> None:
    """Once per process, at a run-building CLI command's start: one WARNING when this install is affected, or when
    there has been no good check for 7 days or ever. Reads the cache only, never fetches, never creates the data
    home, and never stops a run."""
    global _run_start_read_done
    if _run_start_read_done:
        return
    _run_start_read_done = True
    out = log or logger
    try:
        message = _run_start_message(time.time())
    except Exception as e:  # a bad cache or config never stops a run (F2, G1): said, not swallowed
        message = f"security advisory check skipped at run start: {type(e).__name__}: {redact_urls(str(e))[:200]}"
    else:
        if message is None:
            return
        message += "; run `maxim doctor` for details and the upgrade command"
    # The JSONL file (MAXIM_LOG_FILE) keeps only ``event`` and ``data``, so the text rides in both.
    out.warning("%s", message, extra={"event": "advisory_check_run_start", "data": {"message": message}})


def _reset_run_start_for_tests() -> None:
    global _run_start_read_done
    _run_start_read_done = False


__all__ = [
    "MIN_PUBLISHED_ADVISORIES",
    "AdvisoryOutcome",
    "FeedUnavailable",
    "check_enabled",
    "entry_matches",
    "fetch_feed",
    "judge",
    "judge_list",
    "read_cache",
    "warn_at_run_start",
]
