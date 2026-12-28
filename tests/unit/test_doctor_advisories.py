"""`maxim doctor` checks published security advisories against this install (#1295 piece 1).

Spec: docs/plans/advisory_check_approach.md; design rounds: docs/plans/reviews/1295/design_round1.md. The network is
fully mocked: every fetch goes through an httpx MockTransport on the registered endpoint, and the network guard must
see no attempt. Advisory ids here are obvious placeholders (``GHSA-xxxx-0000-NNNN``).
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from packaging.version import Version

from maxim.doctor import advisories as adv
from maxim.utils import http
from tests import network_guard

# The real functions, taken at import (before the conftest autouse stub replaces them for each test).
REAL_FETCH = adv.fetch_feed
REAL_WARN = adv.warn_at_run_start
assert REAL_FETCH.__module__ == "maxim.doctor.advisories" and REAL_FETCH.__name__ == "fetch_feed"
assert REAL_WARN.__module__ == "maxim.doctor.advisories" and REAL_WARN.__name__ == "warn_at_run_start"

NOW = 1_800_000_000.0
DAY = 86400.0


def entry(n: int, *, state: str = "published", rng: Any = "<= 1.3.1", patched: Any = "1.3.2", **extra: Any) -> dict:
    vuln = {
        "package": {"ecosystem": "pip", "name": "pymaxim"},
        "vulnerable_version_range": rng,
        "patched_versions": patched,
        "vulnerable_functions": [],
    }
    return {
        "ghsa_id": f"GHSA-xxxx-0000-{n:04d}",
        "state": state,
        "severity": "medium",
        "published_at": "2026-12-01T00:00:00Z",
        "description": "placeholder text that must not be cached",
        "vulnerabilities": [vuln],
        **extra,
    }


def feed(n: int = 7, **kwargs: Any) -> list[dict]:
    return [entry(i, **kwargs) for i in range(1, n + 1)]


def install_of(*versions: str) -> adv.InstallVersions:
    return adv.InstallVersions(
        versions=tuple(Version(v) for v in versions),
        shown=", ".join(versions),
        upgrade="`pip install -U pymaxim`",
    )


_OTHER_CHECKS_PROBE = frozenset({"test_diagnose_never_fetches"})


@pytest.fixture(autouse=True)
def _no_network_attempt(request):
    """Every test here: the network guard sees nothing (the diagnose test checks its own, narrower, condition)."""
    before = len(network_guard.attempts)
    yield
    new = network_guard.attempts[before:]
    if request.node.originalname in _OTHER_CHECKS_PROBE:  # other doctor checks probe a (blocked) leader here
        assert not [a for a in new if "github" in a[1]], "an advisory test reached for api.github.com"
    else:
        assert new == [], "an advisory test reached for the network"


@pytest.fixture
def installed(monkeypatch):
    """Pin the install's version reads (default 1.3.6, clean against `<= 1.3.1`)."""

    def pin(*versions: str) -> None:
        monkeypatch.setattr(adv, "read_install_versions", lambda: install_of(*versions))

    pin("1.3.6")
    return pin


@pytest.fixture
def transport(monkeypatch):
    """The registered endpoint's client, replaced by a MockTransport serving ``pages`` (a list of responses)."""
    monkeypatch.setattr(adv, "fetch_feed", REAL_FETCH)
    adv._ensure_endpoint()
    state: dict[str, Any] = {"pages": [], "requests": []}

    def handler(request: httpx.Request) -> httpx.Response:
        state["requests"].append(request)
        page = int(request.url.params.get("page", "1"))
        pages = state["pages"]
        served = pages[page - 1] if page - 1 < len(pages) else httpx.Response(200, json=[])
        # A fresh, unread stream each time: the capped read streams the body (utils/http.py::_read_capped).
        return httpx.Response(served.status_code, headers=served.headers, stream=httpx.ByteStream(served.content))

    saved = http._registry._clients.get(adv.FEED_ENDPOINT)
    http._registry._clients[adv.FEED_ENDPOINT] = httpx.Client(
        transport=httpx.MockTransport(handler), base_url=adv.FEED_BASE_URL
    )
    yield state
    http._registry._clients.pop(adv.FEED_ENDPOINT, None)
    if saved is not None:
        http._registry._clients[adv.FEED_ENDPOINT] = saved


def write_cache(advisories: list[dict] | None, fetched_at: float | None, **kw: Any) -> Path:
    adv.write_cache(
        fetched_at=fetched_at,
        advisories=advisories,
        rate_limited_until=kw.get("rate_limited_until"),
        last_good_at=kw.get("last_good_at"),
    )
    return adv.cache_path()


def filtered(entries: list[dict]) -> list[dict]:
    return [adv._filter_entry(e) for e in entries]


# ─── the version rule: the note's table ────────────────────────────────────

TABLE = [
    # range, patched, installed, affected
    ("<= 1.3.4", "1.3.5", "1.3.4", True),
    ("<= 1.3.4", "1.3.5", "1.3.0", True),
    ("<= 1.3.4", "1.3.5", "1.3.4.post1", True),
    ("<= 1.3.4", "1.3.5", "1.3.5rc1", True),
    ("<= 1.3.4", "1.3.5", "1.3.5.dev0", True),
    ("<= 1.3.4", "1.3.5", "1.3.4+local.1", True),
    ("<= 1.3.4", "1.3.5", "1.3.5", False),
    ("<= 1.3.4", "1.3.5", "1.3.5.post1", False),
    ("<= 1.3.4", "1.3.5", "1.3.5+local.1", False),
    ("<= 1.3.4", "1.3.5", "1.3.6rc1", False),
    ("<= 1.3.9", "1.4", "1.4.0rc1", True),
    ("<= 1.3.4", "1.3.6", "1.3.5rc1", True),  # round 4 E3's gap case
    ("<= 1.3.4", "1.3.6", "1.3.5", True),  # the gap: below the first patched version
    ("<= 1.3.5", "1.3.5", "1.3.5", True),  # F1: the range lists it, P disagrees
    ("< 1.3.5", "1.3.4", "1.3.4", True),  # F1, the other direction
    (">= 1.2, <= 1.3.4", "1.3.5", "1.1", False),  # a lower bound holds the patched test back
    (">= 1.2, <= 1.3.4", "1.3.5", "1.2.0rc1", True),  # its release segment is in range
    ("> 1.2.0, <= 1.3.4", "1.3.5", "1.2.0", False),
    ("> 1.2.0, <= 1.3.4", "1.3.5", "1.2.0.post1", True),
    ("= 1.3.4", "1.3.5", "0.1", False),  # G2: `==` bounds from below in the patched test
    ("= 1.3.4", "1.3.5", "1.3.4", True),
    ("= 1.3.4", "1.3.5", "1.3.4.post1", True),
    ("<= 1.3.4", None, "1.3.4", True),  # no fixed release yet: the range alone
    ("<= 1.3.4", None, "1.3.5rc1", False),
    ("<= 1.3.4", "", "1.3.5.dev0", False),
    ("<= 1.3.4", "  1.3.5  ", "1.3.5rc1", True),
    # epochs: the release segment keeps the epoch (F4)
    ("<= 1.3.4", "1.3.5", "1!0.1", False),
    ("<= 1!1.3.4", "1!1.3.5", "1!1.3.4.post1", True),
    ("<= 1.3.4", "1!1.0", "1.3.9", True),  # an epoch on P: 1.3.9 is below it
    ("<= 1.3.4", "1!1.0", "1!1.0", False),
]


@pytest.mark.parametrize(("rng", "patched", "version", "affected"), TABLE)
def test_the_version_rule_table(rng, patched, version, affected) -> None:
    assert adv.entry_matches(rng, patched, Version(version)) is affected


@pytest.mark.parametrize(
    ("rng", "patched", "error"),
    [
        ("<= 1.3.4", ">= 1.3.5", ValueError),  # E1: a range-shaped patched value
        ("<= 1.3.4", "1.2.9, 1.3.5", ValueError),  # E1: a list
        ("<= 1.3.4", "1.3.5,", ValueError),
        ("<= 1.3.4", "not-a-version", ValueError),
        ("garbage", "1.3.5", ValueError),
        ("~= 1.3", "1.3.5", ValueError),
        ("", "1.3.5", ValueError),
        ("<= 1.3.4,", "1.3.5", ValueError),
        (1.3, "1.3.5", TypeError),  # G1: a non-string range
        (None, "1.3.5", TypeError),
        ("<= 1.3.4", ["1.3.5"], TypeError),  # G1: a non-string patched value
        ("<= 1.3.4", 135, TypeError),
        ("<= 1.3.4", {"v": "1.3.5"}, TypeError),
        ("<= 1.3.4", True, TypeError),
    ],
)
def test_an_unreadable_entry_raises_instead_of_reading_clean(rng, patched, error) -> None:
    # Installed above the range, so a range match cannot return before P is read.
    with pytest.raises(error):
        adv.entry_matches(rng, patched, Version("1.3.9"))


def test_a_version_over_4300_digits_is_could_not_check_not_a_crash() -> None:
    """F2: `Version()` raises a plain ValueError for a 4300+ digit number; it is per-advisory "could not check"."""
    huge = "9" * 5000
    judged = adv.judge_advisory(entry(1, rng=f"<= {huge}"), (Version("1.3.6"),))
    assert judged.affected is False and judged.unchecked_reason


def test_an_advisory_with_no_pymaxim_entry_is_could_not_check() -> None:
    other = entry(1)
    other["vulnerabilities"][0]["package"]["name"] = "someone-else"
    judged = adv.judge_advisory(other, (Version("1.0"),))
    assert not judged.affected and "no pip/pymaxim entry" in (judged.unchecked_reason or "")


def test_any_matching_entry_makes_the_advisory_affect_the_install() -> None:
    two = entry(1, rng="<= 0.9", patched="1.0")
    two["vulnerabilities"].append(dict(two["vulnerabilities"][0], vulnerable_version_range="<= 1.3.4"))
    assert adv.judge_advisory(two, (Version("1.3.2"),)).affected


def test_an_unreadable_entry_beside_a_matching_one_still_reads_affected() -> None:
    two = entry(1, rng="garbage")
    two["vulnerabilities"].append(dict(two["vulnerabilities"][0], vulnerable_version_range="<= 1.3.4"))
    assert adv.judge_advisory(two, (Version("1.3.2"),)).affected


def test_one_malformed_advisory_never_hides_the_others() -> None:
    """G1: a non-string value is per-advisory "could not check", and the next advisory is still judged."""
    items = feed(7, rng="<= 1.3.1")
    items[0] = entry(1, rng=5)
    items[1] = entry(2, rng="<= 1.3.4", patched="1.3.5")
    verdict = adv.judge_list(filtered(items), (Version("1.3.2"),))
    assert [j.ghsa_id for j in verdict.affected] == ["GHSA-xxxx-0000-0002"]
    assert [j.ghsa_id for j in verdict.unchecked] == ["GHSA-xxxx-0000-0001"]


def test_either_version_read_affected_is_affected() -> None:
    """D6: the module and the metadata disagree; the install is affected if either is."""
    verdict = adv.judge_list(filtered(feed(7, rng="<= 1.3.1")), (Version("1.3.6"), Version("1.3.1")))
    assert len(verdict.affected) == 7


def test_withdrawn_advisories_count_toward_the_floor_but_never_the_verdict() -> None:
    items = feed(6, rng="<= 1.3.1") + [entry(7, state="withdrawn", rng="<= 9.0", patched="9.1")]
    verdict = adv.judge_list(filtered(items), (Version("1.3.6"),))
    assert verdict.clean


# ─── the floor ──────────────────────────────────────────────────────────────


def test_the_floor_constant_is_at_or_below_the_recorded_live_count() -> None:
    """F3: pinned at or below the live count recorded in its docstring (7 on 2026-12-21), not at 7 forever."""
    assert 1 <= adv.MIN_PUBLISHED_ADVISORIES <= 7


def test_a_list_below_the_floor_is_feed_incomplete() -> None:
    verdict = adv.judge_list(filtered(feed(6)), (Version("1.3.6"),))
    assert not verdict.clean and "feed incomplete" in (verdict.incomplete_reason or "")


def test_a_live_feed_below_the_floor_is_never_ok_and_never_cached(transport, installed) -> None:
    transport["pages"] = [httpx.Response(200, json=feed(6))]
    outcome = adv.judge(allow_fetch=True, now=NOW)
    assert outcome.status == "fail" and "feed incomplete" in outcome.message
    assert not adv.cache_path().exists()


def test_the_floor_applies_to_a_cache_read(installed) -> None:
    write_cache(filtered(feed(6)), NOW - 60)
    outcome = adv.judge(allow_fetch=False, now=NOW)
    assert outcome.status == "fail" and "no successful advisory check ever" in outcome.message


# ─── the feed ───────────────────────────────────────────────────────────────


def test_the_endpoint_carries_no_credentials_and_a_generic_user_agent(transport) -> None:
    transport["pages"] = [httpx.Response(200, json=feed(7))]
    adv.fetch_feed(NOW)
    ep = http.get_endpoint(adv.FEED_ENDPOINT)
    assert ep.auth_provider is None and ep.address_policy == "public" and ep.internal is False
    (request,) = transport["requests"]
    assert "authorization" not in {k.lower() for k in request.headers}
    assert request.headers["user-agent"] == adv.USER_AGENT == "maxim-advisory-check"
    assert request.url.host == "api.github.com" and request.url.path == adv.FEED_PATH
    assert dict(request.url.params) == {"per_page": "30", "page": "1"}


def test_only_the_filtered_fields_are_kept(transport) -> None:
    transport["pages"] = [httpx.Response(200, json=feed(7))]
    got = adv.fetch_feed(NOW)
    assert set(got[0]) == {"ghsa_id", "state", "severity", "published_at", "vulnerabilities"}
    assert set(got[0]["vulnerabilities"][0]) == {"package", "vulnerable_version_range", "patched_versions"}


@pytest.mark.parametrize("state", ["draft", "triage", "closed", None, 3])
def test_a_response_with_a_non_published_entry_is_refused_whole(transport, installed, state) -> None:
    items = feed(8)
    items[3]["state"] = state
    items[3]["ghsa_id"] = "GHSA-xxxx-dra0-0004"
    transport["pages"] = [httpx.Response(200, json=items)]
    with pytest.raises(adv.FeedUnavailable, match="not published or withdrawn"):
        adv.fetch_feed(NOW)
    outcome = adv.judge(allow_fetch=True, now=NOW)
    assert outcome.status == "fail"
    assert "dra0" not in outcome.message + str(outcome.notes), "a draft id was shown"
    assert not adv.cache_path().exists(), "something from a refused response was cached"


def test_a_rate_limited_403_is_rate_limited_and_capped_at_an_hour(transport) -> None:
    far = str(int(time.time()) + 10 * 3600)
    transport["pages"] = [
        httpx.Response(403, headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": far}, json={})
    ]
    now = time.time()
    with pytest.raises(adv.FeedUnavailable) as exc:
        adv.fetch_feed(now)
    assert "rate limited" in exc.value.reason
    assert exc.value.rate_limited_until is not None and exc.value.rate_limited_until <= now + 3600


def test_another_403_is_named_not_rate_limited(transport) -> None:
    transport["pages"] = [httpx.Response(403, headers={"x-ratelimit-remaining": "42"}, json={})]
    with pytest.raises(adv.FeedUnavailable) as exc:
        adv.fetch_feed(NOW)
    assert exc.value.reason == "HTTP 403 from api.github.com" and exc.value.rate_limited_until is None


def test_a_429_is_rate_limited(transport) -> None:
    transport["pages"] = [httpx.Response(429, headers={"retry-after": "120"}, json={})]
    now = time.time()
    with pytest.raises(adv.FeedUnavailable) as exc:
        adv.fetch_feed(now)
    assert "rate limited" in exc.value.reason
    assert now + 100 < (exc.value.rate_limited_until or 0) <= now + 3600


def test_doctor_does_not_refetch_before_the_rate_limit_lifts(transport, installed) -> None:
    transport["pages"] = [httpx.Response(429, headers={"retry-after": "600"}, json={})]
    now = time.time()
    first = adv.judge(allow_fetch=True, now=now)
    second = adv.judge(allow_fetch=True, now=now + 60)
    assert len(transport["requests"]) == 1
    assert first.status == second.status == "fail" and "rate limited" in second.message


def test_a_planted_far_future_rate_limit_never_blocks_a_refresh(transport, installed) -> None:
    write_cache(None, None, rate_limited_until=NOW + 30 * DAY)
    transport["pages"] = [httpx.Response(200, json=feed(7))]
    assert adv.judge(allow_fetch=True, now=NOW).status == "ok"
    assert len(transport["requests"]) == 1


@pytest.mark.parametrize("status", [301, 302, 404])
def test_a_moved_or_missing_repo_names_the_status(transport, installed, status) -> None:
    transport["pages"] = [httpx.Response(status, headers={"location": "https://example.invalid/x"}, json=[])]
    with pytest.raises(adv.FeedUnavailable, match=f"HTTP {status}"):
        adv.fetch_feed(NOW)
    assert len(transport["requests"]) == 1, "a redirect was followed"


def test_pagination_requests_the_next_page_of_the_same_endpoint(transport) -> None:
    full = [entry(i) for i in range(1, 31)]
    rest = [entry(i) for i in range(31, 36)]
    transport["pages"] = [httpx.Response(200, json=full), httpx.Response(200, json=rest)]
    assert len(adv.fetch_feed(NOW)) == 35
    assert [r.url.params["page"] for r in transport["requests"]] == ["1", "2"]


def test_a_link_next_header_follows_on_the_registered_endpoint_only(transport) -> None:
    transport["pages"] = [
        httpx.Response(200, json=feed(3), headers={"link": '<https://evil.invalid/list?page=2>; rel="next"'}),
        httpx.Response(200, json=[entry(4)]),
    ]
    assert len(adv.fetch_feed(NOW)) == 4
    assert all(r.url.host == "api.github.com" for r in transport["requests"])


def test_more_than_ten_pages_is_could_not_check(transport) -> None:
    transport["pages"] = [httpx.Response(200, json=[entry(i) for i in range(30)]) for _ in range(11)]
    with pytest.raises(adv.FeedUnavailable, match="longer than 10 pages"):
        adv.fetch_feed(NOW)
    assert len(transport["requests"]) == 10


def test_a_page_over_the_size_cap_is_could_not_check(transport) -> None:
    body = json.dumps([dict(entry(1), description="x" * (adv.MAX_PAGE_BYTES + 10))]).encode()
    transport["pages"] = [httpx.Response(200, content=body)]
    with pytest.raises(adv.FeedUnavailable, match="over"):
        adv.fetch_feed(NOW)


@pytest.mark.parametrize("payload", [{"message": "x"}, "text", [1, 2], [{"state": "published"}]])
def test_a_shape_error_refuses_the_whole_result(transport, payload) -> None:
    transport["pages"] = [httpx.Response(200, json=payload)]
    with pytest.raises(adv.FeedUnavailable):
        adv.fetch_feed(NOW)


# ─── the judgment, the cache and D5 / D12 ───────────────────────────────────


def test_a_clean_live_feed_is_ok_and_cached(transport, installed) -> None:
    transport["pages"] = [httpx.Response(200, json=feed(7))]
    outcome = adv.judge(allow_fetch=True, now=NOW)
    assert outcome.status == "ok" and "affects this interpreter's install (1.3.6)" in outcome.message
    cached = json.loads(adv.cache_path().read_text())
    assert cached["_format_version"] == "1.0" and cached["fetched_at"] == NOW and len(cached["advisories"]) == 7
    assert "description" not in json.dumps(cached)


def test_a_fresh_good_cache_is_used_without_a_fetch(transport, installed) -> None:
    write_cache(filtered(feed(7)), NOW - 3600)
    assert adv.judge(allow_fetch=True, now=NOW).status == "ok"
    assert transport["requests"] == []


def test_an_affected_install_is_fail_with_the_upgrade_command(transport, installed) -> None:
    installed("1.3.1")
    transport["pages"] = [httpx.Response(200, json=feed(7, patched=None))]
    outcome = adv.judge(allow_fetch=True, now=NOW)
    assert outcome.status == "fail" and "GHSA-xxxx-0000-0001 (medium, no fixed release yet)" in outcome.message
    assert outcome.fix == "Upgrade: `pip install -U pymaxim`"


def test_never_checked_is_fail(installed) -> None:
    """D12: no good check at all is FAIL from the first doctor run (the conftest stub's fetch fails)."""
    outcome = adv.judge(allow_fetch=True, now=NOW)
    assert outcome.status == "fail" and "no successful advisory check ever" in outcome.message


@pytest.mark.parametrize(("age", "status"), [(7 * DAY - 60, "warn"), (7 * DAY, "fail"), (7 * DAY + 60, "fail")])
def test_could_not_check_is_warn_under_seven_days_then_fail(installed, age, status) -> None:
    """D5 at its boundary: the fetch fails (conftest stub), the last good check is ``age`` old."""
    write_cache(filtered(feed(7)), NOW - age)
    outcome = adv.judge(allow_fetch=True, now=NOW)
    assert outcome.status == status
    if status == "fail":
        assert "no successful advisory check since" in outcome.message


def _one_unreadable(entries: list[dict]) -> list[dict]:
    entries[2]["vulnerabilities"][0]["vulnerable_version_range"] = "not a range"
    return entries


def test_a_live_feed_with_an_unreadable_advisory_is_never_ok(transport, installed) -> None:
    """X1/X4: a fetch that could not judge every advisory is no good check: "could not check", never ok, and no row
    claims it found none affecting the install."""
    transport["pages"] = [httpx.Response(200, json=_one_unreadable(feed(7)))]
    outcome = adv.judge(allow_fetch=True, now=NOW)
    assert outcome.status == "fail" and "could not check advisory GHSA-xxxx-0000-0003" in outcome.message
    assert "found none affecting" not in outcome.message and "none published" not in outcome.message
    assert json.loads(adv.cache_path().read_text())["last_good_at"] is None


@pytest.mark.parametrize(("age", "status"), [(DAY * 2, "warn"), (8 * DAY, "fail")])
def test_an_unreadable_advisory_ages_into_d5s_fail(installed, age, status) -> None:
    """X1: a cached list holding an unreadable advisory ages from the last GOOD check, not from its own fetch."""
    write_cache(filtered(_one_unreadable(feed(7))), NOW - 3600, last_good_at=NOW - age)
    outcome = adv.judge(allow_fetch=False, now=NOW)
    assert outcome.status == status and "could not check advisory GHSA-xxxx-0000-0003" in outcome.message
    write_cache(filtered(_one_unreadable(feed(7))), NOW - 3600)  # never a good check
    assert adv.judge(allow_fetch=False, now=NOW).status == "fail"


def test_a_clean_fetch_records_the_good_check_for_d5(transport, installed) -> None:
    transport["pages"] = [httpx.Response(200, json=feed(7))]
    adv.judge(allow_fetch=True, now=NOW)
    assert json.loads(adv.cache_path().read_text())["last_good_at"] == NOW


def test_a_recorded_good_check_after_its_own_fetch_is_never_trusted(installed) -> None:
    """Delta round 2 Y1: a ``last_good_at`` later than the fetch it rides on (planted, or a clock set back) is no good
    check, so an unclean list still ages into D5's FAIL instead of reading WARN forever."""
    write_cache(filtered(_one_unreadable(feed(7))), NOW - 8 * DAY, last_good_at=NOW - 60)
    assert adv.judge(allow_fetch=False, now=NOW).status == "fail"


def test_a_clean_fetch_on_one_version_read_records_no_good_check(transport, monkeypatch) -> None:
    """Delta round 2 Y3: with the metadata missing only ``maxim.__version__`` is judged, so a clean list proves
    nothing about the install and the fetch is no good check for D5."""
    partial = adv.InstallVersions(versions=(Version("1.3.6"),), shown="1.3.6", upgrade="u", error="metadata is missing")
    monkeypatch.setattr(adv, "read_install_versions", lambda: partial)
    transport["pages"] = [httpx.Response(200, json=feed(7))]
    adv.judge(allow_fetch=True, now=NOW)
    assert json.loads(adv.cache_path().read_text())["last_good_at"] is None
    assert adv._last_good_at(adv.read_cache(), NOW, partial) is None


def _read_only_util() -> Path:
    util = adv.cache_path().parent
    util.mkdir(parents=True, exist_ok=True)
    util.chmod(0o500)
    return util


@pytest.mark.skipif(not hasattr(os, "getuid") or os.getuid() == 0, reason="root writes a read-only directory")
@pytest.mark.parametrize("version", ["1.3.6", "1.3.1"])
def test_a_failed_cache_write_is_a_note_never_the_verdict(transport, installed, version) -> None:
    """X3: the list is judged before the write; a read-only util/ adds a note and keeps the ids and the upgrade."""
    installed(version)
    transport["pages"] = [httpx.Response(200, json=feed(7))]
    util = _read_only_util()
    try:
        outcome = adv.judge(allow_fetch=True, now=NOW)
    finally:
        util.chmod(0o700)
    assert any("could not be written" in n for n in outcome.notes), outcome
    if version == "1.3.6":
        assert outcome.status == "ok"
    else:
        assert outcome.status == "fail" and "GHSA-xxxx-0000-0001" in outcome.message
        assert outcome.fix == "Upgrade: `pip install -U pymaxim`"


@pytest.mark.skipif(not hasattr(os, "getuid") or os.getuid() == 0, reason="root writes a read-only directory")
def test_a_failed_rate_limit_write_is_a_note(transport, installed) -> None:
    installed("1.3.1")
    write_cache(filtered(feed(7)), NOW - 2 * DAY)
    transport["pages"] = [httpx.Response(429, headers={"retry-after": "60"}, json={})]
    util = _read_only_util()
    try:
        outcome = adv.judge(allow_fetch=True, now=NOW)
    finally:
        util.chmod(0o700)
    assert outcome.status == "fail" and "GHSA-xxxx-0000-0001" in outcome.message
    assert any("could not be written" in n for n in outcome.notes), outcome


def test_below_the_floor_but_affected_is_fail(transport, installed) -> None:
    """X6: a live list under the floor is never cached and never ok, but an advisory in it that hits is FAIL."""
    installed("1.3.1")
    transport["pages"] = [httpx.Response(200, json=feed(3))]
    outcome = adv.judge(allow_fetch=True, now=NOW)
    assert outcome.status == "fail" and "GHSA-xxxx-0000-0001" in outcome.message
    assert not adv.cache_path().exists()


@pytest.mark.parametrize("value", [1e12, -1.0, float("nan"), float("inf"), True, "1800000000"])
def test_cache_timestamps_are_bounded(value) -> None:
    """X7: an out-of-range or non-number timestamp reads as absent, and showing one never raises."""
    assert adv._number(value) is None
    assert adv._number(NOW) == NOW
    assert "unreadable time" in adv._utc(1e20)


def test_a_future_fetch_time_is_expired_and_no_good_check(transport, installed) -> None:
    """B6: a planted future ``fetched_at`` neither stays fresh nor counts as a good check."""
    write_cache(filtered(feed(7)), NOW + 3600)
    assert adv.judge(allow_fetch=False, now=NOW).status == "fail"
    transport["pages"] = [httpx.Response(500, json={})]
    adv.judge(allow_fetch=True, now=NOW)
    assert len(transport["requests"]) == 1, "a future fetch time was read as fresh"


def test_a_cache_owned_by_another_user_is_ignored(installed, monkeypatch) -> None:
    write_cache(filtered(feed(7)), NOW - 60)
    monkeypatch.setattr(adv, "_current_uid", lambda: os.getuid() + 1)
    read = adv.read_cache()
    assert read.advisories is None and "another user" in (read.problem or "")
    assert adv.judge(allow_fetch=False, now=NOW).status == "fail"


def test_a_symlinked_cache_is_refused(installed, tmp_path) -> None:
    target = tmp_path / "planted.json"
    target.write_text(json.dumps({"_format_version": "1.0", "fetched_at": NOW, "advisories": filtered(feed(7))}))
    path = adv.cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target)
    read = adv.read_cache()
    assert read.advisories is None and read.problem
    assert adv.judge(allow_fetch=False, now=NOW).status == "fail"


def test_windows_a_clean_cache_is_never_a_good_check_but_an_affected_one_fails(installed, monkeypatch) -> None:
    """D13: no getuid, so the owner cannot be verified: a clean cache is never ok (WARN, aged by D5), an affected one
    is FAIL."""
    monkeypatch.setattr(adv, "_current_uid", lambda: None)
    write_cache(filtered(feed(7)), NOW - 60)
    outcome = adv.judge(allow_fetch=False, now=NOW)
    assert outcome.status == "warn" and "owner cannot be verified" in outcome.message
    write_cache(filtered(feed(7)), NOW - 8 * DAY)
    assert adv.judge(allow_fetch=False, now=NOW).status == "fail"
    installed("1.3.0")
    assert "affected" in adv.judge(allow_fetch=False, now=NOW).message


def test_windows_doctor_still_fetches_at_most_once_per_day(transport, installed, monkeypatch) -> None:
    """X9: the throttle reads ``fetched_at`` alone, so an unverifiable owner never turns doctor into a fetch per run,
    and the clean cache it judges instead is still not a good check (WARN, not ok)."""
    monkeypatch.setattr(adv, "_current_uid", lambda: None)
    write_cache(filtered(feed(7)), NOW - 3600)
    outcome = adv.judge(allow_fetch=True, now=NOW)
    assert transport["requests"] == [] and outcome.status == "warn"
    write_cache(filtered(feed(7)), NOW - 2 * DAY)
    transport["pages"] = [httpx.Response(200, json=feed(7))]
    assert adv.judge(allow_fetch=True, now=NOW).status == "ok" and len(transport["requests"]) == 1


def test_a_malformed_cache_is_ignored_not_raised(installed) -> None:
    path = adv.cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    for text in ("{", "[]", json.dumps({"advisories": "x", "fetched_at": NOW})):
        path.write_text(text)
        assert adv.read_cache().advisories is None
        assert adv.judge(allow_fetch=False, now=NOW).status == "fail"


def test_packaging_missing_is_could_not_check_the_install(monkeypatch) -> None:
    from maxim.utils.optional_deps import OptionalDependencyError

    from maxim.utils import optional_deps

    def missing(name, **_kw):
        raise OptionalDependencyError(name, feature="the security advisory check")

    monkeypatch.setattr(optional_deps, "require_optional_dependency", missing)
    outcome = adv.judge(allow_fetch=False, now=NOW)
    assert outcome.status == "fail" and "could not check the install" in outcome.message
    # X8: the hint names the distribution, once.
    assert outcome.fix == "Fix: pip install packaging"
    assert f"{outcome.message} {outcome.fix}".count("pip install") == 1


def test_missing_metadata_still_judges_maxim_version_and_names_what_it_hits(monkeypatch) -> None:
    """Reading 2: metadata missing but ``maxim.__version__`` parses: that read is judged, an advisory it hits is
    named with the upgrade command, and the row stays FAIL "could not check the install"."""
    install = adv.InstallVersions(
        versions=(Version("1.3.1"),), shown="1.3.1", upgrade="`pip install -U pymaxim`", error="metadata is missing"
    )
    monkeypatch.setattr(adv, "read_install_versions", lambda: install)
    write_cache(filtered(feed(7)), NOW - 60)
    outcome = adv.judge(allow_fetch=False, now=NOW)
    assert outcome.status == "fail" and "could not check the install: metadata is missing" in outcome.message
    assert "GHSA-xxxx-0000-0001" in outcome.message and outcome.fix == "Upgrade: `pip install -U pymaxim`"
    clean = adv.InstallVersions(versions=(Version("1.3.6"),), shown="1.3.6", upgrade="u", error="metadata is missing")
    monkeypatch.setattr(adv, "read_install_versions", lambda: clean)
    outcome = adv.judge(allow_fetch=False, now=NOW)
    assert outcome.status == "fail" and "GHSA" not in outcome.message
    assert "could not check the install" in outcome.message


def test_an_unreadable_install_version_is_could_not_check(monkeypatch) -> None:
    monkeypatch.setattr(adv, "read_install_versions", lambda: adv.InstallVersions(error="metadata is missing"))
    outcome = adv.judge(allow_fetch=False, now=NOW)
    assert outcome.status == "fail" and "could not check the install: metadata is missing" in outcome.message


def test_this_interpreters_versions_read_without_a_subprocess(monkeypatch) -> None:
    import subprocess

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("the advisory check ran a subprocess"))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("the advisory check ran a subprocess"))
    got = adv.read_install_versions()
    assert got.upgrade
    if got.error is None:
        assert len(got.versions) == 2  # maxim.__version__ and the package metadata (D6)


# ─── offline ────────────────────────────────────────────────────────────────


def _affected_stale_cache() -> None:
    """Two days old (past the 24 h refresh), so the check tries to fetch; ``check_advisories`` judges at time.time()."""
    write_cache(filtered(feed(7, rng="<= 1.3.4", patched="1.3.5")), time.time() - 2 * DAY)


def test_offline_with_an_affected_cache_stays_fail(installed) -> None:
    from maxim import _offline
    from maxim.doctor import checks

    installed("1.3.1")
    _affected_stale_cache()
    _offline.engage("test")
    row = checks.check_advisories(allow_fetch=True)
    assert row.status == "fail" and "affected" in row.message


def test_the_latch_engaging_mid_check_keeps_an_affected_cache_fail(installed, monkeypatch) -> None:
    """A2/B2: the latch engages while the check fetches; the refusal is booked on this thread, which is what makes the
    offline wrapper turn a non-ok row into INFO. The check is exempt from it by name and stays FAIL."""
    from maxim import _offline
    from maxim.doctor import checks

    installed("1.3.1")
    _affected_stale_cache()

    def engages_mid_fetch(now: float) -> list:
        _offline.engage("test")
        _offline.refuse("utils.http request", "https://api.github.com/...")

    monkeypatch.setattr(adv, "fetch_feed", engages_mid_fetch)
    row = checks.check_advisories(allow_fetch=True)
    assert row.status == "fail" and "affected" in row.message, row
    assert getattr(checks.check_advisories, checks.OFFLINE_EXEMPT_ATTR, False)


# ─── the doctor row, config and callers ─────────────────────────────────────


def test_config_off_is_an_info_row(monkeypatch) -> None:
    from maxim.doctor import checks
    from maxim.runtime import config_loader as cl

    monkeypatch.setattr(cl, "get_config", lambda: cl.MaximConfig(doctor=cl.DoctorConfigSection(advisory_check=False)))
    monkeypatch.setattr(adv, "judge", lambda **k: pytest.fail("a disabled check judged"))
    row = checks.check_advisories(allow_fetch=True)
    # the exact text, so the host it names is asserted by equality, never by a substring test on a string
    assert row.status == "info" and row.message == (
        f"advisory check off (it contacts {adv.FEED_HOST}; `maxim config set doctor.advisory_check true` turns it on)"
    )


def test_an_unreadable_config_leaves_the_check_on_and_says_so(monkeypatch, installed) -> None:
    from maxim.doctor import checks
    from maxim.exceptions import ConfigurationError
    from maxim.runtime import config_loader as cl

    def broken():
        raise ConfigurationError("config.json: bad")

    monkeypatch.setattr(cl, "get_config", broken)
    row = checks.check_advisories(allow_fetch=True)
    assert row.status == "fail" and "config.json is unreadable" in row.message


def test_the_config_key_is_config_only_and_on_by_default() -> None:
    from maxim.runtime import config_loader as cl

    assert "doctor.advisory_check" in cl.SETTABLE_FIELDS and "doctor.advisory_check" not in cl._FIELD_TO_ENV
    assert cl.resolve_setting("doctor.advisory_check", config=cl.MaximConfig()) == (True, "default")


def test_an_unexpected_error_is_a_fail_row(monkeypatch) -> None:
    from maxim.doctor import checks

    monkeypatch.setattr(adv, "judge", lambda **k: (_ for _ in ()).throw(RuntimeError("boom")))
    row = checks.check_advisories(allow_fetch=True)
    assert row.status == "fail" and "RuntimeError" in row.message and row.retry_id == "advisories"


def test_allow_fetch_is_required_keyword_only() -> None:
    from maxim.doctor import checks
    from maxim.doctor.platform_detect import detect_platform

    with pytest.raises(TypeError):
        checks.run_all_checks(detect_platform(), role="solo")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        checks.check_advisories(True)  # type: ignore[misc]


def test_the_row_is_in_the_always_on_environment_section_in_peer_mode(monkeypatch) -> None:
    from maxim.doctor import checks
    from maxim.doctor.platform_detect import detect_platform

    seen = []
    monkeypatch.setattr(
        checks,
        "check_advisories",
        lambda *, allow_fetch: seen.append(allow_fetch)
        or checks.CheckResult(name="Security advisories", status="ok", message="x"),
    )
    stub = checks.CheckResult(name="stubbed probe", status="info", message="stubbed")
    for probe in (
        "check_peer_url_reachable",
        "check_peer_key_set",
        "check_peer_auth",
        "check_loopback_lane_auth",
        "check_remote_reachability",
        "check_peer_vs_local_conflict",
        "check_peer_model",
        "check_peer_latency",
    ):  # R8: the leader probes stay out of this test (no DNS)
        monkeypatch.setattr(checks, probe, lambda *a, _s=stub, **k: _s)
    monkeypatch.setattr(checks, "check_robot_reachable", lambda *a, **k: [])
    sections = dict(
        checks.run_all_checks(detect_platform(), role="peer", peer_url="http://leader.test:8100/v1", allow_fetch=False)
    )
    assert "Security advisories" in [r.name for r in sections["Environment"]] and seen == [False]


def test_diagnose_never_fetches(monkeypatch) -> None:
    """D10: ``maxim.diagnose()`` passes ``allow_fetch=False``; the real fetch is in place and is never reached."""
    import maxim

    calls = []
    monkeypatch.setattr(adv, "fetch_feed", lambda now: calls.append(now) or REAL_FETCH(now))
    before = len(network_guard.attempts)
    report = maxim.diagnose()
    assert calls == [], "diagnose() fetched the advisory feed"
    assert not [a for a in network_guard.attempts[before:] if "github" in a[1]]
    (row,) = [c for c in report.all_checks if c.name == "Security advisories"]
    assert row.status == "fail" and "this caller never fetches" in row.message


def test_doctor_and_its_retry_loop_pass_allow_fetch_true(monkeypatch, capsys) -> None:
    from maxim.doctor import checks
    from maxim.doctor import cli as doctor_cli

    seen = []
    monkeypatch.setattr(doctor_cli, "run_all_checks", lambda info, **k: seen.append(k["allow_fetch"]) or [])
    doctor_cli.run_doctor_subcommand(["--json"])
    assert seen == [True]
    retried = []
    monkeypatch.setattr(checks, "check_advisories", lambda *, allow_fetch: retried.append(allow_fetch))
    row = checks.CheckResult(name="Security advisories", status="fail", message="x", retry_id="advisories")
    monkeypatch.setattr("builtins.input", lambda *a: "q")
    doctor_cli._retry_loop([("Environment", [row])], None)  # type: ignore[arg-type]
    capsys.readouterr()
    assert retried == [True]


# ─── a run's start ──────────────────────────────────────────────────────────


@pytest.fixture
def run_start(monkeypatch, installed):
    monkeypatch.setattr(adv, "warn_at_run_start", REAL_WARN)
    fetched = []
    monkeypatch.setattr(adv, "fetch_feed", lambda now: fetched.append(now) or [])
    adv._reset_run_start_for_tests()
    return fetched


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and r.name == adv.logger.name]


def test_run_start_warns_once_when_affected_and_never_fetches(run_start, installed, caplog) -> None:
    installed("1.3.1")
    write_cache(filtered(feed(7)), time.time() - 60)
    with caplog.at_level(logging.WARNING, logger=adv.logger.name):
        adv.warn_at_run_start()
        adv.warn_at_run_start()
    (message,) = _warnings(caplog)
    assert "affected" in message and "maxim doctor" in message
    assert run_start == []


def test_run_start_is_silent_on_a_clean_verified_cache_under_seven_days(run_start, caplog) -> None:
    write_cache(filtered(feed(7)), time.time() - 3 * DAY)
    with caplog.at_level(logging.WARNING, logger=adv.logger.name):
        adv.warn_at_run_start()
    assert _warnings(caplog) == [] and run_start == []


@pytest.mark.parametrize("age", [None, 8 * DAY])
def test_run_start_warns_with_no_good_check_for_seven_days_or_ever(run_start, caplog, age) -> None:
    if age is not None:
        write_cache(filtered(feed(7)), time.time() - age)
    with caplog.at_level(logging.WARNING, logger=adv.logger.name):
        adv.warn_at_run_start()
    (message,) = _warnings(caplog)
    assert "no successful security advisory check" in message and run_start == []


def test_run_start_never_stops_a_run_on_a_bad_cache(run_start, caplog, monkeypatch) -> None:
    path = adv.cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    bad = filtered(feed(7))
    bad[0]["vulnerabilities"][0]["vulnerable_version_range"] = {"not": "a string"}
    bad[1]["vulnerabilities"][0]["patched_versions"] = "9" * 5000
    write_cache(bad, time.time() - 60)
    with caplog.at_level(logging.WARNING, logger=adv.logger.name):
        adv.warn_at_run_start()
    assert len(_warnings(caplog)) == 1
    adv._reset_run_start_for_tests()
    monkeypatch.setattr(adv, "read_cache", lambda *a: (_ for _ in ()).throw(RuntimeError("disk on fire")))
    adv.warn_at_run_start()  # does not raise


@pytest.fixture
def seam_reads(monkeypatch):
    """Count the run-start reads at the CLI seams (the read itself is stubbed)."""
    calls: list[int] = []
    monkeypatch.setattr(adv, "warn_at_run_start", lambda log=None: calls.append(1))
    return calls


@pytest.mark.parametrize(
    ("argv", "reads"),
    [
        ([], True),  # the menu
        (["--sim", "goal", "--interactive", "false"], True),
        (["--mode", "agentic"], True),
        (["--audit-architecture"], False),
        (["--generate-simulation", "a scenario"], False),
        (["--list-models"], False),
        (["--clear-memory"], False),
    ],
)
def test_the_parsed_launch_seam_reads_on_a_run_only(seam_reads, argv, reads) -> None:
    """R1: the read is at ``_parsed_launch`` (the parsed seam), skipping the one-shot actions that build no agent."""
    from maxim import cli

    _args, stop = cli._parsed_launch(list(argv))
    assert stop is None
    assert seam_reads == ([1] if reads else [])


def test_embody_reads_and_its_dry_run_does_not(seam_reads, monkeypatch) -> None:
    from maxim import cli, cli_device

    monkeypatch.setattr(cli, "_adopt_launch_plan", lambda args, plan: None)
    monkeypatch.setattr(cli_device, "plan_embody", lambda argv: 0 if "--dry-run" in argv else object())
    assert cli._parsed_launch(["embody", "rosie", "--dry-run"]) == (None, 0)
    assert seam_reads == []
    _args, stop = cli._parsed_launch(["embody", "rosie"])
    assert stop is None and seam_reads == [1]


def test_serve_and_roy_run_read_and_other_subcommands_do_not(seam_reads, monkeypatch) -> None:
    import maxim.console
    import maxim.roy
    from maxim import cli

    monkeypatch.setattr(maxim.console, "run_serve_subcommand", lambda argv: 0)
    monkeypatch.setattr(maxim.roy, "run_roy_subcommand", lambda argv: 0)
    assert cli._dispatch_tool_cli(["serve"]) == 0 and seam_reads == [1]
    assert cli._dispatch_tool_cli(["roy", "run", "x.yaml"]) == 0 and seam_reads == [1, 1]
    assert cli._dispatch_tool_cli(["roy", "diff", "a", "b"]) == 0 and seam_reads == [1, 1]


def test_cli_main_never_reads_before_the_seam(seam_reads, monkeypatch) -> None:
    """The read left ``cli.main``: an argv that never reaches a seam (doctor, config, --help) reads nothing."""
    from maxim import cli

    monkeypatch.setattr(cli, "_main_guarded", lambda argv=None: 0)
    for argv in (["--sim", "x"], ["doctor"], ["config", "list"], ["--help"]):
        cli.main(argv)
    assert seam_reads == []


def test_the_run_start_warning_reaches_maxim_log_file(monkeypatch, tmp_path) -> None:
    """R1: the read runs after ``configure_logging``, so its WARNING lands in the JSONL file."""
    from maxim import cli, cli_utils

    log_file = tmp_path / "run.jsonl"
    monkeypatch.setenv("MAXIM_LOG_FILE", str(log_file))
    monkeypatch.setattr(adv, "warn_at_run_start", REAL_WARN)
    adv._reset_run_start_for_tests()
    monkeypatch.setattr(cli, "_detect_role_or_warn", lambda argv: None)
    monkeypatch.setattr(cli_utils, "configure_cloud_solo_auto_detect", lambda log: None)
    monkeypatch.setattr(cli, "_early_leader_boot", lambda: 7)  # stop right after the seam
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    try:
        assert cli._main_impl(["--sim", "goal", "--interactive", "false"]) == 7
        for handler in root.handlers:
            handler.flush()
    finally:
        for handler in [h for h in root.handlers if h not in handlers]:
            root.removeHandler(handler)
            handler.close()
        root.setLevel(level)
    records = [json.loads(line) for line in log_file.read_text().splitlines() if line.strip()]
    assert any("no successful security advisory check" in json.dumps(r) for r in records), records


def test_run_start_never_counts_an_unverified_owner_or_a_future_fetch_as_good(run_start, caplog, monkeypatch) -> None:
    """X5: a clean, fresh cache whose owner cannot be verified (Windows), or whose fetch time is in the future, is
    the no-good-check WARNING at a run's start, never silence."""
    monkeypatch.setattr(adv, "_current_uid", lambda: None)
    write_cache(filtered(feed(7)), time.time() - 60)
    with caplog.at_level(logging.WARNING, logger=adv.logger.name):
        adv.warn_at_run_start()
    assert ["no successful security advisory check" in m for m in _warnings(caplog)] == [True]
    caplog.clear()
    monkeypatch.undo()
    monkeypatch.setattr(adv, "warn_at_run_start", REAL_WARN)
    adv._reset_run_start_for_tests()
    write_cache(filtered(feed(7)), time.time() + DAY)
    with caplog.at_level(logging.WARNING, logger=adv.logger.name):
        adv.warn_at_run_start()
    assert ["no successful security advisory check" in m for m in _warnings(caplog)] == [True]


def _fifo_cache() -> Path:
    path = adv.cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    os.mkfifo(path)
    return path


def _finishes(fn: Any, fifo: Path) -> Any:
    """Run ``fn`` in a thread; a blocked FIFO open fails the test instead of hanging it (then a writer frees it)."""
    import threading

    box: dict[str, Any] = {}
    worker = threading.Thread(target=lambda: box.update(value=fn()), daemon=True)
    worker.start()
    worker.join(5.0)
    if worker.is_alive():
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))  # unblock the reader so the thread ends
        worker.join(5.0)
        pytest.fail("opening a FIFO cache blocked (it must be opened O_NONBLOCK)")
    return box.get("value")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs here")
def test_a_fifo_cache_never_hangs_doctor(installed) -> None:
    """X2: the open is non-blocking, so a FIFO is refused by type instead of hanging the open."""
    fifo = _fifo_cache()
    read = _finishes(adv.read_cache, fifo)
    assert read.advisories is None and "not a regular file" in (read.problem or "")
    assert _finishes(lambda: adv.judge(allow_fetch=False, now=NOW), fifo).status == "fail"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs here")
def test_a_fifo_cache_never_hangs_a_run_start(run_start, caplog) -> None:
    fifo = _fifo_cache()
    with caplog.at_level(logging.WARNING, logger=adv.logger.name):
        _finishes(adv.warn_at_run_start, fifo)
    assert ["no successful security advisory check" in m for m in _warnings(caplog)] == [True]


def test_build_primary_router_never_reads_the_advisory_cache() -> None:
    """D3: the start-of-run read lives at the CLI's parsed seams only, never in the router build the library
    shares."""
    import inspect

    from maxim.runtime import lane_backends

    assert "warn_at_run_start" not in inspect.getsource(lane_backends)
