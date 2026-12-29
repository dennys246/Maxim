"""Guards for the launcher-completion seams (maxim-pulse asks, 2026-07-28).

Covers the four items the pulse repo was waiting on besides talk mode:
  * ``GET /api/campaigns`` — discovery so the picker is a dropdown, not a
    pasted absolute path;
  * ``RunRequest.input`` — "describe an adventure and let Maxim imagine it"
    (generative flavor) instead of a 422;
  * display auto-revert — gives the EVENT seam's ``display``/revert event a
    production producer (``revert_display_to_floor`` had zero callers);
  * ``placement_resolvable()`` — the SETUP read-side, so callers stop
    re-implementing config vocabulary.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from maxim.simulation.sim_logger import (
    DisplayTier,
    agent_escalate_display,
    disable_sim_logging,
    enable_sim_logging,
    get_display_tier,
    get_sim_records,
    maybe_auto_revert_display,
    reset_sim_display_state,
    set_display_tier,
)


@pytest.fixture()
def sim_logging():
    enable_sim_logging(use_color=False)
    try:
        yield
    finally:
        disable_sim_logging()
        reset_sim_display_state()


class TestDisplayAutoRevert:
    def test_escalation_expires_and_emits_revert(self, sim_logging):
        set_display_tier(DisplayTier.CLEAN)
        # hold_s=0 → already expired on the next tick.
        assert agent_escalate_display(DisplayTier.BIO, reason="something happened", hold_s=0.0) is True
        assert get_display_tier() is DisplayTier.BIO
        assert maybe_auto_revert_display() is True
        assert get_display_tier() is DisplayTier.CLEAN
        actions = [r["data"]["action"] for r in get_sim_records() if r["subsystem"] == "DISPLAY"]
        assert actions == ["escalate", "revert"]

    def test_unexpired_escalation_is_held(self, sim_logging):
        set_display_tier(DisplayTier.CLEAN)
        agent_escalate_display(DisplayTier.BIO, hold_s=300.0)
        assert maybe_auto_revert_display() is False
        assert get_display_tier() is DisplayTier.BIO

    def test_tick_is_a_noop_without_escalation(self, sim_logging):
        set_display_tier(DisplayTier.CLEAN)
        assert maybe_auto_revert_display() is False
        assert not [r for r in get_sim_records() if r["subsystem"] == "DISPLAY"]

    def test_agent_loop_tick_wired(self):
        # The producer only exists if the loop actually ticks it.
        from tests.unit._loop_source import loop_call_count

        # a CALL in the loop's modules (1.3.2 decomposition) -- a text match would also hit the def
        assert loop_call_count("_maybe_auto_revert_display") >= 1


class TestPlacementResolvable:
    def test_reports_kind_and_never_raises(self):
        from maxim.runtime.config_writer import placement_resolvable

        ok, kind, detail = placement_resolvable()
        assert isinstance(ok, bool)
        assert kind in {"mesh", "cloud", "local", "none"}
        assert detail  # always explains itself

    def test_unknown_tier_answers_instead_of_raising(self):
        from maxim.runtime.config_writer import placement_resolvable

        ok, kind, detail = placement_resolvable("not_a_tier")
        assert (ok, kind) == (False, "none")
        assert "unknown tier" in detail

    def test_mesh_setup_becomes_resolvable(self, tmp_path, monkeypatch):
        # Round-trip against the SETUP write-side: what apply_mesh_setup
        # writes, placement_resolvable must read back as a mesh placement.
        import maxim.runtime.config_writer as cw

        cfg = tmp_path / "config.json"
        monkeypatch.setattr(cw, "config_path", lambda: cfg)
        monkeypatch.setattr("maxim.runtime.config_loader.config_path", lambda: cfg)
        cw.apply_mesh_setup("https://leader.example.com", "sk-test", path=cfg)
        ok, kind, detail = cw.placement_resolvable()
        assert (ok, kind) == (True, "mesh")
        # Compare the whole detail string — a substring/suffix check against a
        # URL is its own vulnerability pattern, so don't model one even here.
        assert detail == "remote lane → https://leader.example.com"
        assert "sk-test" not in detail  # never leak the key into UI text


fastapi = pytest.importorskip("fastapi", reason="requires the `console` extra (fastapi/uvicorn)")

from fastapi.testclient import TestClient  # noqa: E402

PREMISE_WITH_ARC = "a heist where the crew must remember the vault code"  # selects the memory_recall arc

from maxim.console.server import build_app  # noqa: E402

_TOKEN = "mxc_" + "t" * 43
_AUTH = {"Authorization": f"Bearer {_TOKEN}"}


@pytest.fixture(scope="module")
def client():
    return TestClient(build_app(None, auth_token=_TOKEN), headers=_AUTH)


class TestCampaignDiscovery:
    def test_lists_campaigns_with_run_ready_paths(self, client):
        body = client.get("/api/campaigns").json()
        assert body["searched"], "discovery must report where it looked"
        for c in body["campaigns"]:
            assert c["path"].endswith((".yaml", ".yml"))
            assert c["source"] in {"user", "repo"}
            assert c["name"]

    def test_user_campaigns_dir_is_searched_first(self, client):
        from maxim.console.server import campaign_search_roots

        roots = campaign_search_roots()
        # (root, source) PAIRS — a parallel label tuple at the call site would
        # silently truncate if a third root were added (review fold).
        assert all(len(entry) == 2 for entry in roots)
        first_root, first_source = roots[0]
        assert str(first_root).endswith("campaigns")
        assert ".maxim" in str(first_root)  # user dir wins over the repo dir
        assert first_source == "user"

    def test_malformed_yaml_still_lists(self, tmp_path, monkeypatch):
        # A campaign that cannot be parsed must still appear (by filename) —
        # hiding it would make the picker silently incomplete; the RUN call
        # surfaces the real validation error. The root is patched so this
        # exercises the PARSE-failure path, not the containment early-return.
        import maxim.console.server as srv

        monkeypatch.setattr(srv, "campaign_search_roots", lambda: [(tmp_path, "user")])
        bad = tmp_path / "broken.yaml"
        bad.write_text("campaign: [this is not a mapping")
        info = srv._campaign_info(bad, "user")
        assert info.name == "broken"
        assert info.goal is None

    def test_read_outside_a_search_root_is_not_opened(self, tmp_path, monkeypatch):
        # Containment is explicit, not caller-implicit: a path outside every
        # discovery root lists by filename and is never read.
        import maxim.console.server as srv

        monkeypatch.setattr(srv, "campaign_search_roots", lambda: [(tmp_path / "roots", "user")])
        outside = tmp_path / "elsewhere.yaml"
        outside.write_text("campaign:\n  name: should_not_be_read\n")
        info = srv._campaign_info(outside, "user")
        assert info.name == "elsewhere"  # filename, NOT the YAML's name
        assert info.goal is None


class TestAdventurePremise:
    def test_premise_or_campaign_but_not_both(self, client):
        both = client.post("/api/run", json={"mode": "adventure", "campaign": "x.yaml", "input": "a heist"})
        assert both.status_code == 422
        assert "EXACTLY ONE" in both.json()["detail"]

    def test_neither_is_rejected(self, client):
        assert client.post("/api/run", json={"mode": "adventure"}).status_code == 422

    def test_campaign_outside_a_discovery_root_is_refused(self, client, tmp_path):
        # The request NAMES a campaign; the server SELECTS the path from
        # discovery. A page in the operator's browser can POST to localhost,
        # so request data must never reach a path expression.
        outside = tmp_path / "rogue.yaml"
        outside.write_text("campaign:\n  name: rogue\n")
        r = client.post("/api/run", json={"mode": "adventure", "campaign": str(outside)})
        assert r.status_code == 403
        assert "Unknown campaign" in r.json()["detail"]

    def test_traversal_attempt_is_refused(self, client):
        r = client.post("/api/run", json={"mode": "adventure", "campaign": "../../../../etc/passwd"})
        assert r.status_code == 403

    @pytest.mark.parametrize("form", ["absolute", "tilde", "cwd_relative"])
    def test_hand_typed_path_forms_still_resolve(self, form, monkeypatch, tmp_path):
        # The launcher is a free-text path box TODAY (the dropdown lands with
        # the campaigns seam on the pulse side), so a hand-typed "~/..." or a
        # CWD-relative path must keep working — otherwise the discovery-select
        # rewrite is a silent regression for the surface that exists now.
        import os

        import maxim.console.server as srv

        campaigns = tmp_path / "campaigns"
        campaigns.mkdir()
        (campaigns / "demo_v1.yaml").write_text("campaign:\n  name: demo\n")
        monkeypatch.setattr(srv, "campaign_search_roots", lambda: [(campaigns, "user")])

        target = str((campaigns / "demo_v1.yaml").resolve())
        if form == "absolute":
            requested = target
        elif form == "tilde":
            home = str(Path.home())
            if not target.startswith(home):
                pytest.skip("tmp_path is not under $HOME on this platform")
            requested = "~" + target[len(home) :]
        else:
            monkeypatch.chdir(tmp_path)
            requested = os.path.join("campaigns", "demo_v1.yaml")

        assert srv._select_discovered_campaign(requested) == Path(target)

    def test_a_listed_campaign_resolves_by_path_name_or_stem(self):
        # The picker hands back `path`; humans/CLI may use the display name or
        # the file stem. All three must select the SAME discovery-derived Path.
        from maxim.console.server import _select_discovered_campaign, get_campaigns

        listing = get_campaigns()
        if not listing.campaigns:
            pytest.skip("no campaigns discoverable in this environment")
        info = listing.campaigns[0]
        from pathlib import Path as _P

        assert _select_discovered_campaign(info.path) == _P(info.path)
        assert _select_discovered_campaign(info.name) == _P(info.path)
        assert _select_discovered_campaign(_P(info.path).stem) == _P(info.path)
        assert _select_discovered_campaign("definitely-not-a-campaign") is None

    def test_blank_premise_is_not_a_premise(self, client):
        # Whitespace-only input must not be mistaken for a premise (it would
        # start a generative run with an empty goal).
        r = client.post("/api/run", json={"mode": "adventure", "input": "   "})
        assert r.status_code == 422

    def test_premise_reaches_the_handle(self, monkeypatch):
        # The whole point of the ask: body.input was read zero times.
        from maxim.console import server as srv

        seen: dict = {}

        class FakeHandle:
            agent_id = "console_agent"

            def raise_if_adventure_still_ending(self):  # the POST's pre-check (#1866 PR 3)
                return None

            def play_premise(self, premise, **kw):
                seen["premise"] = premise
                raise RuntimeError("stop here — reaching play_premise is the assertion")

            def play_campaign(self, path, **kw):  # pragma: no cover
                seen["campaign"] = path
                raise AssertionError("premise run must not take the campaign path")

        monkeypatch.setattr(srv, "_get_handle", lambda: FakeHandle())
        with TestClient(build_app(None, auth_token=_TOKEN), headers=_AUTH) as c:
            r = c.post("/api/run", json={"mode": "adventure", "input": PREMISE_WITH_ARC})
            assert r.status_code == 200
            assert r.json()["status"] == "started"
            srv._active_run["thread"].join(timeout=10)
        assert seen.get("premise") == PREMISE_WITH_ARC
        assert "campaign" not in seen

    def test_a_premise_that_selects_no_arc_is_refused_before_a_run_starts(self, monkeypatch):
        # No planner builds an arc from free text: a premise naming no builtin arc used to run memory_recall in
        # silence. Refused with 422 before any run thread exists (owner decision).
        from maxim.console import server as srv

        class FakeHandle:  # pragma: no cover - never reached
            agent_id = "console_agent"

            def raise_if_adventure_still_ending(self):
                return None

            def play_premise(self, premise, **kw):
                raise AssertionError("a premise with no arc reached play_premise")

        monkeypatch.setattr(srv, "_get_handle", lambda: FakeHandle())
        with TestClient(build_app(None, auth_token=_TOKEN), headers=_AUTH) as c:
            r = c.post("/api/run", json={"mode": "adventure", "input": "a heist on a moon base"})
        assert r.status_code == 422
        assert "selects no builtin narrative arc" in r.json()["detail"] and "memory_recall" in r.json()["detail"]

    def test_a_long_premise_is_echoed_shortened_in_the_422(self, monkeypatch):
        # ``input`` has no length cap: the 422 echoes at most 80 characters of it, never the whole body.
        from maxim.console import server as srv

        class FakeHandle:  # pragma: no cover - never reached
            agent_id = "console_agent"

            def raise_if_adventure_still_ending(self):
                return None

        monkeypatch.setattr(srv, "_get_handle", lambda: FakeHandle())
        premise = "a quiet walk " + "x" * 5000
        with TestClient(build_app(None, auth_token=_TOKEN), headers=_AUTH) as c:
            r = c.post("/api/run", json={"mode": "adventure", "input": premise})
        assert r.status_code == 422
        detail = r.json()["detail"]
        assert repr(premise[:77] + "...") in detail and "x" * 78 not in detail

    def test_handle_refuses_a_premise_that_selects_no_arc(self):
        from maxim.console.handle import MaximHandle
        from maxim.exceptions import NoArcForGoal

        handle = MaximHandle.__new__(MaximHandle)  # no agent construction
        handle._stopped = False
        with pytest.raises(NoArcForGoal):
            handle.play_premise("a heist on a moon base")

    def test_handle_rejects_empty_premise(self):
        from maxim.console.handle import MaximHandle

        handle = MaximHandle.__new__(MaximHandle)  # no agent construction
        handle._stopped = False
        with pytest.raises(ValueError, match="non-empty"):
            handle.play_premise("   ")
