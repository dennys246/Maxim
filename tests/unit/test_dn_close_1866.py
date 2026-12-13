"""#1866 PR 3, Q5 (a): the DefaultNetwork's terminal ``close()`` and the pain bridge's two-branch ``close()``.

``DefaultNetwork.stop()``/``start()`` are the per-tick mode toggle (``DefaultNetworkController.configure_for_mode``),
so they keep the pain bridge subscribed; ``close()`` is terminal: it stops the network, unsubscribes the bridge from
whichever source its constructor subscribed to, and makes ``start()`` refuse. Each DN owner says at build which close
a loop session's end gives it (``closed_by``, owner decision 2026-12-07): the sim AUT's session runs the terminal close
(``"session"``); the robot's session only stops it and the runtime's teardown closes it (``"owner"``), because the robot's
movement code uses the DN's pain bridge for the whole runtime. Design: ``docs/plans/lease_restore_live_aut_approach.md``
§7 and §11.

Nothing here commands motion: every DefaultNetwork is built with ``maxim=None`` (headless).
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from maxim.bridges.pain_bridge import PainCircuitBridge
from maxim.proprioception.pain import PainDetector, PainSignal, PainType
from maxim.proprioception.pain_bus import build_pain_bus
from maxim.runtime.bootstrap import build_default_network
from maxim.runtime.dn_controller import DefaultNetworkController


def _dn_config() -> Any:
    from maxim.default_network import DefaultNetworkConfig

    # The sim AUT's config (orchestrator._build_aut_default_network): no bus, no fear gate
    return DefaultNetworkConfig(enabled=True, publish_actions=False, fear_gate_enabled=False)


def _bus() -> Any:
    return build_pain_bus(hippocampus=None, nac=None)


def _dn(pain_bus: Any, closed_by: Any = "session") -> Any:
    dn = build_default_network(nac=MagicMock(), maxim=None, pain_bus=pain_bus, config=_dn_config(), closed_by=closed_by)
    assert dn is not None and dn.pain_bridge is not None
    return dn


def _subs(bus: Any) -> list[Any]:
    with bus._lock:
        return list(bus._pain_signal_subs)


def _signal() -> PainSignal:
    return PainSignal(pain_type=PainType.EXCESSIVE_VELOCITY, intensity=0.9, timestamp=time.time())


@pytest.fixture
def delivered(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, PainSignal]]:
    """Every pain signal any PainCircuitBridge built after this fixture receives, as ``(bridge, signal)``. Patched on
    the class before construction, so the subscription the constructor makes is the spy."""
    seen: list[tuple[Any, PainSignal]] = []
    real = PainCircuitBridge._on_pain

    def _spy(self: PainCircuitBridge, signal: PainSignal) -> None:
        seen.append((self, signal))
        real(self, signal)

    monkeypatch.setattr(PainCircuitBridge, "_on_pain", _spy)
    return seen


# ── mode cycles keep pain; close is terminal ────────────────────────────────


def test_a_mode_cycle_keeps_pain_delivery(monkeypatch: pytest.MonkeyPatch, delivered: list[Any]) -> None:
    """A stop→start→stop mode cycle through the controller the loop ticks leaves the bridge subscribed: pain still
    reaches it (moving the unsubscribe into ``stop()`` would silently kill DN pain learning after one cycle)."""
    from maxim.modes import definitions

    on = definitions.get_mode("active")
    assert on is not None and on.default_network.enabled
    off = SimpleNamespace(default_network=SimpleNamespace(enabled=False))
    monkeypatch.setattr(definitions, "get_mode", lambda name: {"on": on, "off": off}[name])

    bus = _bus()
    dn = _dn(bus)
    ctrl = DefaultNetworkController(dn)
    try:
        ran: list[bool] = []
        for mode in ("on", "off", "on", "off"):
            ctrl.configure_for_mode(mode)
            ran.append(dn.is_running)
        assert ran == [True, False, True, False]  # the cycle really toggled the network
        bus.publish(_signal())
        assert [b for b, _ in delivered] == [dn.pain_bridge]
    finally:
        dn.close()


@pytest.mark.parametrize("branch", ["dn_injected_bus", "dn_internal_bus", "bridge_legacy_detector"])
def test_dn_close_unsubscribes_its_pain_bridge_on_both_branches(branch: str, delivered: list[Any]) -> None:
    """Whoever subscribed unsubscribes: the bus branch (a DN on an injected bus, or on the bus it builds itself) and
    the legacy no-bus branch (the detector's callback list; a DN always has a bus, so this branch is the bridge's own
    ``close()``, which ``DefaultNetwork.close()`` calls). After it, a pain signal reaches no bridge."""
    if branch == "bridge_legacy_detector":
        detector = PainDetector(pain_bus=None)
        baseline = list(detector._callbacks)
        bridge = PainCircuitBridge(nac=MagicMock(), pain_detector=detector, pain_bus=None)
        assert len(detector._callbacks) == len(baseline) + 1
        bridge.close()
        assert detector._callbacks == baseline
        for cb in list(detector._callbacks):
            cb(_signal())
        assert delivered == []
        return

    bus = _bus() if branch == "dn_injected_bus" else None
    baseline = _subs(bus) if bus is not None else []
    dn = _dn(bus)
    bus = dn.pain_bus  # the internal branch: the bus the DN built
    assert len(_subs(bus)) == len(baseline) + 1
    dn.start()
    dn.close()
    assert _subs(bus) == baseline
    bus.publish(_signal())
    assert delivered == []


def test_start_after_close_refuses(caplog: pytest.LogCaptureFixture) -> None:
    """``start()`` after ``close()`` logs one WARNING and starts nothing: no thread, not running, the bridge still
    unsubscribed. The controller's mode toggle goes through the same ``start()``, so it cannot revive it either."""
    bus = _bus()
    baseline = _subs(bus)
    dn = _dn(bus)
    dn.close()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="maxim.default_network.network"):
        assert dn.start() is False
    refusals = [r for r in caplog.records if r.levelno == logging.WARNING and "refused" in r.getMessage()]
    assert len(refusals) == 1
    assert dn.is_running is False and dn.is_closed is True
    assert dn._thread is None
    DefaultNetworkController(dn).configure_for_mode("active")
    assert dn.is_running is False
    assert _subs(bus) == baseline


def test_close_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    """A second ``close()`` (the loop's session, then an owner's teardown backstop) stops nothing again and
    unsubscribes nothing again, on the network and on the bridge."""
    from maxim.default_network.network import DefaultNetwork

    bus = _bus()
    baseline = _subs(bus)
    dn = _dn(bus)
    stops: list[int] = []
    real_stop = DefaultNetwork.stop
    monkeypatch.setattr(DefaultNetwork, "stop", lambda self: (stops.append(1), real_stop(self))[1])
    unsubs: list[Any] = []
    real_unsub = bus.unsubscribe
    monkeypatch.setattr(bus, "unsubscribe", lambda cb: (unsubs.append(cb), real_unsub(cb))[1])
    dn.start()
    dn.close()
    dn.close()
    dn.pain_bridge.close()
    assert len(stops) == 1
    assert len(unsubs) == 1
    assert _subs(bus) == baseline


def test_an_abnormal_loop_exit_still_closes_through_the_session() -> None:
    """The seam on the abandon path: ``_start_default_network`` hands ``bio_session`` the terminal close, and a raise
    out of the loop body still runs it once, on the loop's thread."""
    from maxim.runtime.bio_integration import bio_session
    from maxim.runtime.loop_setup import _start_default_network

    bus = _bus()
    baseline = _subs(bus)
    dn = _dn(bus)
    ctrl = SimpleNamespace(dn_enabled=True, dn_ctrl=DefaultNetworkController(dn), default_network=dn)
    with pytest.raises(RuntimeError, match="loop body"):
        with bio_session(memory_hub=None, hippocampus=None, owner=object()) as session:
            assert _start_default_network(ctrl, session, SimpleNamespace(is_sim_mode=True)) is True
            assert dn.is_running
            raise RuntimeError("loop body")
    assert dn.is_closed and not dn.is_running
    assert _subs(bus) == baseline


def test_a_handed_dn_that_does_not_start_is_recorded_absent() -> None:
    """#1858 R4 at the seam (PR B review): a DN the loop was handed but could not start (here: disabled in config)
    joins the run's ``loop_components_absent``, so the record matches what ran; a run with no record keeps ``None``."""
    from maxim.default_network import DefaultNetworkConfig
    from maxim.runtime.bio_integration import bio_session
    from maxim.runtime.loop_setup import _start_default_network

    dn = build_default_network(
        nac=MagicMock(), maxim=None, pain_bus=_bus(), config=DefaultNetworkConfig(enabled=False), closed_by="session"
    )
    assert dn is not None
    state = SimpleNamespace(data={"maxim_runtime": {"loop_components_absent": ["thought_gate"]}})
    ctrl = SimpleNamespace(dn_enabled=True, dn_ctrl=DefaultNetworkController(dn), default_network=dn, state=state)
    with bio_session(memory_hub=None, hippocampus=None, owner=object()) as session:
        assert _start_default_network(ctrl, session, SimpleNamespace(is_sim_mode=False)) is False
    assert state.data["maxim_runtime"]["loop_components_absent"] == ["default_network", "thought_gate"]
    unknown = SimpleNamespace(data={})
    ctrl = SimpleNamespace(dn_enabled=True, dn_ctrl=DefaultNetworkController(dn), default_network=dn, state=unknown)
    with bio_session(memory_hub=None, hippocampus=None, owner=object()) as session:
        assert _start_default_network(ctrl, session, SimpleNamespace(is_sim_mode=False)) is False
    assert unknown.data == {}
    dn.close()


# ── each production owner returns to its subscriber baseline ───────────────


class _Runtime:
    """The minimum ``AgenticRuntimeMixin._build_robot_default_network`` and ``_stop_agentic_runtime`` read (as in
    tests/unit/test_agentic_runtime.py::_TestRuntime), headless: no ``_capabilities``, so the DN gets ``maxim=None``."""

    def __init__(self) -> None:
        self.log = logging.getLogger("test.dn_close_1866")
        self._agentic_thread = None
        self._agentic_stop_event = None
        self._agentic_agent = None
        self._agentic_state = None
        self._capture_manager = None
        self._default_network = None
        self._fear_agent = None
        self._state_manager = MagicMock()

    def _stop_vision_event_stream(self, *, timeout: float = 2.0) -> None:
        pass


def _robot_runtime() -> Any:
    from maxim.embodied_runtime.agentic_runtime import AgenticRuntimeMixin

    class _Rt(_Runtime, AgenticRuntimeMixin):
        pass

    return _Rt()


def _owner_loop(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """The loop seam every owner's DN rides when its loop reaches setup: the REAL ``run_agentic_loop`` (one tick,
    stopped), whose ``bio_session`` runs the close. Also pins that the loop's controller wraps the DN it was handed."""
    from tests.unit.test_loop_setup_characterization import _run

    bus = _bus()
    baseline = _subs(bus)
    dn = _dn(bus)
    run = _run(monkeypatch, tmp_path, default_network=dn)
    assert run.ctrl.default_network is dn and run.ctrl.dn_ctrl._dn is dn
    assert run.ctrl.dn_enabled is True
    assert dn.is_closed and not dn.is_running
    assert _subs(bus) == baseline


def _owner_bio_stack() -> None:
    """``build_bio_stack(with_default_network=True)`` (no production caller passes it): the stack's own teardown,
    ``BioStack.on_session_end``, closes a DN no loop ran."""
    from maxim.runtime.bio_stack import build_bio_stack

    plain = build_bio_stack(agent_id="dn_close_1866_plain")
    bio = build_bio_stack(agent_id="dn_close_1866", with_default_network=True)
    try:
        baseline = len(_subs(plain.pain_bus))
        dn = bio.default_network
        assert dn is not None and dn.pain_bus is bio.pain_bus
        assert len(_subs(bio.pain_bus)) == baseline + 1
        bio.on_session_end()
        assert dn.is_closed
        assert len(_subs(bio.pain_bus)) == baseline
        bio.on_session_end()  # idempotent
        assert len(_subs(bio.pain_bus)) == baseline
    finally:
        plain.memory_hub.shutdown()
        bio.memory_hub.shutdown()


def _owner_agentic_runtime() -> None:
    """The robot's per-wake DN on ``bio.pain_bus``, built ``closed_by="owner"``: ``_stop_agentic_runtime`` closes it,
    so wakes do not accumulate dead bridges. Wake 1: the loop never reached setup. Wake 2: the loop's session ran
    (it only stops the robot's DN, so the bridge stays subscribed until the teardown)."""
    from maxim.runtime.bio_stack import build_bio_stack

    bio = build_bio_stack(agent_id="reachy_dn_close_1866")
    try:
        baseline = _subs(bio.pain_bus)
        rt = _robot_runtime()
        for loop_ran in (False, True):
            dn = rt._build_robot_default_network(nac=bio.nac, agent_bus=None, bio=bio, fear_agent=None)
            assert dn is not None and rt._default_network is dn and dn.pain_bus is bio.pain_bus
            assert dn.closed_by == "owner"
            assert len(_subs(bio.pain_bus)) == len(baseline) + 1
            if loop_ran:
                _run_one_session(dn)
                assert not dn.is_closed and len(_subs(bio.pain_bus)) == len(baseline) + 1
            rt._stop_agentic_runtime(timeout=1.0)
            assert dn.is_closed and rt._default_network is None
            assert _subs(bio.pain_bus) == baseline
    finally:
        bio.memory_hub.shutdown()


def _run_one_session(dn: Any) -> None:
    """One loop session over ``dn`` through the real seam: ``_start_default_network`` inside ``bio_session``."""
    from maxim.runtime.bio_integration import bio_session
    from maxim.runtime.loop_setup import _start_default_network

    ctrl = SimpleNamespace(dn_enabled=True, dn_ctrl=DefaultNetworkController(dn), default_network=dn)
    with bio_session(memory_hub=None, hippocampus=None, owner=object()) as session:
        assert _start_default_network(ctrl, session, SimpleNamespace(is_sim_mode=False)) is True
        assert dn.is_running
    assert not dn.is_running


@pytest.mark.parametrize("owner", ["loop_seam", "bio_stack", "agentic_runtime"])
def test_each_dn_owner_returns_to_its_subscriber_baseline(
    owner: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Each owner's pain-bus subscriber count returns to its baseline after its loop ends (§7). The sim AUT
    (``orchestrator._build_aut_default_network``) is pinned with its ``UNSUBSCRIBE_DN_PAIN_BRIDGE`` backstop."""
    if owner == "loop_seam":
        _owner_loop(monkeypatch, tmp_path)
    elif owner == "bio_stack":
        _owner_bio_stack()
    else:
        _owner_agentic_runtime()


# ── each owner says which close its session gets (owner decision 2026-12-07) ──


def test_closed_by_is_required_and_checked() -> None:
    """The choice lives in the type: no default on the builder or the constructor (forgetting it is a TypeError), and
    a value that is neither ``"session"`` nor ``"owner"`` is a ValueError."""
    from maxim.default_network.network import DefaultNetwork

    with pytest.raises(TypeError, match="closed_by"):
        build_default_network(nac=MagicMock(), config=_dn_config())  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="closed_by"):
        DefaultNetwork(None, config=_dn_config())  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="closed_by"):
        DefaultNetwork(None, config=_dn_config(), closed_by="robot")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("closed_by", "closed_after_session"), [("session", True), ("owner", False)], ids=["sim_aut", "robot"]
)
def test_the_real_loop_session_gives_each_owner_its_close(
    closed_by: str, closed_after_session: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Any, delivered: list[Any]
) -> None:
    """Through the REAL ``run_agentic_loop``: a ``"session"`` DN (the sim AUT) ends closed and unsubscribed; an
    ``"owner"`` DN (the robot) ends stopped and still subscribed, so pain still reaches its bridge for the robot's
    movement code, until its owner's close."""
    from tests.unit.test_loop_setup_characterization import _run

    bus = _bus()
    baseline = _subs(bus)
    dn = _dn(bus, closed_by)
    _run(monkeypatch, tmp_path, default_network=dn)
    assert not dn.is_running
    assert dn.is_closed is closed_after_session
    bus.publish(_signal())
    if closed_after_session:
        assert _subs(bus) == baseline and delivered == []
        return
    assert [b for b, _ in delivered] == [dn.pain_bridge]
    dn.close()  # the owner's close
    assert _subs(bus) == baseline


def test_the_sim_aut_dn_is_closed_by_its_session() -> None:
    """The sim AUT's builder (``orchestrator._build_aut_default_network``) builds its DN ``closed_by="session"``. Its
    build swallows a failure into None with a WARNING, so a missing ``closed_by`` there would silently run the AUT
    without a DN: this pins that it built one."""
    from maxim.simulation.orchestrator import _build_aut_default_network
    from maxim.simulation.sim_teardown import UNSUBSCRIBE_DN_PAIN_BRIDGE

    bus = _bus()
    baseline = _subs(bus)
    setup_abort, adopted = MagicMock(), object()
    dn = _build_aut_default_network(setup_abort=setup_abort, adopted=adopted, aut_nac=MagicMock(), aut_pain_bus=bus)
    assert dn is not None and dn.closed_by == "session"
    # Built armed: its UNSUBSCRIBE_DN_PAIN_BRIDGE backstop is on the setup-abort ledger with the build.
    setup_abort.arm.assert_called_once_with(UNSUBSCRIBE_DN_PAIN_BRIDGE, adopted, dn)
    _run_one_session(dn)
    assert dn.is_closed and _subs(bus) == baseline


def test_a_rewake_closes_the_previous_wakes_dn() -> None:
    """A wake whose teardown never ran (its loop died before setup) leaves its DN on the runtime; the next wake's
    build closes it before replacing it, so its bridge does not stay on ``bio.pain_bus`` for the process's life."""
    from maxim.runtime.bio_stack import build_bio_stack

    bio = build_bio_stack(agent_id="reachy_dn_rewake_1866")
    try:
        baseline = _subs(bio.pain_bus)
        rt = _robot_runtime()
        first = rt._build_robot_default_network(nac=bio.nac, agent_bus=None, bio=bio, fear_agent=None)
        second = rt._build_robot_default_network(nac=bio.nac, agent_bus=None, bio=bio, fear_agent=None)
        assert first is not second and rt._default_network is second
        assert first.is_closed and not second.is_closed
        assert len(_subs(bio.pain_bus)) == len(baseline) + 1
        rt._stop_agentic_runtime(timeout=1.0)
        assert _subs(bio.pain_bus) == baseline
    finally:
        bio.memory_hub.shutdown()


# ── a start racing a close; the controller reports a refused start ──────────


class _SignallingLock:
    """Wraps ``_lifecycle_lock``: a thread entering it from ``close()`` sets ``waiting`` before it blocks on the lock."""

    def __init__(self, inner: Any, closer: list[Any]) -> None:
        self._inner = inner
        self._closer = closer
        self.waiting = __import__("threading").Event()

    def locked(self) -> bool:
        return self._inner.locked()

    def __enter__(self) -> Any:
        import threading

        if self._closer and threading.current_thread() is self._closer[0]:
            self.waiting.set()
        return self._inner.__enter__()

    def __exit__(self, *exc: Any) -> Any:
        return self._inner.__exit__(*exc)


def test_a_close_racing_a_start_waits_for_it_then_stops_what_it_started(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deterministic interleaving: while ``start()`` is mid-start (inside the lifecycle lock, its tick thread already
    running), a ``close()`` arrives on another thread. The close must wait for the start, then stop what it started:
    the network ends closed with no live tick thread and no background tasks. Without the lock in ``start()`` the hook
    sees it unlocked."""
    import threading

    bus = _bus()
    dn = _dn(bus)
    closer: list[Any] = []
    lock = _SignallingLock(dn._lifecycle_lock, closer)
    dn._lifecycle_lock = lock
    held_during_start: list[bool] = []
    real_bg_start = dn._background_tasks.start

    def _bg_start() -> None:
        held_during_start.append(lock.locked())
        t = threading.Thread(target=dn.close, name="closer")
        closer.append(t)
        t.start()
        assert lock.waiting.wait(timeout=10.0)  # the closer is at the lock, before it can set _closed
        assert dn.is_closed is False
        real_bg_start()

    monkeypatch.setattr(dn._background_tasks, "start", _bg_start)
    assert dn.start() is True
    closer[0].join(timeout=10.0)
    assert not closer[0].is_alive()
    assert held_during_start == [True]
    assert dn.is_closed and not dn.is_running
    assert dn._thread is not None and not dn._thread.is_alive()
    assert not dn._background_tasks._running
    assert _subs(bus) == []
    assert dn.start() is False


def test_the_controller_reports_a_refused_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """A closed DN's ``start()`` refuses, and the controller says so: ``start()`` returns False with a ``refused``
    record (no ``started``), and the mode toggle logs ``dn_release_refused`` (no ``dn_released``). The loop seam then
    keeps the DN disabled and hands the session nothing."""
    from maxim.runtime import dn_controller
    from maxim.runtime.bio_integration import bio_session
    from maxim.runtime.loop_setup import _start_default_network

    records: list[tuple[str, dict[str, Any], str]] = []
    monkeypatch.setattr(
        dn_controller,
        "log_agentic",
        lambda source, event, data=None, level="INFO": records.append((event, data, level)),
    )
    dn = _dn(_bus())
    dn.close()
    ctrl = DefaultNetworkController(dn)
    assert ctrl.start() is False
    assert records == [("startup", {"status": "refused", "reason": "closed"}, "WARNING")]
    records.clear()
    ctrl.configure_for_mode("active")
    assert [r[0] for r in records] == ["dn_release_refused"]
    assert records[0][1]["reason"] == "closed" and records[0][2] == "WARNING"

    loop_ctrl = SimpleNamespace(  # a LoopController always carries its run's state (#1858 R4 reads it on a refusal)
        dn_enabled=True, dn_ctrl=DefaultNetworkController(dn), default_network=dn, state=SimpleNamespace(data={})
    )
    with bio_session(memory_hub=None, hippocampus=None, owner=object()) as session:
        assert _start_default_network(loop_ctrl, session, SimpleNamespace(is_sim_mode=True)) is False
        assert loop_ctrl.dn_enabled is False and session.stop_default_network is None


def test_bio_stack_session_end_logs_a_failed_dn_close(caplog: pytest.LogCaptureFixture) -> None:
    """``BioStack.on_session_end`` is cleanup: a raise from the DN's close is logged, never propagated."""
    from maxim.runtime.bio_stack import BioStack

    bio = BioStack.__new__(BioStack)  # frozen: only the four fields on_session_end reads
    object.__setattr__(bio, "distributor", None)
    object.__setattr__(bio, "memory_hub", None)  # the ConceptExtractor stop (#1263) has no hub to stop here
    object.__setattr__(bio, "save_cerebellum", lambda: None)
    object.__setattr__(
        bio, "default_network", SimpleNamespace(close=MagicMock(side_effect=RuntimeError("close blew up")))
    )
    with caplog.at_level(logging.WARNING, logger="maxim.runtime.bio_stack"):
        bio.on_session_end()
    assert any("close blew up" in r.getMessage() for r in caplog.records)


def test_a_callback_removed_during_a_dispatch_never_skips_another() -> None:
    """``PainCircuitBridge.close()`` on the legacy branch removes its callback, possibly while another thread
    dispatches: the dispatch iterates a copy, so a removal mid-dispatch never skips the next callback (#1866 PR 3)."""
    from maxim.proprioception.pain import PainSignal, PainType

    detector = PainDetector(pain_bus=None)
    seen: list[str] = []

    def first(_signal: Any) -> None:
        seen.append("first")
        detector.remove_pain_callback(first)  # removes itself mid-dispatch, as a concurrent close() would

    detector.add_pain_callback(first)
    detector.add_pain_callback(lambda _s: seen.append("second"))
    detector._emit_pain(PainSignal(pain_type=list(PainType)[0], intensity=0.5, timestamp=0.0))
    assert seen == ["first", "second"], "a removal during the dispatch skipped the next callback"


def test_start_is_idempotent_while_running_and_refused_when_disabled() -> None:
    """``start()`` on a running network returns True and starts nothing new; on a network whose config disables it,
    False, and it never runs (both under the lifecycle lock, beside the closed refusal)."""
    from maxim.default_network import DefaultNetworkConfig
    from maxim.default_network.network import DefaultNetwork

    dn = _dn(_bus())
    try:
        assert dn.start() is True and dn.is_running
        first = dn._thread
        assert dn.start() is True and dn.is_running
        assert dn._thread is first, "a second start() spawned a second loop thread"
    finally:
        dn.close()
    off = DefaultNetwork(None, config=DefaultNetworkConfig(enabled=False), closed_by="session")
    assert off.start() is False and not off.is_running
