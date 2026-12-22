"""The run-evidence stamp, ``report.provenance["run_evidence"]`` (#1944 PR B).

B4 needs proof, from each run's ``report.json`` alone, that the run was a clean sim and that no outside text reached a
prompt the run sent. This module holds the per-run record that proof is read from, and the exact shape of the stamp
(docs/plans/run_evidence_stamps_approach.md §Final stamp names). Its consumer is the gates line's B4 fence, which
refuses any key it does not know, so the key sets below are the contract: a rename or an added key goes to the gates
line before merge, and ``tests/unit/test_run_evidence.py`` pins all three sets.

Fail-closed by construction: every value starts as ``None`` and a value is set only from what the run can prove.
A key this build does not yet compute stays ``None``, which every fence check refuses. So the stamp can ship ahead of
the code that fills it, and each later fill only ever turns a refusal into a proven value.

What this module computes today:

- ``boot_stores_sha256``, the digest of the data home's stores (``maxim.utils.store_digest``), taken at the start of
  ``start_simulation_mode``, before the run builds its models.
- (B2, accounting and sealing) ``sealed``, ``clean_sim``, ``loops``, ``sent_calls``, ``bound_sends``,
  ``derived_calls`` and ``unverified_requests``, all set by :meth:`RunEvidence.seal` and nowhere else. Every model
  dispatch is classified where it is counted (``call_accounting.classify_origin``). Every percept source the run
  builds carries a declared loop slot (:class:`LoopSlot`; ``SimulationBridge`` and ``orchestrator._narrator_source``
  require one, or a :class:`NoRunEvidence` with its reason). ``sim_teardown.seal_run`` closes the run's routers and
  stamps the record once, after the run's last model call. Until then every one of these keys is ``None``.
- (B3, prompt answers) ``operator_injections``, and the answers counted in ``unverified_requests``, also set only by
  the seal. Operator text that reaches the run is counted where it enters: an answer the operator's reader delivers
  (``SimPromptHandler(on_answer=)``), a line the reader injects (``operator_input``), and a line the run's own
  ``request_interaction`` tool read through the built-in handler the run built (:meth:`RunEvidence.record_answer`).
  A caller's handler is not believed, so each of its answers counts as unverified. Anything counted after the seal
  unseals the stamp.
- (B5, state origin) ``aut_state_origin`` and ``inherited_from``, set once by :meth:`RunEvidence.record_origin` from
  what the run did (``orchestrator._inject_opening``, after the store restore and the resume read): ``"adopted"``,
  ``"carried"``, ``"resumed"`` (bound to its prior by content: the prior's harness run id, session, own stamp, and the
  hash of the report bytes the resume parsed), else ``"imported"`` or ``"fresh"`` from the boot digest's entries. And
  ``end_stores_sha256``, taken inside the sealed save after the session directory's last write other than
  ``report.json`` (``sim_teardown.seal_run``) and stamped only when the run sealed. ``stores_sha256`` stays ``None``:
  nothing reads it, and the end digest binds the session directory.
What the process wrote to the data home before the boot digest is inside it. The dry boot (the B4 row's argv
through the real CLI into an empty home) found exactly the CLI's own writes from that argv, which the digest excludes
by name (``utils/store_digest.py``). The digest is
taken only for a run a harness spawned (``MAXIM_HARNESS_RUN_ID`` set): it walks and hashes the whole data home, its
only reader is a harness's fence, and a harness gives each trial its own fresh home. Any other run stamps ``None``,
which fails closed. A digest that cannot be read is ``None`` too.

Lifecycle: ``report.py::capture_start_provenance`` calls :func:`begin` and keeps only the returned integer token in
the start provenance, so that dict stays plain JSON; ``report.py::run_provenance`` stamps the record when the report
is built, and ``sim_teardown`` re-stamps it before every later save of the same report (``refresh_report_stamp``);
``sim_teardown.end_run`` calls :func:`release` after the last save, and a run that never builds a report releases it
through ``report.release_start_provenance``. A token with no record (released, or never begun) stamps
:func:`empty_stamp`, so a lost record fails closed.

Why a token registry and not a field on the run's tail object: the record must exist before
``start_simulation_mode`` builds anything (the boot digest is first), and that function is pinned over the
function-length limit, so carrying a new object through it costs an extraction. The registry stays: every helper the
run hands its start provenance to (``_build_run_sources``, ``_aut_prompting``, ``_inject_opening``, the teardown)
finds the record through the token, so no signature carries it, and a lost record still stamps the empty stamp.
"""

from __future__ import annotations

import copy
import itertools
import logging
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from maxim.utils.input_source import InputSource

if TYPE_CHECKING:
    from maxim.simulation.sim_types import ResumeReport

logger = logging.getLogger(__name__)

# The exact key sets. The B4 fence refuses unknown keys, so these are restated nowhere else in src/; the evidence
# gate (scripts/_evidence_records.py) restates them, and a parity test pins the two.
RUN_EVIDENCE_KEYS: tuple[str, ...] = (
    "sealed",
    "clean_sim",
    "loops",
    "sent_calls",
    "bound_sends",
    "derived_calls",
    "unverified_requests",
    "aut_state_origin",
    "inherited_from",
    "tag_coverage",
    "operator_injections",
    "external_tool_results",
    "channels",
    "diagnostics",
    "boot_stores_sha256",
    "stores_sha256",
    "end_stores_sha256",
)
CHANNEL_KEYS: tuple[str, ...] = (
    "stdin",
    "argv",
    "registered_tools",
    "prompt_handler",
    "entry",
    "comms",
    "tools",
    "prefetch",
    "components",
    "config",
    "prompts_dir",
    "llm_endpoints",
    "cloud_allowed",
)
# ``inherited_from`` is None unless ``aut_state_origin == "resumed"``; then it holds exactly these keys.
INHERITED_FROM_KEYS: tuple[str, ...] = ("harness_run_id", "session_id", "state_dir", "run_evidence", "report_sha256")


def empty_stamp() -> dict[str, Any]:
    """The stamp with nothing proved: every key present, every value ``None``, except ``channels`` (every channel
    ``None``) and ``diagnostics`` (empty)."""
    stamp: dict[str, Any] = dict.fromkeys(RUN_EVIDENCE_KEYS)
    stamp["channels"] = dict.fromkeys(CHANNEL_KEYS)
    stamp["diagnostics"] = {}
    return stamp


# The keys :meth:`RunEvidence.seal` sets. Counted keys are None unless the run sealed.
_COUNT_KEYS = ("sent_calls", "bound_sends", "derived_calls", "unverified_requests", "operator_injections")
# Bound origins that are VERIFIED (#1944 §Stamps), listed member by member and never derived from the enum, so a new
# InputSource member counts as unverified until someone adds it here (the utils/input_source.py convention). Every
# other bound origin (a voice turn, an origin nobody can name, any future source) counts in unverified_requests.
_VERIFIED_BOUND: frozenset[InputSource] = frozenset(
    {InputSource.SIM, InputSource.OPERATOR, InputSource.LOOP, InputSource.SELF}
)


@dataclass(frozen=True)
class NoRunEvidence:
    """A percept source built with no run evidence, and why (console talk has no report; a sub-sim outside a stamped
    run has no record). The named-reason pattern of ``loop_setup.RESPONSE_POLICY_UNSET``: ``None`` is never accepted,
    so a construction site that forgets its slot is a ``TypeError``, not a loop the stamp silently skips.
    In-process only, never persisted or sent: SHAPE-FROZEN at 1.0 (CC3), it holds one reason string."""

    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise TypeError("NoRunEvidence needs the reason the source has no run evidence")


class LoopSlot:
    """One declared loop's clean-sim slot (#1944 design item 4). The loop's setup records the value it computed
    (``loop_setup._build_sim_adapter``), with the source and executor it read it from; the seal re-reads both and ANDs
    the setup value with the re-read (a device attached mid-run unseals the clean claim). A slot the loop never
    recorded reads ``None``, so ``clean_sim`` is ``None``."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._lock = threading.Lock()
        self._recorded: bool | None = None
        self._source: Any = None
        self._executor: Any = None

    def record(self, clean_sim: bool, *, source: Any, executor: Any) -> None:
        """The loop's setup value, read once at its setup. A second record ANDs (a loop set up twice is clean only if
        both setups were)."""
        with self._lock:
            self._recorded = bool(clean_sim) if self._recorded is None else (self._recorded and bool(clean_sim))
            self._source, self._executor = source, executor

    def sealed_value(self) -> bool | None:
        """The setup value ANDed with a re-read now, or ``None`` if the loop never recorded."""
        from maxim.runtime.loop_setup import hardware_attached

        with self._lock:
            recorded, source, executor = self._recorded, self._source, self._executor
        if recorded is None:
            return None
        return recorded and getattr(source, "clean_sim", False) is True and not hardware_attached(executor)


def check_loop_slot(loop_slot: Any, *, where: str) -> LoopSlot | NoRunEvidence:
    """``loop_slot`` if it is a :class:`LoopSlot` or a :class:`NoRunEvidence`, else ``TypeError`` (``None`` included)."""
    if isinstance(loop_slot, (LoopSlot, NoRunEvidence)):
        return loop_slot
    raise TypeError(
        f"{where}(loop_slot=...) takes the run's declared LoopSlot (run_evidence.declare) or NoRunEvidence(reason), "
        f"not {loop_slot!r} (#1944 PR B2)"
    )


class RunEvidence:
    """One run's evidence record. Thread-safe: a plain ``Lock`` guards every field, no method calls another while
    holding it, and :meth:`stamp` returns a fresh copy. :meth:`seal` does its waiting (the routers', the loops'
    re-reads) outside the lock and takes it only to store the result."""

    def __init__(self) -> None:
        from maxim.models.language import call_accounting

        self._lock = threading.Lock()
        self._boot_stores_sha256: str | None = None
        # Whether the boot digest saw no entry (after the exclusions): "fresh" needs it True. None when not taken.
        self._boot_empty: bool | None = None
        # How the AUT's state began, and what a resume inherited (#1944 PR B5), set once by :meth:`record_origin`.
        self._origin_recorded = False
        self._origin: str | None = None
        self._inherited_from: dict[str, Any] | None = None
        self._end_stores_sha256: str | None = None
        # The accounting store at the run's start: the seal's window starts here, so a router built later (the run's
        # own) counts from zero.
        self._start_calls = call_accounting.snapshot()
        self._routers: dict[int, Any] = {}
        self._router_names: dict[int, str] = {}  # serial -> its role(s), for seal problems
        self._slots: dict[str, LoopSlot] = {}
        self._overlapped = False  # another run's record was live at the same time
        # Owner rule D2 (2026-12-11): a run with audio orient on is never clean. Read at the start and again at the
        # seal, so a run that turns it on or off part-way through still reads as audio orient.
        self._audio_orient = _audio_orient_on()
        self._sealed_fields: dict[str, Any] | None = None
        self._seal_problems: list[str] = []
        self._origin_classes: dict[str, int] = {}
        # Prompt answers and operator text (#1944 PR B3). ``operator_injections`` counts operator text that reached
        # the run (a delivered prompt answer, a line the operator's reader injected); ``_unverified_answers`` counts
        # answers whose source cannot be believed (a caller's handler), added to ``unverified_requests`` at the seal.
        # Either one arriving after the seal unseals the stamp (``_late_inputs``).
        self._operator_injections = 0
        self._unverified_answers = 0
        self._late_inputs = 0
        self._counts_taken = False  # the seal has read the counts: a later count is late (round-1 review, Executor 1)
        self._prompt_handler: Any = None  # the built-in handler the run built (identity), None for a caller's
        self._handler_state: tuple[Any, ...] = ()

    def capture_boot(self) -> None:
        """Digest the data home's stores now, at the run's start. A digest that cannot be taken stays ``None``
        (any ``OSError``: an unreadable entry, a symlink out of the home, a path too deep)."""
        from maxim.utils.paths import data_home
        from maxim.utils.store_digest import digest_entries, stores_entries

        try:
            entries = stores_entries(data_home())
        except OSError as e:
            logger.warning("run evidence: boot stores digest not taken (%s: %s)", type(e).__name__, e)
            return
        with self._lock:
            self._boot_stores_sha256 = digest_entries(entries)
            self._boot_empty = not entries

    def record_origin(
        self, *, adopted: bool, carried: bool, resume: dict[str, Any] | None, prior: ResumeReport | None
    ) -> None:
        """Record how the AUT's state began (``aut_state_origin``) and, for a resume, what it inherited (#1944 PR B5,
        §Round-2 folds items 2–3). Called once, after the store restore and the resume prompt's read
        (``orchestrator._inject_opening``); a second call is ignored. In precedence order:

        - ``"adopted"``: a persistent agent (``adopted``), even with a resume;
        - ``"carried"``: ``/new``'s carry of the previous run's AUT (``carried``);
        - ``"resumed"``: ``--resume-sim``, only when ``report.resume_stamp(resume)["resume_loaded"]`` is True and the
          prior report (``prior``, a ``sim_types.ResumeReport``) names its harness run and carries its own
          ``run_evidence``; then ``inherited_from`` is bound. Otherwise ``None``: a resume nothing can bind proves no
          origin;
        - ``"imported"``: the boot digest saw any store (a symlink included);
        - ``"fresh"``: the boot digest saw none.

        A boot digest that was not taken (a run no harness spawned, an unreadable store) proves neither of the last
        two, so the origin is ``None``."""
        from maxim.simulation.report import resume_stamp

        inherited: dict[str, Any] | None = None
        if adopted:
            origin: str | None = "adopted"
        elif carried:
            origin = "carried"
        elif resume is not None:
            if resume_stamp(resume)["resume_loaded"] is True:
                inherited = _inherited_from(prior, resume)
            origin = "resumed" if inherited is not None else None
        else:
            with self._lock:
                empty = self._boot_empty
            origin = None if empty is None else ("fresh" if empty else "imported")
        with self._lock:
            if self._origin_recorded:
                logger.warning("run evidence: the AUT's state origin is already recorded; a second record is ignored")
                return
            self._origin_recorded, self._origin, self._inherited_from = True, origin, inherited

    def resume_reads_clean(self) -> bool:
        """Whether the resume prompt may bind as the run's own text (§Round-2 folds item 5): the origin is
        ``"resumed"`` and the prior run's copied stamp reads sealed, a clean sim and 0 unverified requests. The
        fence re-checks the prior by id and digest regardless."""
        with self._lock:
            inherited = self._inherited_from if self._origin == "resumed" else None
        prior = inherited.get("run_evidence") if inherited is not None else None
        return (
            isinstance(prior, dict)
            and prior.get("sealed") is True
            and prior.get("clean_sim") is True
            and type(prior.get("unverified_requests")) is int
            and prior["unverified_requests"] == 0
        )

    def capture_end(self) -> None:
        """Digest the data home's stores now, as the run's end (``end_stores_sha256``): ``sim_teardown.seal_run``
        calls it after the session directory's last write other than ``report.json`` and before that write
        (§Round-3 folds item 4). Taken only for a run whose boot digest was taken (a harness's), and stamped only
        when the run sealed. A digest that cannot be taken stays ``None``."""
        from maxim.utils.paths import data_home
        from maxim.utils.store_digest import stores_digest

        with self._lock:
            if self._boot_stores_sha256 is None:
                return
        try:
            digest = stores_digest(data_home())
        except OSError as e:
            logger.warning("run evidence: end stores digest not taken (%s: %s)", type(e).__name__, e)
            return
        with self._lock:
            self._end_stores_sha256 = digest

    def bind_routers(self, **routers: Any) -> None:
        """Record the routers the run built, by role (``orchestrator._build_run_llms`` passes ``llm=`` and ``aut=``):
        the seal closes them, its window is their serials, and a sub-sim finds this record through them
        (:func:`for_router`). ``None`` is skipped (a run without an LLM). Seal problems name a router by its role,
        never by its serial: a serial counts every router the process built, so it would differ by test order."""
        bound: dict[int, Any] = {}
        names: dict[int, list[str]] = {}
        for role, router in routers.items():
            if router is None or type(getattr(router, "call_serial", None)) is not int:
                continue
            bound[router.call_serial] = router
            names.setdefault(router.call_serial, []).append(role)
        with self._lock:
            self._routers.update(bound)
            for serial, roles in names.items():
                self._router_names[serial] = "/".join(roles)
        with _LOCK:
            for serial in bound:
                _ROUTER_RECORDS[serial] = self

    def declare(self, name: str) -> LoopSlot:
        """Declare the run's loop ``name`` and return its slot. A name declared twice raises (each loop has one)."""
        with self._lock:
            if name in self._slots:
                raise ValueError(f"run evidence: loop {name!r} is already declared")
            slot = self._slots[name] = LoopSlot(name)
            return slot

    def declare_next(self, prefix: str) -> LoopSlot:
        """Declare the next loop named ``<prefix>:<n>`` (a sub-sim, which may be spawned more than once)."""
        with self._lock:
            n = 1 + sum(1 for k in self._slots if k.startswith(prefix + ":"))
            slot = self._slots[f"{prefix}:{n}"] = LoopSlot(f"{prefix}:{n}")
            return slot

    def record_prompting(self, *, tool: Any, handler: Any, builtin: bool) -> None:
        """Record the run's ``request_interaction`` tool and the handler it asks (#1944 PR B3, §Round-7 folds items 2
        and 3), by identity: ``sim_aut_build._aut_prompting`` calls this once the AUT's registry is built. ``builtin``
        is whether ``_select_aut_prompt_handler`` built the handler (False for a caller's ``prompt_handler``); only a
        built-in handler's own report of where an answer came from is believed (:meth:`record_answer`). A ``tool``
        that is not a ``RequestInteractionTool`` (none registered) records nothing for it."""
        from maxim.interactive.prompts import construction_state
        from maxim.tools.display import RequestInteractionTool

        with self._lock:
            if builtin and handler is not None:
                self._prompt_handler, self._handler_state = handler, construction_state(handler)
        if isinstance(tool, RequestInteractionTool):
            with _LOCK:
                _TOOL_RECORDS[id(tool)] = (tool, self)

    def record_answer(self, handler: Any, response: Any) -> None:
        """Count one answer the run's ``request_interaction`` tool received from ``handler`` (#1944 PR B3, §Round-4 to
        §Round-7 folds). Only the built-in handler the run recorded, still as it was built
        (``prompts.reports_its_source``), is believed: a line it READ is operator text (``operator_injections``;
        except the ``SimPromptHandler``'s, already counted when it was delivered), a DEFAULT is the run's own and is
        not counted. Any other handler, or an answer whose source is unknown, counts as unverified."""
        from maxim.interactive.prompts import AnswerSource, SimPromptHandler, reports_its_source

        with self._lock:
            recorded, state = self._prompt_handler, self._handler_state
        source = getattr(response, "answer_source", None)
        if recorded is None or handler is not recorded or not reports_its_source(handler, state):
            self._count("_unverified_answers")
        elif source is AnswerSource.STDIN:
            if type(handler) is not SimPromptHandler:
                self._count("_operator_injections")
        elif source is not AnswerSource.DEFAULT:
            self._count("_unverified_answers")

    def count_operator_injection(self) -> None:
        """Count one piece of operator text that reached the run: a prompt answer the operator's reader delivered
        (``SimPromptHandler(on_answer=)``) or a line it injected (``operator_input``). #1944 PR B3."""
        self._count("_operator_injections")

    def _count(self, field: str) -> None:
        with self._lock:
            setattr(self, field, getattr(self, field) + 1)
            if self._counts_taken:
                self._late_inputs += 1
                logger.warning("run evidence: operator text or an answer reached the run after its seal")

    def mark_overlapped(self) -> None:
        with self._lock:
            self._overlapped = True

    def seal(self, *, finish_reason: Any, writers_alive: bool, state_owed: bool, timeout_s: float) -> None:
        """Seal the run (``sim_teardown.seal_run``, after its last model call): close every run router, waiting up
        to ``timeout_s`` in all for each to go idle; take the accounting window over the run's own serials; re-read
        every declared loop; and store the stamp's sealed fields. ``sealed`` is True only if every check below
        holds; otherwise every count is None and the reasons are ``diagnostics["seal_problems"]``. Called once; a
        second call is ignored. ``state_owed``: the session's ``aut_state_owed.json`` marker exists, so a store the
        end digest should bind was never written (#1944 PR B5, §Round-3 folds item 4)."""
        import time

        from maxim.models.language import call_accounting
        from maxim.simulation.serving_provenance import finish_ok

        with self._lock:
            if self._sealed_fields is not None:
                logger.warning("run evidence: the run is already sealed; a second seal is ignored")
                return
            routers, slots, overlapped = dict(self._routers), dict(self._slots), self._overlapped
            names = dict(self._router_names)
        problems: list[str] = []
        if not finish_ok(finish_reason):
            problems.append(f"finish {finish_reason!r} is not citable")
        if writers_alive:
            problems.append("a run writer (the AUT, the DM, a registered writer) is still alive")
        if state_owed:
            problems.append("the session's AUT state is owed (aut_state_owed.json): a store was never written")
        if overlapped:
            problems.append("another run overlapped this one in this process")
        if not routers:
            problems.append("no run router was bound")
        # A run already unsealed (a writer still alive after the join ceiling, typically stuck in the very dispatch
        # the wait would sit on) only needs its routers closed: no wait, so teardown never spends the full timeout on
        # a seal that is lost anyway.
        end_by = time.monotonic() + (0.0 if problems else timeout_s)
        for serial, router in sorted(routers.items(), key=lambda item: names[item[0]]):
            seal = getattr(router, "seal", None)
            if not callable(seal):
                problems.append(f"the {names[serial]} router cannot be sealed")
            elif not seal(max(0.0, end_by - time.monotonic())):
                problems.append(f"the {names[serial]} router still had a dispatch pending at the seal")
        window, delta_problems = call_accounting.delta(self._start_calls, call_accounting.snapshot())
        problems += delta_problems
        counts, origin_classes = _window_counts(window, names, problems)
        with self._lock:  # from here on a count is late, even before ``_sealed_fields`` is stored
            self._counts_taken = True
            counts["unverified_requests"] += self._unverified_answers
            counts["operator_injections"] = self._operator_injections
        loops = {name: slot.sealed_value() for name, slot in sorted(slots.items())}
        clean = None if not loops or any(v is None for v in loops.values()) else all(loops.values())
        if self._audio_orient or _audio_orient_on():
            # Forced, and read independently of every bridge flag (an audio-orient composite binds SIM, and its
            # loop records nothing, which alone would give None): owner rule D2, #1944 §Carry-over from PR A.
            logger.warning("run evidence: audio orient is on, so the run is not a clean sim")
            clean = False
        sealed = not problems
        fields: dict[str, Any] = {"sealed": sealed, "clean_sim": clean, "loops": loops}
        fields.update(counts if sealed else dict.fromkeys(_COUNT_KEYS))
        if problems:
            logger.warning("run evidence: the run is not sealed: %s", "; ".join(problems))
        with self._lock:
            self._sealed_fields, self._seal_problems, self._origin_classes = fields, problems, origin_classes

    def stamp(self) -> dict[str, Any]:
        """The ``run_evidence`` dict for a report build: :func:`empty_stamp` plus what this record has proved."""
        stamp = empty_stamp()
        with self._lock:
            stamp["boot_stores_sha256"] = self._boot_stores_sha256
            stamp["aut_state_origin"] = self._origin
            stamp["inherited_from"] = copy.deepcopy(self._inherited_from)
            if self._sealed_fields is not None:
                stamp.update({k: (dict(v) if isinstance(v, dict) else v) for k, v in self._sealed_fields.items()})
                stamp["diagnostics"]["seal_problems"] = list(self._seal_problems)
                if self._late_inputs:  # what the seal counted is no longer the whole run (#1944 PR B3)
                    stamp.update({"sealed": False, **dict.fromkeys(_COUNT_KEYS)})
                    stamp["diagnostics"]["seal_problems"].append(
                        f"{self._late_inputs} operator input(s) or answer(s) reached the run after its seal"
                    )
                # Each origin class's count over the run's serials (``bound:<source>``, ``derived``, ``unmarked``):
                # a reader can see which class made a row unverified. Diagnostics only, never a fence key.
                stamp["diagnostics"]["origin_classes"] = dict(self._origin_classes)
            if stamp["sealed"] is True:  # the end digest binds a sealed end only (#1944 PR B5)
                stamp["end_stores_sha256"] = self._end_stores_sha256
        return stamp


def _window_counts(
    window: dict[int, Any], run_names: dict[int, str], problems: list[str]
) -> tuple[dict[str, Any], dict[str, int]]:
    """The sealed counts over the run's own serials in ``window``, and each origin class's count, appending to ``problems`` what makes them
    untrustworthy: a router outside the run that dispatched in the window (its calls cannot be attributed), an
    unbalanced run router (a dispatch started without a terminal outcome), or a broken closed accounting."""
    from maxim.models.language import call_accounting

    for serial, r in sorted(window.items()):
        if serial not in run_names and r["counts"].get("started", 0):
            problems.append(
                f"router {serial}, not this run's, dispatched {r['counts']['started']} call(s) in its window"
            )
    own = {s: r for s, r in window.items() if s in run_names}
    for serial, r in sorted(own.items(), key=lambda item: run_names[item[0]]):
        problems += [
            p.replace(f"router {serial}:", f"the {run_names[serial]} router:", 1)
            for p in call_accounting.check_balanced({serial: r})
        ]
    origins: dict[str, int] = {}
    for r in own.values():
        for k, n in r.get("origins", {}).items():
            origins[k] = origins.get(k, 0) + n
    sent = sum(r["counts"].get("started", 0) for r in own.values())
    bound = sum(n for k, n in origins.items() if k.startswith(call_accounting.BOUND_PREFIX))
    derived = origins.get(call_accounting.DERIVED_CLASS, 0)
    unmarked = origins.get(call_accounting.UNMARKED_CLASS, 0)
    # A tripwire, not evidence: record_start bumps "started" and exactly one origin class under the same lock, so this
    # holds by construction. check_balanced (above) is what proves every started dispatch reached an outcome.
    if sent != bound + derived + unmarked:
        problems.append(
            f"closed accounting fails: {sent} sent != {bound} bound + {derived} derived + {unmarked} unmarked"
        )
    verified = {call_accounting.BOUND_PREFIX + source.value for source in _VERIFIED_BOUND}
    unverified_bound = sum(
        n for k, n in origins.items() if k.startswith(call_accounting.BOUND_PREFIX) and k not in verified
    )
    counts = {
        "sent_calls": sent,
        "bound_sends": bound,
        "derived_calls": derived,
        "unverified_requests": unverified_bound + unmarked,
    }
    return counts, dict(sorted(origins.items()))


def _inherited_from(prior: Any, resume: dict[str, Any]) -> dict[str, Any] | None:
    """``inherited_from`` for a resume that loaded (§Final stamp names): the prior report's harness run id, its
    session id, the state directory the stores were restored from, the prior's own ``run_evidence`` copied whole, and
    the SHA-256 of the exact bytes the resume parsed. ``None`` when the prior cannot be bound: no report read, no
    harness run id, no session id, or no ``run_evidence`` of its own (a report written before #1944 PR B)."""
    from maxim.simulation.sim_types import ResumeReport

    if type(prior) is not ResumeReport:
        return None
    provenance = prior.data.get("provenance")
    provenance = provenance if isinstance(provenance, dict) else {}
    harness_run_id, session_id = provenance.get("harness_run_id"), prior.data.get("session_id")
    prior_evidence = provenance.get("run_evidence")
    if not (isinstance(harness_run_id, str) and harness_run_id and isinstance(session_id, str) and session_id):
        return None
    if not isinstance(prior_evidence, dict):
        return None
    return {
        "harness_run_id": harness_run_id,
        "session_id": session_id,
        "state_dir": resume.get("state_dir"),
        "run_evidence": copy.deepcopy(prior_evidence),
        "report_sha256": prior.sha256,
    }


def _audio_orient_on() -> bool:
    """``MAXIM_SIM_AUDIO_ORIENT``, through the one reader the orchestrator's wiring uses."""
    from maxim.simulation.audio_orient_wiring import audio_orient_enabled

    return audio_orient_enabled()


_LOCK = threading.Lock()
_TOKENS = itertools.count(1)
_RECORDS: dict[int, RunEvidence] = {}
_ROUTER_RECORDS: dict[int, RunEvidence] = {}  # router serial -> the record of the run that built it
# id(tool) -> (the run's own request_interaction tool, its run's record). The tool is held, so its id is never reused
# while the entry lives; ``release`` drops it (#1944 PR B3).
_TOOL_RECORDS: dict[int, tuple[Any, RunEvidence]] = {}


def begin(*, harness_run: bool) -> int:
    """Start a run's record and return its token. ``harness_run``: a harness spawned this run, so its boot digest is
    taken now; otherwise it stays ``None``. A record live at the same time as another marks both overlapped, so
    neither can seal (their routers' windows overlap)."""
    record = RunEvidence()
    if harness_run:
        record.capture_boot()
    with _LOCK:
        token = next(_TOKENS)
        live = list(_RECORDS.values())
        _RECORDS[token] = record
    for other in live:
        other.mark_overlapped()
    if live:
        record.mark_overlapped()
    return token


def lookup(token: Any) -> RunEvidence | None:
    """The record ``token`` names, or None (released, never begun, or not a token)."""
    if type(token) is not int:
        return None
    with _LOCK:
        return _RECORDS.get(token)


def stamp_for(token: Any) -> dict[str, Any]:
    """The stamp for ``token``'s record, or :func:`empty_stamp` when there is none."""
    record = lookup(token)
    return record.stamp() if record is not None else empty_stamp()


def for_start(start_provenance: dict[str, Any] | None) -> RunEvidence | None:
    """The record of the run whose start provenance is ``start_provenance``, or None."""
    from maxim.simulation.report import RUN_EVIDENCE_TOKEN_KEY

    return lookup((start_provenance or {}).get(RUN_EVIDENCE_TOKEN_KEY))


def for_router(router: Any) -> RunEvidence | None:
    """The record of the live run that built ``router``, or None (a router no run bound, or its run released)."""
    serial = getattr(router, "call_serial", None)
    if type(serial) is not int:
        return None
    with _LOCK:
        return _live(_ROUTER_RECORDS.get(serial))


def _live(record: RunEvidence | None) -> RunEvidence | None:
    """``record`` if its run is still live (not released), else None. Call with ``_LOCK`` held."""
    return record if record is not None and any(r is record for r in _RECORDS.values()) else None


def for_interaction_tool(tool: Any) -> RunEvidence | None:
    """The live record of the run whose OWN ``request_interaction`` tool is ``tool`` (this exact instance, recorded by
    :meth:`RunEvidence.record_prompting`), or None: a tool a caller registered or built is not the run's (#1944 PR
    B3, §Round-7 folds item 1)."""
    with _LOCK:
        entry = _TOOL_RECORDS.get(id(tool))
        return _live(entry[1]) if entry is not None and entry[0] is tool else None


def release(token: Any) -> None:
    """Drop ``token``'s record (the run's last save is done), and its routers' entries. Unknown tokens are ignored."""
    if type(token) is not int:
        return
    with _LOCK:
        record = _RECORDS.pop(token, None)
        if record is not None:
            for serial in [s for s, r in _ROUTER_RECORDS.items() if r is record]:
                del _ROUTER_RECORDS[serial]
            for key in [k for k, (_, r) in _TOOL_RECORDS.items() if r is record]:
                del _TOOL_RECORDS[key]
