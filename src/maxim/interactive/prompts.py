"""Universal prompt protocol — types, request/response, and handler ABC.

Every user interaction in Maxim flows through this protocol:
DM encounter choices, architect interviews, freeform agent chat,
confirmation dialogs, numeric inputs, and ratings.

The protocol separates *what* the system asks (PromptRequest) from
*how* it's rendered (PromptHandler), enabling the same interaction
logic to work across rich terminal UI, plain stdin, Python callbacks,
replay from JSONL, and non-interactive defaults.
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from maxim.utils.cancellation import interruptible
from maxim.utils.input_source import InputSource

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


class PromptType(Enum):
    """Prompt types for interactive use cases.

    Only types with production callers are included. Add new types
    WITH a production caller in the same commit — don't add types
    without callers (0.3.1 cleanup removed SHORT_TEXT, LONG_TEXT,
    NUMERIC, RATING for this reason).
    """

    SINGLE_CHOICE = "single_choice"  # Pick one from a list
    MULTI_CHOICE = "multi_choice"  # Pick N from a list
    CONFIRM = "confirm"  # Yes/No
    FREEFORM = "freeform"  # Unprompted user input (agent chat)


@dataclass(frozen=True)
class PromptRequest:
    """What the system wants from the user.

    Frozen for hashability/safety.
    """

    prompt_type: PromptType
    question: str
    options: tuple[str, ...] | None = None
    default: str | None = None
    timeout_sec: float = 300.0


class AnswerSource(str, Enum):
    """Where a prompt's answer came from (#1944 PR B3), as the built-in handler that read it reports it.

    ``STDIN``: a line was read (a person's, or text piped in); ``DEFAULT``: nothing was read (end of input, a
    timeout, a stop, or :class:`NonInteractiveHandler`'s fixed answer); ``UNKNOWN``: the handler did not say (a
    callback, a caller's own handler). A run's evidence trusts the report only from a built-in handler it recorded
    (``simulation/run_evidence.py::RunEvidence.record_answer``); anything else is UNKNOWN whatever it claims."""

    STDIN = "stdin"
    DEFAULT = "default"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class PromptResponse:
    """What the user responded. In-process only: a return value from a handler to its caller, never persisted or
    sent, so CC3 does not apply; a new field takes a default, as ``answer_source`` does.

    ``answer_source`` (#1944 PR B3) defaults to UNKNOWN, so a response built without it fails closed."""

    value: str | list[str]
    timed_out: bool = False
    was_default: bool = False
    elapsed_s: float = 0.0
    answer_source: AnswerSource = AnswerSource.UNKNOWN


# ---------------------------------------------------------------------------
# Handler ABC
# ---------------------------------------------------------------------------


class PromptHandler(ABC):
    """How prompts are delivered and responses collected.

    Subclass this to implement a new rendering backend (rich, web, etc.).
    """

    @abstractmethod
    def prompt(self, request: PromptRequest) -> PromptResponse:
        """Present prompt to user and collect response."""


# ---------------------------------------------------------------------------
# Built-in handlers
# ---------------------------------------------------------------------------


class PlainPromptHandler(PromptHandler):
    """Bare print() + input() handler.  Works everywhere.

    This is the fallback when rich is not installed, stdout is not a TTY,
    or the user explicitly disables the display.
    """

    def prompt(self, request: PromptRequest) -> PromptResponse:
        start = time.time()

        # Display the question
        print(f"\n  {request.question}")

        # Display options for choice types
        if request.options and request.prompt_type in (
            PromptType.SINGLE_CHOICE,
            PromptType.MULTI_CHOICE,
        ):
            for i, opt in enumerate(request.options, 1):
                print(f"    {i}. {opt}")

        # Display default and timeout
        parts = []
        if request.default:
            parts.append(f"default: {request.default}")
        if request.timeout_sec < 300:
            parts.append(f"timeout: {request.timeout_sec:.0f}s")
        if parts:
            print(f"  [{', '.join(parts)}]")

        # Collect input. The source is read from the raw line, before ``strip()`` (#1944 PR B3): ``readline()``
        # returns "" only at end of input (nothing read: DEFAULT); any other line, an empty one included, was read
        # (STDIN; counting an empty line is an overcount, which fails closed).
        print("  > ", end="", flush=True)
        response = None
        timed_out = False
        source = AnswerSource.DEFAULT

        try:
            import select

            with interruptible():  # a stop signal wakes the read (#1344); the loop then yields at its next tick
                ready, _, _ = select.select([sys.stdin], [], [], request.timeout_sec)
                raw = sys.stdin.readline() if ready else None
            if not ready:
                timed_out = True
                print("(timed out)")
            elif raw:
                response, source = raw.strip(), AnswerSource.STDIN
        except KeyboardInterrupt:
            timed_out = True
        except (ImportError, OSError):
            try:
                with interruptible():
                    response = input()
                source = AnswerSource.STDIN  # input() returned a line ("" is an empty line; end of input raises)
            except (EOFError, KeyboardInterrupt):
                timed_out = True

        elapsed = time.time() - start

        if not response or timed_out:
            response = request.default or ""

        # Map numbered choice to option text
        if request.options and response.isdigit():
            idx = int(response) - 1
            if 0 <= idx < len(request.options):
                response = request.options[idx]

        # Handle multi-choice (comma-separated)
        if request.prompt_type == PromptType.MULTI_CHOICE and isinstance(response, str):
            values = [v.strip() for v in response.split(",") if v.strip()]
            return PromptResponse(
                value=values,
                timed_out=timed_out,
                was_default=timed_out or not response,
                elapsed_s=elapsed,
                answer_source=source,
            )

        return PromptResponse(
            value=response or "",
            timed_out=timed_out,
            was_default=timed_out or not response,
            elapsed_s=elapsed,
            answer_source=source,
        )


class RichPromptHandler(PromptHandler):
    """Rich-based prompt handler with styled panels and tables.

    Falls back to PlainPromptHandler if rich is not available.
    """

    def __init__(self) -> None:
        self._fallback = PlainPromptHandler()
        try:
            from rich.console import Console

            self._console = Console()
            self._rich_available = True
        except ImportError:
            self._console = None
            self._rich_available = False

    def prompt(self, request: PromptRequest) -> PromptResponse:
        if not self._rich_available:
            return self._fallback.prompt(request)

        start = time.time()

        # Build display
        if request.prompt_type == PromptType.CONFIRM:
            return self._prompt_confirm(request, start)
        elif request.prompt_type in (PromptType.SINGLE_CHOICE, PromptType.MULTI_CHOICE):
            return self._prompt_choice(request, start)
        else:
            return self._prompt_text(request, start)

    def _prompt_confirm(self, request: PromptRequest, start: float) -> PromptResponse:
        from rich.prompt import Confirm

        try:
            default_bool = request.default and request.default.lower() in ("y", "yes", "true")
            with interruptible():  # a stop signal wakes the read (#1344); the loop then yields at its next tick
                result = Confirm.ask(f"  {request.question}", default=default_bool)
            elapsed = time.time() - start
            # A returned ask read a line (Enter on the default included: an overcount, which fails closed, #1944 B3)
            return PromptResponse(value="yes" if result else "no", elapsed_s=elapsed, answer_source=AnswerSource.STDIN)
        except (EOFError, KeyboardInterrupt):
            return PromptResponse(value=request.default or "no", timed_out=True, answer_source=AnswerSource.DEFAULT)

    def _prompt_choice(self, request: PromptRequest, start: float) -> PromptResponse:
        from rich.panel import Panel
        from rich.table import Table

        # Show options as a rich table
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_column("", style="bold cyan")
        table.add_column("")
        if request.options:
            for i, opt in enumerate(request.options, 1):
                table.add_row(f"  {i}.", opt)

        self._console.print(
            Panel(
                table,
                title=f"[bold]{request.question}[/bold]",
                border_style="blue",
            )
        )

        # Collect input
        try:
            from rich.prompt import Prompt

            with interruptible():
                choice_str = Prompt.ask(
                    "  Choose",
                    default=request.default or (request.options[0] if request.options else ""),
                )
            source = AnswerSource.STDIN
        except (EOFError, KeyboardInterrupt):
            choice_str = request.default or ""
            source = AnswerSource.DEFAULT

        elapsed = time.time() - start

        # Map number to option
        if request.options and choice_str.isdigit():
            idx = int(choice_str) - 1
            if 0 <= idx < len(request.options):
                choice_str = request.options[idx]

        if request.prompt_type == PromptType.MULTI_CHOICE:
            values = [v.strip() for v in choice_str.split(",") if v.strip()]
            return PromptResponse(value=values, elapsed_s=elapsed, answer_source=source)

        return PromptResponse(value=choice_str, elapsed_s=elapsed, answer_source=source)

    def _prompt_text(self, request: PromptRequest, start: float) -> PromptResponse:
        from rich.prompt import Prompt

        try:
            with interruptible():
                result = Prompt.ask(f"  {request.question}", default=request.default or "")
            source = AnswerSource.STDIN
        except (EOFError, KeyboardInterrupt):
            result = request.default or ""
            source = AnswerSource.DEFAULT

        elapsed = time.time() - start
        return PromptResponse(value=result, elapsed_s=elapsed, answer_source=source)


class CallbackPromptHandler(PromptHandler):
    """Delegates prompts to a user-provided Python callback.

    Used by the Python API so programmatic users can handle prompts
    without terminal interaction.

    Example::

        def my_handler(request: PromptRequest) -> str:
            if request.prompt_type == PromptType.SINGLE_CHOICE:
                return request.options[0]
            return request.default or ""

        handler = CallbackPromptHandler(my_handler)
    """

    def __init__(self, callback: Callable[[PromptRequest], str | list[str] | None]) -> None:
        self._callback = callback

    def prompt(self, request: PromptRequest) -> PromptResponse:
        start = time.time()
        try:
            result = self._callback(request)
        except Exception as e:
            log.warning("Callback prompt handler failed: %s", e)
            result = None

        elapsed = time.time() - start

        if result is None:
            result = request.default or ""

        return PromptResponse(
            value=result,
            was_default=result == request.default,
            elapsed_s=elapsed,
        )


class NonInteractiveHandler(PromptHandler):
    """Returns defaults immediately.  For CI, headless, and automated runs."""

    def prompt(self, request: PromptRequest) -> PromptResponse:
        value = request.default or ""
        if request.prompt_type == PromptType.MULTI_CHOICE:
            # Return first option as list, or empty list
            if request.options:
                value = [request.options[0]]
            else:
                value = []
        elif request.prompt_type == PromptType.CONFIRM:
            value = request.default or "no"
        return PromptResponse(value=value, was_default=True, answer_source=AnswerSource.DEFAULT)


class SimPromptHandler(PromptHandler):
    """Prompt handler that coordinates with the sim stdin reader thread.

    Instead of reading stdin directly (which would fight with the
    ``sim.stdin`` reader thread), this handler posts a pending prompt
    and blocks until the stdin reader forwards the user's response.

    The stdin reader checks ``has_pending_prompt`` each iteration.
    When a prompt is pending, the next line of user input is forwarded
    via ``deliver_response()`` instead of being processed as a command.
    """

    def __init__(
        self, stop_event: threading.Event | None = None, *, on_answer: Callable[[], None] | None = None
    ) -> None:
        self._pending: PromptRequest | None = None
        self._response_queue: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        self._stop_event = stop_event
        # Called once per delivered answer (#1944 PR B3): the run's evidence counts it in ``operator_injections``
        # (``orchestrator._select_aut_prompt_handler`` passes ``RunEvidence.count_operator_injection``). Counted at
        # delivery, so both readers (``operator_input._process_line``, ``stdin_lines.read_operator_lines``) and every
        # sink (``request_interaction``, the DM's choice and its ``[Player says: ...]``) are covered once.
        self._on_answer = on_answer

    @property
    def has_pending_prompt(self) -> bool:
        """True when a tool is waiting for user input."""
        with self._lock:
            return self._pending is not None

    @property
    def pending_display_text(self) -> str:
        """The prompt text to show in the display/terminal."""
        with self._lock:
            if self._pending is None:
                return ""
            lines = [self._pending.question]
            if self._pending.options:
                for i, opt in enumerate(self._pending.options, 1):
                    lines.append(f"  [{i}] {opt}")
            return "\n".join(lines)

    def deliver_response(self, text: str, *, count: bool = True) -> None:
        """Called by the stdin reader to forward user input to the blocked tool. ``count=False``: the caller already
        counted the line (``operator_input._process_line`` counts every line it takes, #1944 PR B3)."""
        if count and self._on_answer is not None:
            self._on_answer()
        self._response_queue.put(text)

    def prompt(self, request: PromptRequest) -> PromptResponse:
        """Post the prompt and wait for the raw stdin reader to deliver a response.

        The raw terminal stdin reader (``stdin_reader_raw`` in simulation/tty_stdin.py)
        renders the question + typed characters inside the Live panel via
        ``display.set_prompt()``. No Live pause needed — the reader handles
        echo suppression via termios and renders in-panel. This method just
        posts ``_pending`` so the reader knows to show the question and
        forward the next Enter-delimited line via ``deliver_response()``.
        """
        start = time.time()

        # Log the question in the agent log panel
        try:
            from maxim.simulation.sim_logger import _emit

            _emit(f"  Agent asks: {request.question}", "choice")
            if request.options:
                for i, opt in enumerate(request.options, 1):
                    _emit(f"    [{i}] {opt}", "choice")
        except Exception:
            pass

        # Mark prompt as pending — the raw stdin reader will see this,
        # show the question in the display's input panel, and forward
        # the user's typed response via deliver_response().
        with self._lock:
            self._pending = request

        # Trigger an immediate display update so the question appears
        try:
            from maxim.simulation.sim_logger import get_active_display

            display = get_active_display()
            if display is not None:
                prompt_text = self.pending_display_text + "\n\n> "
                display.set_prompt(prompt_text)
                display.set_urgent(True)
        except Exception:
            pass

        response = request.default or ""
        try:
            # Wait for the raw stdin reader to forward the user's response.
            deadline = time.time() + request.timeout_sec
            while True:
                remaining = deadline - time.time()
                if remaining <= 0:
                    # Drain stale input so the next prompt doesn't
                    # receive a response meant for this one.
                    while not self._response_queue.empty():
                        try:
                            self._response_queue.get_nowait()
                        except queue.Empty:
                            break
                    elapsed = time.time() - start
                    return PromptResponse(
                        value=request.default or "",
                        timed_out=True,
                        was_default=True,
                        elapsed_s=elapsed,
                        answer_source=AnswerSource.DEFAULT,
                    )
                if self._stop_event is not None and self._stop_event.is_set():
                    while not self._response_queue.empty():
                        try:
                            self._response_queue.get_nowait()
                        except queue.Empty:
                            break
                    elapsed = time.time() - start
                    return PromptResponse(
                        value=request.default or "",
                        timed_out=True,
                        was_default=True,
                        elapsed_s=elapsed,
                        answer_source=AnswerSource.DEFAULT,
                    )
                try:
                    response = self._response_queue.get(timeout=min(remaining, 0.5))
                except queue.Empty:
                    continue

                elapsed = time.time() - start

                # Resolve numbered choice to option text
                if request.options and response.isdigit():
                    idx = int(response) - 1
                    if 0 <= idx < len(request.options):
                        response = request.options[idx]

                # Log the response
                try:
                    _emit(f"You answered: {response}", "user")
                except Exception:
                    pass

                return PromptResponse(value=response, elapsed_s=elapsed, answer_source=AnswerSource.STDIN)
        finally:
            with self._lock:
                self._pending = None
            # Reset the display prompt back to the normal input indicator
            try:
                from maxim.simulation.sim_logger import get_active_display

                display = get_active_display()
                if display is not None:
                    display.set_prompt("> ")
                    display.set_urgent(False)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


_VALID_MODES = frozenset({"auto", "rich", "plain", "non-interactive", "callback"})


def create_handler(
    mode: str = "auto",
    callback: Callable | None = None,
) -> PromptHandler:
    """Create the appropriate PromptHandler based on mode.

    Args:
        mode: One of "auto", "rich", "plain", "non-interactive", "callback".
        callback: Required if mode is "callback".

    Returns:
        A PromptHandler instance.

    Raises:
        ValueError: If *mode* is not one of the recognised values.
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"Unknown prompt handler mode {mode!r}. Valid modes: {', '.join(sorted(_VALID_MODES))}")

    if mode == "callback":
        if callback is None:
            raise ValueError("callback mode requires a callback function")
        handler = CallbackPromptHandler(callback)
        log.info("PromptHandler: CallbackPromptHandler (mode=callback)")
        return handler

    if mode == "non-interactive":
        log.info("PromptHandler: NonInteractiveHandler (mode=non-interactive)")
        return NonInteractiveHandler()

    if mode == "plain":
        log.info("PromptHandler: PlainPromptHandler (mode=plain)")
        return PlainPromptHandler()

    if mode == "rich":
        handler = RichPromptHandler()
        if not handler._rich_available:
            log.warning("Rich not available, falling back to plain prompt handler")
            return PlainPromptHandler()
        log.info("PromptHandler: RichPromptHandler (mode=rich)")
        return handler

    # Auto mode: rich if available + TTY, else plain
    is_tty = sys.stdout.isatty()
    if is_tty:
        try:
            handler = RichPromptHandler()
            if handler._rich_available:
                log.info("PromptHandler: RichPromptHandler (mode=auto, tty=True)")
                return handler
        except Exception:
            pass

    log.info("PromptHandler: PlainPromptHandler (mode=auto, tty=%s)", is_tty)
    return PlainPromptHandler()


def no_person_to_ask() -> bool:
    """True when no person can answer a gating prompt: the run is non-interactive (``--interactive false``, the sim
    logger's ``InteractiveMode.OFF``). The one copy of "nobody can answer" (#1944): ``loop_state.no_person_to_ask``,
    :func:`handler_for_interactive_mode` and :func:`refuses_unanswered` read it."""
    from maxim.simulation.sim_logger import InteractiveMode, get_interactive_mode

    return get_interactive_mode() is InteractiveMode.OFF


def typed_at_terminal() -> bool:
    """Whether a person can type at the local terminal: stdin is a TTY. The ONE "a person typed this" predicate
    (#1944, #1342 item 2). Its readers:

    - the sim's operator input (``simulation/operator_input.py``): the ``origin=OPERATOR`` stamp on the operator's
      own text (``/new``'s goal, a free line), either reader, and the speculative-prefetch mark
      (``ConversationalSource.inject_typed_line``), typed AND interactive mode ON (the interactive chat). The raw
      reader (interactive mode ON) runs only on a TTY and falls back to the line reader on a piped or redirected
      stdin (``tty_stdin.stdin_reader_raw``), so a TTY is what makes either reader a typed channel; interactive
      mode alone is not;
    - the embodied runtime's console reader (``InputHandlerMixin._start_cli_listener``), which starts only on one;
    - ``loop_state.typed_channel_attached`` (the voice ceiling's typed channel), which ALSO accepts an attached
      display and requires interactive mode: a different question, built on this one.

    Fail-closed: a missing, closed or detached stdin is no typed channel. Accepted residual: a pty wrapper satisfies
    ``isatty()``, so a program driving the chat through a pty counts as typed; the same accepted class as the
    ``maxim llm reap`` TTY gate."""
    isatty = getattr(sys.stdin, "isatty", None)
    try:
        return bool(callable(isatty) and isatty())
    except (ValueError, OSError):  # a closed or detached stdin is no typed channel
        return False


def stdin_origin(at_terminal: bool, *, typed: InputSource | None) -> InputSource | None:
    """The origin a line read from stdin binds (#1944 PR B3; owner decision 2026-12-15): ``typed`` when a person
    typed it at a terminal (``at_terminal``: :func:`typed_at_terminal`), else UNKNOWN, since piped or redirected text
    is neither the sim's nor a verified person's. The one rule for both readers that hand a stdin line to the AUT:
    the operator's (``typed=OPERATOR``) and the DM's player answers (``typed=None``, the bridge's own: in-fiction
    speech never binds OPERATOR, #1944)."""
    return typed if at_terminal else InputSource.UNKNOWN


def answers_nothing(handler: PromptHandler | None) -> bool:
    """True when ``handler`` cannot collect a person's answer: there is none, or it is the
    :class:`NonInteractiveHandler`, which returns defaults (#1944)."""
    return handler is None or isinstance(handler, NonInteractiveHandler)


def refuses_unanswered(*, critical: bool, approval_exempt: bool) -> bool:
    """Whether a request nobody answered is REFUSED rather than answered by its default (#1944, owner decisions
    D4b/A, 2026-12-11): a critical request (a plan approval, a safety or autonomy escalation), with no person to
    ask (:func:`no_person_to_ask`), unless the run is approval-exempt. ``RequestInteractionTool`` applies it at every exit where
    no answer came (no handler, the non-interactive handler, a handler that raised, a timeout)."""
    return critical and no_person_to_ask() and approval_exempt is not True


def handler_for_interactive_mode() -> PromptHandler:
    """The prompt handler the run's interactive mode allows (#1944, owner decision D4, 2026-12-11).

    ``InteractiveMode.OFF`` (``--interactive false``, :func:`no_person_to_ask`) gets :class:`NonInteractiveHandler`,
    which returns defaults and never reads stdin; ON and AUTO get ``create_handler("auto")``. A caller that brings
    its own handler passes it instead of calling this."""
    if no_person_to_ask():
        log.info("PromptHandler: NonInteractiveHandler (interactive mode off)")
        return NonInteractiveHandler()
    return create_handler("auto")


# The built-in handlers whose ``answer_source`` a run's evidence trusts (#1944 PR B3, approach note §Round-6 folds
# item 1), matched by EXACT type, never ``isinstance``: a subclass is a caller's handler. Every function and property
# of each class (``prompt``, Rich's ``_prompt_*`` helpers, the SimPromptHandler's ``deliver_response``) is captured
# here, at import, so a class whose method was replaced later is not trusted either (round-1 review, Executor 2).
_SOURCE_REPORTING: tuple[type[PromptHandler], ...] = (
    NonInteractiveHandler,
    PlainPromptHandler,
    RichPromptHandler,
    SimPromptHandler,
)


def _own_methods(cls: type) -> dict[str, object]:
    return {name: value for name, value in vars(cls).items() if callable(value) or isinstance(value, property)}


_OWN_METHODS = {cls: _own_methods(cls) for cls in _SOURCE_REPORTING}


def construction_state(handler: PromptHandler) -> tuple[object, ...]:
    """The instance state a built-in handler's answers rely on, captured when the run records the handler and
    compared by identity at each answer (:func:`reports_its_source`): a :class:`RichPromptHandler` hands off to its
    internal :class:`PlainPromptHandler` and its console, and a :class:`SimPromptHandler` counts each delivery through
    ``_on_answer`` and reads answers from ``_response_queue`` (round-1 review, Executor 3), so a swapped one is no
    longer the handler recorded. The others keep no such state."""
    if type(handler) is RichPromptHandler:
        return (handler._fallback, handler._console, handler._rich_available)
    if type(handler) is SimPromptHandler:
        return (handler._on_answer, handler._response_queue)
    return ()


def reports_its_source(handler: object, state: tuple[object, ...]) -> bool:
    """Whether ``handler``'s ``answer_source`` can be believed (#1944 PR B3, §Round-6 folds item 1, §Round-7 folds
    item 2): its type is exactly one of the built-in handlers, its class still has every method it had at import, no
    instance attribute shadows any of the class's methods, and its construction state (:func:`construction_state`)
    is ``state``, element by element. A :class:`RichPromptHandler`'s internal fallback must pass the same check (it
    answers every prompt when ``rich`` is missing). Anything else is a caller's handler, whatever it reports.
    ``state`` is what the run recorded when it built the handler; whether this is the handler it built is the
    caller's check (identity)."""
    cls = type(handler)
    if cls not in _OWN_METHODS or _own_methods(cls) != _OWN_METHODS[cls]:
        return False
    if any(callable(getattr(cls, name, None)) for name in vars(handler)):
        return False
    now = construction_state(handler)  # type: ignore[arg-type]
    if len(now) != len(state) or any(a is not b for a, b in zip(now, state)):
        return False
    if cls is RichPromptHandler:
        return type(now[0]) is PlainPromptHandler and reports_its_source(now[0], ())
    return True
