"""The loop's mode (#963) and the tool roster the model is shown, moved out of ``runtime/loop_state.py`` (B2 #1352).

ONE operational-mode reader (``operational_mode``) and the run mode for lifecycle only (``run_mode``);
``scripts/lint_loop_mode_reads.py`` (CI) holds every other read of the mode in the loop's modules to these.
``advertisable_tools`` is the roster filter both the prompt and the same-tool cap's note use. ``loop_state``
re-exports all three under their old names.
"""

from __future__ import annotations

from typing import Any

from maxim.modes.definitions import DEFAULT_RUN_MODE


def run_mode(state: Any) -> str | None:
    """The loop state's RUN mode, raw: ``state.data["mode"]`` when it is a non-empty string, else None.

    NOT the operational mode: a capability decision, or anything the model is shown, reads ``operational_mode``.
    The run mode serves the lifecycle reads only (``shutdown_requested``, ``seed_runtime_run_mode``) and the loop's
    mode source (``loop_setup._prepare_executor``), which the executor normalises."""
    mode = state.data.get("mode")
    return mode if isinstance(mode, str) and mode else None


def operational_mode(executor: Any, state: Any) -> str:
    """THE operational mode of the loop (#963): what the prompt roster, the context prompt, the Default Network,
    a tool's follow-up (its type and mode), the audit and the minimal context read -- the same value dispatch
    enforces, because both come from ``Executor.effective_operational_mode()`` (the operator's grant, else the
    loop's run mode through its mode source, never empty). With no executor, or one with neither a grant nor a mode
    source, it is the run mode, else ``DEFAULT_RUN_MODE`` (``observe``).

    The grant is a FLOOR as well as a ceiling (#922): it replaces the run mode whether it lowers the capability
    (``--operational-mode passive`` over a ``live`` run) or raises it (``active`` over ``observe``).

    Call it per use; never cache it (on ``ctrl`` or anywhere): the grant and the run mode can change between ticks.
    Raises ``TypeError`` when the executor gives anything but a string or None (a stand-in executor must be
    ``spec=Executor`` and say what it returns), and ``ValueError`` when it gives ``""``: ``Executor`` never does
    (it refuses an empty grant and maps a mode source's ``""`` to ``DEFAULT_RUN_MODE``), so an empty mode is a
    broken stand-in, not a mode the prompt and dispatch may read (D9, B2 #1352)."""
    mode = executor.effective_operational_mode() if executor is not None else None
    if mode is None:
        return run_mode(state) or DEFAULT_RUN_MODE
    if not isinstance(mode, str):
        raise TypeError(f"effective_operational_mode() returned {type(mode).__name__}, not str or None")
    if not mode:
        raise ValueError("effective_operational_mode() returned an empty mode; Executor never does")
    return mode


def advertisable_tools(tools: Any, executor: Any | None, autonomy_controller: Any | None) -> list[str]:
    """The tools the model may be shown: only what will be let through.

    A hard allow/deny list (``tools.allow``/``tools.deny``) used to gate at dispatch only, so the model kept
    seeing, and choosing, tools that could only ever answer with a denial (bugs ledger D82): ``executor.permits``.
    An autonomy hard forbid is the same class (#1412, Console Talk offered ``bash`` and then refused it):
    ``AutonomyController.forbids_tool``, the static ``SafetyConstraints.forbidden_tools``, never the moment's pause.
    """
    return [
        t
        for t in tools
        if (executor is None or executor.permits(t))
        and (autonomy_controller is None or not autonomy_controller.forbids_tool(t))
    ]
