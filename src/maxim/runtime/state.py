from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

from maxim.turn.observation import CLI_INPUT_TYPED_BY  # noqa: F401
from maxim.utils.atomic_io import atomic_write_json
from maxim.utils.net import redact_urls

# The local interactive CLI reader's own slot (``loop_perception``'s comment on ``LOCAL_CLI_LOCK``; #1342 item 2), and
# the sim adapter's "a person typed this" note on an observation (``sim_adapter._operator_origin``, #1944). Defined
# once: the slot here, the note in ``maxim.turn.observation`` with the binder that reads it (B2 #1352), re-exported
# here; every writer, reader and filter imports them from here.
LOCAL_CLI_SLOT = "pending_local_cli_input"


def _forget_origins(data: dict[str, Any]) -> None:
    """An origin is never restored from disk, and neither is an input that would bind one (#1729 review fold Wire 3;
    #1943 point 9): a stored file cannot claim an operator. A requested change keeps its text but not its origin, and
    the inputs waiting in the operator slot, the user-input slot and the loop-reply slot are dropped whole. The
    waiting text's origin and the stored input's are dropped, and every input held in the deferred slot comes back
    UNKNOWN (gated like voice) rather than with the source it was saved with. The loop reply's approver
    (``pending_loop_reply_source``, which ``loop_perception.take_user_input`` turns into the reply's input origin) is
    dropped with the reply itself (#1729 delta round 1, #1943 point 9), so no restored reply can answer a prompt."""
    data.pop("cli_input_origin", None)
    data.pop("pending_user_input_origin", None)
    data.pop("pending_loop_reply_source", None)
    # #1943, point 9: nothing restored may claim trust. A requested change's origin is dropped (it reads UNKNOWN). A
    # restored input waiting to be taken is dropped WITH its time and channel, so the "CLI" channel default (and the
    # wake-word filter it skips) is never reached for restored text; the operator slot (which binds OPERATOR) and the
    # loop's reply (which binds LOOP, a planning-gate approver) with the prompt it answers go too.
    modification = data.get("pending_modification")
    if isinstance(modification, dict):
        data["pending_modification"] = {k: v for k, v in modification.items() if k != "origin"}
    for key in (
        "pending_user_input",
        "pending_user_input_time",
        "pending_user_input_source",
        "pending_cli_input",
        "pending_loop_reply",
        "pending_loop_reply_for",
        LOCAL_CLI_SLOT,  # only the local reader writes it
    ):
        data.pop(key, None)
    held = data.get("pending_deferred_input")
    if isinstance(held, list):
        data["pending_deferred_input"] = [
            {**entry, "source": "unknown"} if isinstance(entry, dict) else entry for entry in held
        ]


# Keys an observation merge never writes (``RuntimeState.update``): the bound origin (#1729; only the binders write
# it), the sim adapter's "a person typed this" note (``sim_adapter._operator_origin``, #1944; only the binder reads it
# off the observation) and the local-CLI slot (only the local interactive reader writes it; it gates speculative
# prefetch, #1342 item 2).
_NEVER_MERGED = frozenset({"cli_input_origin", CLI_INPUT_TYPED_BY, LOCAL_CLI_SLOT})


@dataclass
class RuntimeState:
    max_steps: int = 100
    confirmed: bool = False
    steps_taken: int = 0
    done: bool = False
    last_error: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def update(self, observation: dict[str, Any] | None) -> None:
        """Merge ``observation`` into ``data``, keeping the waiting input's set coherent (#1729, the ONE seam every
        merge passes: the loop's observation, the ``environment.step`` follow-ups, ``run_agent_loop``'s merges).

        ``cli_input``, ``cli_input_field`` and ``cli_input_origin`` travel as one set. An incoming ``cli_input`` key
        of ANY value (None included) replaces the stored field with the incoming one, or pops it, and pops the stored
        origin, so a new text never inherits an old field or origin. An incoming ``cli_input_origin`` (and
        ``CLI_INPUT_TYPED_BY``, the sim adapter's note for the binder, #1944) is ALWAYS dropped: only the binders
        (``loop_perception.take_user_input``, ``agent_loop.run_agent_loop``) write it, directly, after the merge; a
        carried one (an unfiltered follow-up merge) would otherwise reach §3 as trusted. The local-CLI slot
        (``LOCAL_CLI_SLOT``) is ALWAYS dropped too: an observation can never claim a line was typed at this machine's
        keyboard (it gates speculative prefetch).
        Nothing else about the merge changes. A merge can still replace a stored ``cli_input``, but the agentic loop
        keeps none waiting (#1928): ``take_user_input`` pops the set at arrival and its follow-up merges strip it
        (``loop_perception.followup_without_input``); only ``run_agent_loop`` (§3 every tick) leaves it for §3.
        """
        if not observation:
            return
        if isinstance(observation, dict):
            incoming = {k: v for k, v in observation.items() if k not in _NEVER_MERGED}
            if "cli_input" in incoming:
                self.data.pop("cli_input_origin", None)
                if "cli_input_field" not in incoming:
                    self.data.pop("cli_input_field", None)
            self.data.update(incoming)

    def snapshot(self) -> dict[str, Any]:
        return {
            "steps_taken": int(self.steps_taken),
            "max_steps": int(self.max_steps),
            "confirmed": bool(self.confirmed),
            "done": bool(self.done),
            "last_error": self.last_error,
            "data": copy.deepcopy(self.data),  # Deep copy to prevent shared mutable state
        }

    def save_json(self, path: str, *, meta: dict[str, Any] | None = None) -> None:
        from maxim.utils.format_version import with_format_version

        abs_path = os.path.abspath(path)
        payload: dict[str, Any] = {"saved_at": time.time(), **self.snapshot()}
        if meta:
            payload.update(meta)
        atomic_write_json(abs_path, with_format_version(payload))

    @classmethod
    def load_json(cls, path: str) -> "RuntimeState":
        import logging

        from maxim.utils.format_version import check_format_version

        with open(path, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
        check_format_version(payload, "runtime_state", log=logging.getLogger(__name__))

        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            data = {}
        _forget_origins(data)
        # A stored observation text is never restored either (#1928): it would be published as new.
        data.pop("cli_input", None)
        data.pop("cli_input_field", None)

        raw_max_steps = payload.get("max_steps", 100)
        try:
            max_steps = int(raw_max_steps)
        except Exception:
            max_steps = 100

        return cls(
            max_steps=max_steps,
            confirmed=bool(payload.get("confirmed", False)),
            steps_taken=int(payload.get("steps_taken", 0) or 0),
            done=bool(payload.get("done", False)),
            last_error=payload.get("last_error"),
            data=data,
        )

    def mark_failure(self, error: str | None) -> None:
        self.last_error = redact_urls(str(error)) if error is not None else None  # belt-and-braces (#1801 F3)

    def is_done(self) -> bool:
        return self.done
