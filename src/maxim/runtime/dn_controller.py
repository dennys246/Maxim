"""DefaultNetworkController: DN lifecycle management (Phase 9).

Extracts Default Network start/stop/configure logic out of the loop body
into a standalone class that can be tested in isolation.
"""

from __future__ import annotations

import logging
from typing import Any

from maxim.utils.structured_logging import log_agentic

logger = logging.getLogger(__name__)


class DefaultNetworkController:
    """Manages Default Network lifecycle and mode-based configuration."""

    def __init__(self, default_network: Any | None) -> None:
        self._dn = default_network
        self._last_mode: str | None = None

    @property
    def enabled(self) -> bool:
        return self._dn is not None

    def start(self) -> bool:
        """Start the DN. Returns whether it is running: False when ``DefaultNetwork.start()`` reported nothing started
        (closed, or disabled in config; logged as a refusal, #1866) or raised."""
        if not self.enabled or self._dn is None:
            return False
        try:
            started = self._dn.start()
        except Exception as e:
            logger.warning("Failed to start DefaultNetwork: %s", e)
            return False
        if started is False:
            self._log_refused_start("startup")
            return False
        log_agentic("default_network", "startup", {"status": "started"}, level="INFO")
        return True

    def _log_refused_start(self, event: str, **fields: Any) -> None:
        """A ``start()`` that started nothing: closed (``close()`` is terminal) or disabled in config."""
        closed = getattr(self._dn, "is_closed", False) is True
        log_agentic(
            "default_network",
            event,
            {"status": "refused", "reason": "closed" if closed else "not_started", **fields},
            level="WARNING" if closed else "INFO",
        )

    def stop(self) -> None:
        """Stop the DN if running."""
        if not self.enabled or self._dn is None:
            return
        try:
            self._dn.stop()
            log_agentic("default_network", "shutdown", {"status": "stopped"}, level="INFO")
        except Exception as e:
            logger.debug("Failed to stop DefaultNetwork: %s", e)

    def configure_for_mode(self, mode_name: str) -> None:
        """Apply mode-specific DN configuration (behavior priorities, thresholds)."""
        if not self.enabled or self._dn is None:
            return
        if mode_name == self._last_mode:
            return

        from maxim.modes.definitions import get_mode

        mode_def = get_mode(mode_name)
        if mode_def is None:
            return

        dn_config = mode_def.default_network

        if not dn_config.enabled:
            if self._dn.is_running:
                self._dn.stop()
                log_agentic("default_network", "dn_inhibited", {"reason": "mode_disabled", "mode": mode_name})
        else:
            if not self._dn.is_running:
                if self._dn.start() is False:
                    self._log_refused_start("dn_release_refused", mode=mode_name)
                else:
                    log_agentic("default_network", "dn_released", {"reason": "mode_enabled", "mode": mode_name})

            self._dn.clear_behavior_overrides()
            for behavior_name, modifier in dn_config.behavior_priority_modifiers.items():
                self._dn.boost_behavior(behavior_name, modifier)

            if hasattr(self._dn, "gate") and hasattr(self._dn.gate, "_adaptive"):
                if self._dn.gate._adaptive:
                    self._dn.gate._adaptive._novelty_threshold = dn_config.escalation_threshold
                    self._dn.gate._adaptive._salience_threshold = dn_config.escalation_threshold

        self._last_mode = mode_name

    def inhibit_for_tool(self, mode_name: str) -> bool:
        """Check if DN should be inhibited during tool execution.

        UNWIRED (verified 2026-08-13): no production code path calls this
        method, so ``DefaultNetworkModeConfig.inhibit_during_tool_execution``
        (True in supervised mode) is currently a silent no-op — the DN keeps
        running through tool execution regardless of the flag. Any plan that
        counts on this inhibition (e.g. the Stage-5 reflex/voluntary race in
        live_audio_orient_wiring.md) must wire a call site first; until then
        the one-way voluntary-suppresses-reflex rule is the only guard.
        """
        if not self.enabled or self._dn is None:
            return False
        from maxim.modes.definitions import get_mode

        mode_def = get_mode(mode_name)
        return bool(mode_def and mode_def.default_network.inhibit_during_tool_execution)
