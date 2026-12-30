"""ExecAgent: Goal proposal based on structured context.

Uses LLM to propose goals aligned with the root goal:
"Understand reality and help people."
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from maxim.decisions.nac import NAc
    from maxim.memory.hippocampus import Hippocampus
    from maxim.time.scn import SCN

from maxim.agents.base import Agent
from maxim.agents.bus import (
    AgentBus,
    GoalCompleted,
    GoalPriority,
    Percept,
    ProposedGoal,
    StructuredContext,
    SubGoal,
    context_origin,
)
from maxim.default_network.messages import FilteredPercept
from maxim.utils.input_source import InputSource, with_origins
from maxim.agents.exec_agent_router import (
    BUILD_OWN,
    _BuildOwn,
    override_in,
    warn_if_profile_override_bypassed,
    warn_no_router_start_once,
)
from maxim.agents.exec_prompts import (
    SYSTEM_PROMPT,
    CRITIQUE_SYSTEM,
    CRITIQUE_USER_TEMPLATE,
    FAST_CONTEMPLATE_SYSTEM,
    FAST_CONTEMPLATE_USER_TEMPLATE,
    REFINE_SYSTEM,
    REFINE_USER_TEMPLATE,
)
from maxim.agents.llm_agent import ChatLLMAgent, LLMAgentConfig
from maxim.agents.llm_worker import LLMWorker
from maxim.exceptions import RUN_REFUSALS
from maxim.models.download import LLM_DISABLED, consent_interactive, consented_router
from maxim.models.language.cloud_dispatch import ANTHROPIC_TYPES
from maxim.models.language.router import LLMRouter, load_llm_config
from maxim.prompts.prompt_profiles import ExecutivePrompt, load_prompt_profile
from maxim.agents.memory_agent import MemoryAgent
from maxim.decisions.significance import CycleContext, SignificanceConfig, SignificanceWeightLearner
from maxim.utils.cloud_redaction import text_shape
from maxim.utils.call_identity import CallRole, role_scope
from maxim.utils.logging import warn

logger = logging.getLogger(__name__)
from maxim.utils.prompts import get_agent_prompt
from maxim.utils.structured_logging import log_structured
from maxim.utils.command_text import event_may_hold_command_text
from maxim.utils.content_safety import neutralize_section_body
from maxim.utils.prompt_text import Provenance, frame_external, sourced_line, stored_percept_text


def _issue_count(critique: Any) -> int:
    """How many issues a critique names. Its words are the model's own, so only their count is logged (#1775)."""
    issues = critique.get("issues") if isinstance(critique, dict) else None
    return len(issues) if isinstance(issues, list) else 0


def _voice_command_text(percept: Any) -> str:
    """The Dormant prompt's "Voice command" line, consistent with the live loop (#1519, owner decision 2026-11-21):
    a room-mic voice command is LABELLED (heard on the room mic, unverified speaker) and defanged, not framed, so
    voice still commands; a comms percept's transcript (a phone caller) is framed external like any comms text."""
    text = str(percept.raw_transcript_text or "").strip()
    if not text:
        return "(none)"
    source = percept.source if isinstance(percept.source, str) else ""
    if source.startswith("comms:"):
        return stored_percept_text(source, text, origin=percept.origin, limit=2000, keep_lines=True)
    return sourced_line(text, InputSource.VOICE)  # one tagged line (#1943, O3): a newline cannot forge a field


# How many of the newest CLI inputs ``_build_llm_context`` renders, and so how many a goal's origin counts (#1729).
_LLM_CONTEXT_CLI_WINDOW = 3


def _sourced_list(pairs: list[tuple[Any, InputSource]]) -> str:
    """An exec prompt list (RECENT SPEECH, RECENT CLI INPUTS): one ``sourced_line`` per item, each tagged by its own
    origin (#1943, O3), joined as the list always was; ``(none)`` when empty."""
    return "\n  ".join(sourced_line(text, origin, lead="-") for text, origin in pairs) if pairs else "(none)"


def _comms_body(messages: list[dict[str, Any]]) -> str:
    """The exec prompt's COMMS MESSAGES body, neutralized (#1752): an inbound message's text framed by its
    provenance and no sender shown (#1519, #1481 E2); the agent's own outbound words as they are. Moved out of
    ``ExecAgent._build_llm_context`` (it would pass 200 lines)."""
    comms_lines = []
    for msg in messages[-5:]:
        prefix = "Inbound" if msg.get("direction") == "inbound" else "Maxim"  # a sender is not the operator
        channel = msg.get("channel", "sms")
        body = str(msg.get("content", ""))  # the agent's own outbound words are shown as they are
        if msg.get("direction") == "inbound":
            body = stored_percept_text(
                f"comms:{channel}", body, origin=InputSource.UNKNOWN, limit=2000, keep_lines=True
            )
        comms_lines.append(f"  [{prefix} via {channel}] {body}")
    return neutralize_section_body("\n".join(comms_lines)) if comms_lines else "(none)"


def _percept_bodies(percept: Any) -> tuple[str, str]:
    """The exec prompt's CURRENT PERCEPT body (the percept's metadata) and its CURRENT PERCEPT TEXT body (the voice
    command and the message, someone's words), the second neutralized (#1752, owner decision 2026-12-01): the words
    are their own PRIVATE section, so strict redacts them while the metadata still ships. Moved out of
    ``ExecAgent._build_llm_context``, which would pass 200 lines."""
    if percept is None:
        return "(none)", "(none)"
    p = percept
    meta = f"""
- Source: {p.source}
- Salience: {p.salience:.2f}
- Novelty: {p.novelty:.2f}
- Has "maxim" keyword: {p.has_maxim_keyword}
- Hard override: {p.hard_override or "(none)"}"""
    message = stored_percept_text(p.source, p.content or "", origin=p.origin, limit=2000, keep_lines=True) or "(none)"
    words = neutralize_section_body(f"- Voice command: {_voice_command_text(p)}\n- Message: {message}")
    return meta, words


class ExecAgent(Agent):
    """
    Proposes goals based on structured context from MemoryAgent.

    Uses LLM to:
    - Interpret voice commands
    - Reason about visual scene
    - Propose goals aligned with root goal
    - Prioritize based on urgency and relevance

    All proposals serve the root goal:
    "Understand reality and help people."
    """

    agent_name = "exec_agent"

    SYSTEM_PROMPT = SYSTEM_PROMPT

    def __init__(
        self,
        bus: AgentBus,
        memory_agent: MemoryAgent,
        *,
        name: str | None = None,
        enabled: bool = True,
        llm_profile: str = "mistral-7b-instruct-v0.2",
        quantization: str = "Q4_K_M",
        system_prompt: str | None = None,
        rate_limit_hz: float = 2.0,
        shared_router: LLMRouter | _BuildOwn | None,
        shared_llm_worker: LLMWorker | None = None,
        agent_id: str | None = None,
        role: CallRole,
    ) -> None:
        """``role`` (REQUIRED, keyword-only, #1227) is whose cognition this agent's LLM calls are: bound around each of
        its own router calls and given to the ``LLMWorker`` it builds itself, independent of which router it holds."""
        if not isinstance(role, CallRole):
            raise TypeError(f"ExecAgent: role= must be a CallRole, got {role!r} (#1227)")
        super().__init__(name=name, enabled=enabled)
        self.role = role
        self._bus = bus
        self._memory = memory_agent

        # WorkingMemorySet: Exec-owned active-reference layer (0.8).
        # All recent-context producers write through this typed interface.
        from maxim.agents.working_memory import WorkingMemoryKind, WorkingMemorySet

        self._agent_id: str | None = agent_id
        self.working_memory = WorkingMemorySet(agent_id=agent_id or "default")
        self._WorkingMemoryKind = WorkingMemoryKind  # stash for use outside __init__

        # ThoughtGate: composite gate for deliberation (Stage 2).
        # Consulted BEFORE the initial LLM call (Layer 1 pre-deliberation)
        # AND before post-proposal refinement (Layer 3).
        self._thought_gate: Any | None = None  # Late-wired via wire_thought_gate()

        # BioEnrichmentPipeline: thalamic relay for pre-LLM enrichment.
        # When ThoughtGate fires, enrichment is run on the current percept
        # and injected into the LLM prompt so bio-system associations
        # (memories, predictions, concepts) inform the proposal.
        self._bio_enrichment_pipeline: Any | None = None  # Late-wired via wire_bio_enrichment()

        if system_prompt:
            self._system_prompt = system_prompt
        else:
            prompt = get_agent_prompt(self.agent_name)
            self._system_prompt = prompt or self.SYSTEM_PROMPT

        # LLM config — prefer shared instances from agentic_runtime to avoid
        # loading a second model backend (cleanup #3: double LLM load fix).
        self._llm: ChatLLMAgent | None = None
        self._llm_profile = llm_profile
        self._quantization = quantization
        # A handed-in router is the one this agent runs on; None: no LLM, none built; BUILD_OWN: built lazily (#1228).
        self._builds_own = shared_router is BUILD_OWN
        self._router: LLMRouter | None = None if isinstance(shared_router, _BuildOwn) else shared_router
        # The profile whose model the last router build was refused (missing, not downloaded), or None (#1396):
        # a lazy "never" build does not rebuild and warn again on every goal; an "ask" build still asks.
        self._refused_profile: str | None = None
        self._refused_cause: str | None = None  # why (one of LocalModelUnavailable.CAUSES), for the CLI's typed refusal
        self._llm_worker: LLMWorker | None = shared_llm_worker
        if self._router is not None:
            warn_if_profile_override_bypassed(self._router)
        self._owns_llm_worker = shared_llm_worker is None  # Only stop if we created it

        # Rate limiting
        self._min_interval = 1.0 / rate_limit_hz
        self._last_call_time = 0.0

        # Async processing
        self._pending_context: StructuredContext | None = None
        self._latest_proposal: ProposedGoal | None = None
        self._proposal_lock = threading.Lock()

        # Background worker
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._work_available = threading.Event()
        self._urgent_work_available = threading.Event()

        # Default Network escalation context
        self._dn_escalation_context: dict | None = None

        # Contemplation quality metrics (Phase 2)
        # Maps goal_id → {contemplated: bool, refined: bool, confidence: float}
        self._contemplation_log: dict[str, dict[str, Any]] = {}
        self._contemplation_stats = {
            "contemplated_success": 0,
            "contemplated_total": 0,
            "uncontemplated_success": 0,
            "uncontemplated_total": 0,
        }
        self._nac: NAc | None = None  # Late-wired via wire_nac()

        # Phase 3b: Acute staging
        self._staging_dir: str | None = None  # Set via wire_staging()
        self._weight_learner: SignificanceWeightLearner | None = None
        self._significance_config = SignificanceConfig()
        self._hippocampus: Hippocampus | None = None  # Late-wired via wire_staging()
        self._scn: SCN | None = None  # Late-wired via wire_staging()

        # Subscribe to percepts and filtered percepts (from Default Network)
        self._bus.subscribe(Percept, self._on_percept)
        self._bus.subscribe(FilteredPercept, self._on_filtered_percept)
        self._bus.subscribe(GoalCompleted, self._on_goal_completed)

    def _ensure_llm(self) -> ChatLLMAgent | None:
        """Lazy initialization of LLM, only for an agent handed ``BUILD_OWN`` (#1228)."""
        if not self._builds_own:
            return None
        if self._llm is None:
            try:
                config = LLMAgentConfig(
                    profile=self._llm_profile,
                    quantization=self._quantization,
                    system_prompt=self._system_prompt,
                    temperature=0.3,
                    max_tokens=1024,
                )
                self._llm = ChatLLMAgent(config=config)
            except Exception as e:
                warn("Failed to initialize language model: %s", e)
                return None
        return self._llm

    def adopt_router(self, router: LLMRouter | None, worker: LLMWorker | None = None) -> None:
        """Run on ``router`` (and ``worker``) that this agent's runtime built after the agent: the robot runtime builds
        its LLM after its ``MaximAgent`` (#1228; it used to set ``_router`` from outside). A router or worker this
        agent already holds is kept; an adopted worker is not this agent's to stop."""
        if router is not None and self._router is None:  # adopting None leaves it as it was: never a lazy build
            self._router = router
            warn_if_profile_override_bypassed(router)
        if worker is not None and self._llm_worker is None:
            self._llm_worker = worker
            self._owns_llm_worker = False

    def _resolve_profile_override(self, cfg: Any) -> str | None:
        """The ``agent_profiles.exec_agent`` (or ``executive``) override in ``cfg``, or None. It applies only to a
        router this agent builds itself (:meth:`_ensure_router`); a router handed in (``shared_router=``,
        :meth:`adopt_router`) is used as it is (#1228)."""
        return override_in(cfg)

    def _ensure_router(self, *, consent: Literal["ask", "never"] = "never") -> LLMRouter | None:
        """ExecAgent's router, built once, its local model usable (``models/download.py::consented_router``).

        ``consent="never"`` (the default: library and API agents, built lazily, possibly mid-run or off the main
        thread) never asks: a missing model downloads only with a standing grant, else there is no router, the refusal
        is remembered (``_refused_profile``) and the consent check's message says how to grant it. ``consent="ask"``
        (the CLI agentic path, on the main thread before any warmup) may prompt, and is not stopped by an earlier
        "never" refusal (#1343, #1396 bullet 2)."""
        if self._router is not None:
            return self._router
        if not self._builds_own:  # handed None (no LLM) or a router it already returned: it builds none (#1228)
            return None
        if consent == "never" and self._refused_profile is not None:
            return None
        try:
            cfg = load_llm_config()
            profile_override = self._resolve_profile_override(cfg)
            if profile_override:
                cfg = load_llm_config(profile_override=profile_override)
        except Exception as e:
            warn("Failed to load language model config: %s", e)
            return None
        asks = consent_interactive(None if consent == "ask" else False)  # the one thread rule (#1658)
        router, cause = consented_router(cfg, interactive=asks, logger=logger)
        if cause == LLM_DISABLED:  # llm.json switches the LLM off: no router, and no refused model to report
            return None
        if router is None:
            self._refused_profile = str(getattr(cfg, "profile", "") or getattr(cfg, "model_base", "")).strip() or "?"
            self._refused_cause = cause
            warn("ExecAgent has no language model: %s is not usable (%s)", self._refused_profile, cause)
            return None
        self._refused_profile = None
        self._refused_cause = None
        self._router = router
        return self._router

    def _ensure_llm_worker(self) -> LLMWorker | None:
        if self._llm_worker is not None:
            return self._llm_worker
        router = self._ensure_router()
        if router is None:
            return None
        try:
            token_counter = router.get_token_counter() if hasattr(router, "get_token_counter") else None
            llm_worker = LLMWorker(
                router,
                n_ctx=getattr(router, "n_ctx", 4096),
                token_counter=token_counter,
                role=self.role,
            )
            llm_worker.start()
            self._llm_worker = llm_worker
            self._owns_llm_worker = True
        except Exception as e:
            warn("Failed to start language model worker: %s", e)
            return None
        return self._llm_worker

    def _get_prompt_profile_name(self, router: LLMRouter) -> str | None:
        profiles = getattr(router.cfg, "prompt_profiles", {})
        if isinstance(profiles, dict):
            if "exec_agent" in profiles:
                return "exec_agent"
            if "executive" in profiles:
                return "executive"
        return None

    def _get_tool_definitions(self, router: LLMRouter) -> list[dict[str, Any]] | None:
        """Return Claude tool definitions if the current provider supports native tool use."""
        try:
            preview = router.preview_provider(
                system=self._system_prompt[:200],
                user="test",
                temperature=0.2,
                max_tokens=512,
            )
            if not preview.get("is_cloud"):
                return None
            provider_key = preview.get("provider", "")
            providers = router.get_provider_configs()
            provider_cfg = providers.get(provider_key, {})
            provider_type = str(provider_cfg.get("type", "")).strip().lower()
            if provider_type in ANTHROPIC_TYPES:
                from maxim.models.language.anthropic_backend import PROPOSED_GOAL_TOOL

                return [PROPOSED_GOAL_TOOL]
        except Exception:
            pass
        return None

    def _get_thinking_config(self, router: LLMRouter) -> dict[str, Any] | None:
        """Return extended thinking config if enabled for the current provider."""
        try:
            providers = router.get_provider_configs()
            for cfg in providers.values():
                provider_type = str(cfg.get("type", "")).strip().lower()
                if provider_type in ANTHROPIC_TYPES:
                    thinking = cfg.get("thinking")
                    if isinstance(thinking, dict) and thinking.get("enabled"):
                        budget = int(thinking.get("budget_tokens", 5000))
                        budget = max(1024, min(budget, 20000))
                        return {"budget_tokens": budget}
        except Exception:
            pass
        return None

    # ── Contemplation loop ─────────────────────────────────────────────

    def _contemplation_config(self) -> dict[str, Any]:
        """Read contemplation config from LLMConfig, with sane defaults.

        If adaptive thresholds are enabled and enough NAc observations exist,
        ``confidence_threshold`` and ``min_sub_goals_to_trigger`` are adjusted
        based on learned contemplation outcomes (Phase 3).
        """
        defaults: dict[str, Any] = {
            "enabled": True,
            "confidence_threshold": 0.7,
            "min_sub_goals_to_trigger": 2,
            "trigger_on_high_priority": True,
            "max_passes": 3,
            "critique_max_tokens": 384,
            "refine_max_tokens": 512,
            "mode": "standard",
            "fast_max_tokens": 640,
            "adaptive_enabled": True,
            "adaptive_min_observations": 10,
            "adaptive_confidence_floor": 0.3,
            "adaptive_confidence_ceiling": 0.95,
            "adaptive_min_sub_goals_floor": 1,
            "adaptive_min_sub_goals_ceiling": 5,
        }
        router = self._router
        if router is not None:
            raw = dict(getattr(router.cfg, "contemplation", ()) or ())
            defaults.update(raw)

        # Phase 3: Apply adaptive adjustments from NAc learned outcomes
        if defaults.get("adaptive_enabled", True):
            adjustments = self._adaptive_thresholds(defaults)
            if adjustments is not None:
                defaults.update(adjustments)

        return defaults

    def _adaptive_thresholds(self, cfg: dict[str, Any]) -> dict[str, Any] | None:
        """Compute adaptive threshold adjustments from NAc learned outcomes.

        Queries NAc for contemplation:refined and contemplation:draft outcomes,
        compares success rates, and shifts ``confidence_threshold`` and
        ``min_sub_goals_to_trigger`` accordingly.

        Returns adjusted keys or ``None`` if insufficient data.
        """
        nac = self._nac
        if nac is None:
            return None

        min_obs = int(cfg.get("adaptive_min_observations", 10))

        try:
            refined_links = nac.get_links_for_event("contemplation:refined")
            draft_links = nac.get_links_for_event("contemplation:draft")
        except Exception:
            return None

        # Count total observations across all links for each signature
        refined_obs = sum(link.observation_count for link in refined_links)
        draft_obs = sum(link.observation_count for link in draft_links)

        if refined_obs + draft_obs < min_obs:
            return None  # Not enough data to adapt

        # Compute weighted success rates from predicted_value (Rescorla-Wagner)
        # predicted_value is 0-1 where higher = more positive outcomes observed
        def _weighted_success(links: list) -> float | None:
            total_obs = sum(link.observation_count for link in links)
            if total_obs == 0:
                return None
            # Weight each link's predicted_value by its observation count
            return sum(link.predicted_value * link.observation_count for link in links) / total_obs

        refined_rate = _weighted_success(refined_links)
        draft_rate = _weighted_success(draft_links)

        if refined_rate is None and draft_rate is None:
            return None

        adjustments: dict[str, Any] = {}

        # Determine improvement delta: how much does contemplation help?
        # Positive = contemplation helps, negative = contemplation hurts
        if refined_rate is not None and draft_rate is not None:
            improvement = refined_rate - draft_rate
        elif refined_rate is not None:
            # Only refined data: if success rate is high, contemplation helps
            improvement = refined_rate - 0.5
        else:
            # Only draft data: if draft success rate is high, no need for contemplation
            improvement = 0.5 - (draft_rate or 0.5)

        # Adjust confidence_threshold based on improvement
        # Positive improvement → lower threshold (contemplate more often)
        # Negative improvement → raise threshold (contemplate less often)
        base_threshold = float(cfg.get("confidence_threshold", 0.7))
        floor = float(cfg.get("adaptive_confidence_floor", 0.3))
        ceiling = float(cfg.get("adaptive_confidence_ceiling", 0.95))

        # Scale: ±0.2 shift per 0.2 improvement delta, clamped to bounds
        threshold_shift = -improvement  # Lower threshold when improvement is positive
        new_threshold = base_threshold + threshold_shift
        new_threshold = max(floor, min(ceiling, new_threshold))
        adjustments["confidence_threshold"] = round(new_threshold, 3)

        # Adjust min_sub_goals_to_trigger
        base_min_sg = int(cfg.get("min_sub_goals_to_trigger", 2))
        sg_floor = int(cfg.get("adaptive_min_sub_goals_floor", 1))
        sg_ceiling = int(cfg.get("adaptive_min_sub_goals_ceiling", 5))

        if improvement > 0.1:
            # Contemplation helps — loosen gate (lower min sub_goals)
            new_min_sg = base_min_sg - 1
        elif improvement < -0.1:
            # Contemplation hurts — tighten gate (raise min sub_goals)
            new_min_sg = base_min_sg + 1
        else:
            new_min_sg = base_min_sg

        new_min_sg = max(sg_floor, min(sg_ceiling, new_min_sg))
        adjustments["min_sub_goals_to_trigger"] = new_min_sg

        log_structured(
            self.log,
            logging.DEBUG,
            "contemplation_adaptive",
            {
                "refined_rate": refined_rate,
                "draft_rate": draft_rate,
                "improvement": round(improvement, 3),
                "threshold": adjustments["confidence_threshold"],
                "min_sub_goals": adjustments["min_sub_goals_to_trigger"],
                "refined_obs": refined_obs,
                "draft_obs": draft_obs,
            },
        )

        return adjustments

    @staticmethod
    def _safe_sub_goal_count(response: dict) -> int:
        """Safely count sub_goals, handling None, missing key, non-list."""
        sub_goals = response.get("sub_goals")
        if not isinstance(sub_goals, list):
            return 0
        return len(sub_goals)

    def _should_contemplate(self, response: dict) -> bool:
        """Complexity gate: only contemplate plans that warrant it."""
        if response.get("_timeout") or not response.get("goal_description"):
            return False
        cfg = self._contemplation_config()
        if not cfg.get("enabled", True):
            return False
        priority = str(response.get("priority", "")).upper()
        if priority in ("IDLE",):
            return False
        if cfg.get("trigger_on_high_priority", True) and priority in ("HIGH", "CRITICAL"):
            return True
        min_sg = int(cfg.get("min_sub_goals_to_trigger", 2))
        return self._safe_sub_goal_count(response) >= min_sg

    def _contemplation_llm_call(self, *, system: str, user: str, max_tokens: int) -> dict[str, Any] | None:
        """Route a contemplation LLM call through the best available backend."""
        llm_worker = self._llm_worker
        router = self._router

        if llm_worker is not None:
            return llm_worker.generate_json_direct(
                system=system,
                user=user,
                temperature=0.2,
                max_tokens=max_tokens,
                request_id=f"contemplate-{uuid.uuid4()}",
                agent_name=self.agent_name,
            )
        elif router is not None:
            request_context = {"agent": self.agent_name, "lane": "large"}  # "agent" feeds only `component` (#1227)
            with role_scope(self.role):
                result: dict[str, Any] | None = router.generate_json(
                    user,
                    temperature=0.2,
                    max_tokens=max_tokens,
                    system_override=system,
                    request_context=request_context,
                )
            return result
        else:
            llm = self._ensure_llm()
            if llm is not None:
                return llm.generate_json(user, system_prompt=system, temperature=0.2, max_tokens=max_tokens)
        return None

    def _critique_plan(self, draft: dict, ctx: StructuredContext) -> dict[str, Any] | None:
        """Pass 2: critique the draft plan. Returns critique dict or None on failure."""
        cfg = self._contemplation_config()
        draft_json = json.dumps(draft, indent=2, default=str)

        critique_user = CRITIQUE_USER_TEMPLATE.format(
            draft_json=draft_json,
            root_goal=ctx.root_goal,
            mode=ctx.mode,
            active_goal=ctx.active_goal,
        )

        try:
            response = self._contemplation_llm_call(
                system=CRITIQUE_SYSTEM,
                user=critique_user,
                max_tokens=int(cfg.get("critique_max_tokens", 384)),
            )
            if not isinstance(response, dict) or "confidence" not in response:
                return None
            return response
        except Exception:
            return None

    def _refine_plan(self, draft: dict, critique: dict, ctx: StructuredContext) -> dict[str, Any] | None:
        """Pass 3: refine the plan based on critique. Returns revised plan or None."""
        cfg = self._contemplation_config()
        draft_json = json.dumps(draft, indent=2, default=str)
        issues = critique.get("issues", [])
        suggestions = critique.get("suggestions", [])

        refine_user = REFINE_USER_TEMPLATE.format(
            draft_json=draft_json,
            issues_text="\n".join(f"- {i}" for i in issues),
            suggestions_text="\n".join(f"- {s}" for s in suggestions),
            root_goal=ctx.root_goal,
            mode=ctx.mode,
        )

        try:
            response = self._contemplation_llm_call(
                system=REFINE_SYSTEM,
                user=refine_user,
                max_tokens=int(cfg.get("refine_max_tokens", 512)),
            )
            if not isinstance(response, dict) or not response.get("goal_description"):
                return None
            return response
        except Exception:
            return None

    def _contemplate(self, draft: dict, ctx: StructuredContext) -> dict:
        """Run contemplation loop. Dispatches to standard or fast mode.

        Standard mode (default): critique → confidence gate → optional refine (3 passes max).
        Fast mode: single combined critique+refine call (2 passes max).

        Returns best available plan. Any failure returns the original draft.
        """
        cfg = self._contemplation_config()
        mode = str(cfg.get("mode", "standard")).lower()

        if mode == "fast":
            return self._contemplate_fast(draft, ctx, cfg)
        return self._contemplate_standard(draft, ctx, cfg)

    def _contemplate_standard(self, draft: dict, ctx: StructuredContext, cfg: dict[str, Any]) -> dict:
        """Standard contemplation: separate critique and refine passes."""
        # Preemption check before critique — only urgent percepts interrupt
        if self._urgent_work_available.is_set():
            return draft

        critique = self._critique_plan(draft, ctx)
        if critique is None:
            return draft

        threshold = float(cfg.get("confidence_threshold", 0.7))
        try:
            confidence = float(critique.get("confidence", 1.0))
        except (TypeError, ValueError):
            confidence = 1.0

        if confidence >= threshold:
            return draft

        # Preemption check before refine — only urgent percepts interrupt
        if self._urgent_work_available.is_set():
            return draft

        refined = self._refine_plan(draft, critique, ctx)
        if refined is None:
            return draft

        log_structured(
            self.log,
            logging.INFO,
            "contemplation_refined",
            {
                "mode": "standard",
                "critique_confidence": confidence,
                "issue_count": _issue_count(critique),  # #1775: the critic's words never reach a log
            },
        )

        return refined

    def _contemplate_fast(self, draft: dict, ctx: StructuredContext, cfg: dict[str, Any]) -> dict:
        """Fast contemplation: combined critique+refine in a single LLM call.

        Returns the improved plan if confidence is below threshold,
        otherwise returns the original draft. Any failure returns draft.
        """
        # Preemption check — only urgent percepts interrupt
        if self._urgent_work_available.is_set():
            return draft

        draft_json = json.dumps(draft, indent=2, default=str)

        fast_user = FAST_CONTEMPLATE_USER_TEMPLATE.format(
            draft_json=draft_json,
            root_goal=ctx.root_goal,
            mode=ctx.mode,
            active_goal=ctx.active_goal,
        )

        try:
            response = self._contemplation_llm_call(
                system=FAST_CONTEMPLATE_SYSTEM,
                user=fast_user,
                max_tokens=int(cfg.get("fast_max_tokens", 640)),
            )
        except Exception:
            return draft

        if not isinstance(response, dict) or "confidence" not in response:
            return draft

        threshold = float(cfg.get("confidence_threshold", 0.7))
        try:
            confidence = float(response.get("confidence", 1.0))
        except (TypeError, ValueError):
            confidence = 1.0

        if confidence >= threshold:
            return draft

        # Extract the improved plan from the combined response
        plan = response.get("plan")
        if not isinstance(plan, dict) or not plan.get("goal_description"):
            return draft

        log_structured(
            self.log,
            logging.INFO,
            "contemplation_refined",
            {
                "mode": "fast",
                "critique_confidence": confidence,
                "issue_count": _issue_count(response),  # #1775
            },
        )

        return plan

    # ── Contemplation quality metrics (Phase 2) ──────────────────────

    def wire_nac(self, nac: NAc) -> None:
        """Late-wire NAc for contemplation outcome learning."""
        self._nac = nac

    def wire_thought_gate(self, gate: Any) -> None:
        """Late-wire ThoughtGate for deliberation gating (Stage 2)."""
        self._thought_gate = gate

    def wire_bio_enrichment(self, pipeline: Any) -> None:
        """Late-wire BioEnrichmentPipeline for pre-LLM deliberation (Layer 1).

        When ThoughtGate fires on a novel/salient percept, this pipeline
        enriches the percept with hippocampal memories, NAc predictions,
        ATL concepts, and SEM affordances BEFORE the LLM call.  The
        enriched context is injected into the prompt so the LLM's first
        proposal already reflects bio-system associations.

        Dormant since 2026-10-06: no caller in ``src/``, ``scripts/`` or ``tests/``
        (the orchestrator's calls were removed), so ``_run_pre_deliberation``'s
        enrichment branch never runs; the live loop enriches on its own path.
        Behaviour tier: n/a. Owner decision on #994.
        """
        self._bio_enrichment_pipeline = pipeline

    def wire_staging(
        self,
        staging_dir: str,
        hippocampus: Hippocampus,
        scn: SCN,
        weights_path: str | None = None,
    ) -> None:
        """Late-wire acute staging dependencies.

        Args:
            staging_dir: Path to data/short_term_memory/ for JSON sidecars
            hippocampus: Hippocampus instance for memory capture tracking
            scn: SCN instance for temporal signatures
            weights_path: Path for persisting learnable significance weights
        """
        self._staging_dir = staging_dir
        self._hippocampus = hippocampus
        self._scn = scn
        os.makedirs(staging_dir, exist_ok=True)

        if weights_path is None:
            weights_path = os.path.join(os.path.dirname(staging_dir), "util", "significance_weights.json")
        self._weight_learner = SignificanceWeightLearner(weights_path, hippocampus)
        self._weight_learner.load_weights_into_heuristics(self._significance_config.heuristics)

    def _evaluate_staging(
        self,
        completed: GoalCompleted,
        percept: Percept | None = None,
    ) -> None:
        """Evaluate significance of a completed cycle and stage if above threshold.

        Writes a JSON sidecar to ``_staging_dir`` if the weighted significance
        score exceeds the staging threshold. Called from ``_on_goal_completed``.
        """
        if self._weight_learner is None or self._staging_dir is None:
            return

        # Build CycleContext from available signals
        # The goal's OWN surprise (#850, owner 2026-12-21): the peak |RPE| over its own tool calls, as the goal agent
        # collected them from the executor's per-call stamps (``ToolOutput.rpe``) and carried on ``GoalCompleted``.
        # It once read ``NAc.last_rpe``, the surprise of whatever NAc update came last. On the shipped path that was
        # the contemplation observation ``_on_goal_completed`` makes just before this: a link new to every goal (its
        # outcome signature carries the goal id), whose first update is the prior's |R - V|, so a constant 0.5 for
        # every non-refused goal (and, for a refused one or a racing thread, another event's surprise). A refused call
        # (#1414) ran nothing and adds none.
        #
        # Before 2026-09-01 this read ``getattr(nac, "last_predicted_valence", 0.5)``, an attribute that never
        # existed, so ``rpe_raw`` was a constant then too and "surprise makes a memory worth keeping" had never run
        # (D60).
        rpe_raw = completed.surprise
        # A refused goal (#1414) made no contemplation observation, so NAc's state below is not this goal's evidence
        # (delta review, 2026-11-21).
        nac = None if getattr(completed, "refused", False) else self._nac

        has_user = False
        novelty = 0.5
        if percept is not None:
            has_user = percept.source == "cli" or percept.has_maxim_keyword
            novelty = percept.novelty

        ctx = CycleContext(
            rpe_raw=rpe_raw,
            has_user_input=has_user,
            novelty=novelty,
            is_plan_boundary=False,
            energy_crossed_threshold=False,
            # D56 (b), INVESTIGATED 2026-09-02 and NOT changed here — the
            # ledger's "producer-side only" reading does not survive contact.
            # `GoalCompleted` carries `success: bool` (plus, since #1414, a `refused` flag, which is not a tier), and its
            # SOLE publisher (`agentic_goal_agent._complete_goal`) takes the same
            # bool (and `refused`), so there is no tier anywhere upstream to route. The
            # fix is not a producer edit; it is a design call about whether "a
            # goal completed neutrally" is even meaningful — a goal was
            # achieved or it was not, unlike a tool action, which can be
            # ineffective without being harmful.
            #
            # The real defect is on the CONSUMER side: feeding a genuinely
            # binary signal to `_eval_valence_extremity` (`abs(v - 0.5) * 2`),
            # a heuristic that measures distance from a midpoint, makes it
            # maximal by construction. The weight-learner then correctly zeroes
            # it. Widening the message so this reads a constant 0.5 instead of
            # a constant 1.0 would trade one vacuous input for another.
            outcome_valence=1.0 if completed.success else 0.0,
        )

        # Update RPE stats
        if rpe_raw > 0:
            self._weight_learner.update_rpe_stats(rpe_raw)

        # Evaluate
        score, heuristic_scores = self._weight_learner.evaluate(ctx, self._significance_config)

        if score < self._significance_config.staging_threshold:
            return

        # Write JSON sidecar
        now = time.time()
        tool_name = completed.tool_name if hasattr(completed, "tool_name") else "unknown"

        # Compute NAc observation count at staging time
        nac_obs = 0
        if nac is not None and tool_name != "unknown":
            try:
                links = nac.get_links_for_event(f"tool:{tool_name}")
                nac_obs = sum(getattr(link, "observation_count", 0) for link in links)
            except Exception:
                pass

        # Get temporal info
        temporal = {}
        if self._scn is not None:
            try:
                from maxim.time.temporal_signature import TemporalSignature

                sig = TemporalSignature.now()
                temporal = {
                    "circadian_phase": sig.circadian_phase,
                    "weekly_phase": sig.weekly_phase,
                    "monthly_phase": sig.monthly_phase,
                    "annual_phase": sig.annual_phase,
                }
                anomaly = self._scn.temporal_anomaly_score(sig)
                if anomaly is not None:
                    temporal["anomaly_score"] = anomaly
            except Exception:
                pass

        sidecar = {
            "version": "1.0",
            "timestamp": now,
            "staging_path": "acute",
            "significance_score": round(score, 4),
            "heuristic_scores": {k: round(v, 4) for k, v in heuristic_scores.items()},
            "rpe": {
                "raw": round(rpe_raw, 4),
                "running_mean": round(self._weight_learner.rpe_running_mean, 4),
                "running_std": round(self._weight_learner.rpe_running_std, 4),
            },
            "temporal": temporal,
            "nac_obs_at_staging": nac_obs,
            "context_summary": completed.description if hasattr(completed, "description") else "",
            "action": {"tool": tool_name},
            "outcome": {
                "success": completed.success,
                "valence": 1.0 if completed.success else 0.0,
            },
            "active_goal": completed.goal_id,
            "sleep_cycles_seen": 0,
            "wave_scores": [],
        }

        # Write sidecar
        label = tool_name.replace(" ", "-")[:30]
        filename = f"{int(now)}_rpe-{rpe_raw:.2f}_{label}.json"
        filepath = os.path.join(self._staging_dir, filename)
        try:
            from maxim.utils.atomic_io import atomic_write_json
            from maxim.utils.format_version import with_format_version

            atomic_write_json(filepath, with_format_version(sidecar))
        except Exception as e:
            self.log.warning("Failed to write staging sidecar: %s", e)

        log_structured(
            self.log,
            logging.DEBUG,
            "acute_staging",
            {"score": score, "file": filename},
        )

    def _on_goal_completed(self, completed: GoalCompleted) -> None:
        """Track contemplation outcomes when goals complete."""
        meta = self._contemplation_log.pop(completed.goal_id, None)
        if meta is None:
            return  # Goal not from this agent or already expired

        contemplated = meta.get("contemplated", False)
        # A goal one of whose tool calls autonomy REFUSED (#1414): a refused call never ran, so the outcome says
        # nothing about whether contemplating the goal helped. Neither the stats nor NAc's contemplation link learn
        # from it (owner decisions 2026-11-21); the log line and acute staging below still see the goal's outcome
        # (usually a failure; a SKIP goal can still succeed), as memory, the goal metric and replanning do.
        if not getattr(completed, "refused", False):
            if contemplated:
                self._contemplation_stats["contemplated_total"] += 1
                if completed.success:
                    self._contemplation_stats["contemplated_success"] += 1
            else:
                self._contemplation_stats["uncontemplated_total"] += 1
                if completed.success:
                    self._contemplation_stats["uncontemplated_success"] += 1

            # Feed outcome to NAc for causal learning
            nac = self._nac
            if nac is not None:
                try:
                    from maxim.decisions.causal_link import Valence

                    event_sig = "contemplation:refined" if meta.get("refined") else "contemplation:draft"
                    valence = Valence.POSITIVE if completed.success else Valence.NEGATIVE
                    delta = time.time() - meta.get("timestamp", time.time())
                    nac.observe(
                        event_type="contemplation",
                        event_signature=event_sig,
                        outcome_type="goal_result",
                        outcome_signature=f"goal:{completed.goal_id}:{valence.value}",
                        outcome_valence=valence,
                        delta_seconds=max(0.0, delta),
                        context={"contemplated": contemplated, "refined": meta.get("refined", False)},
                    )
                except Exception:
                    pass  # NAc observation is best-effort

        log_structured(
            self.log,
            logging.DEBUG,
            "contemplation_outcome",
            {
                "goal_id": completed.goal_id,
                "success": completed.success,
                "contemplated": contemplated,
                "refined": meta.get("refined", False),
            },
        )

        # Phase 3b: Evaluate acute staging
        try:
            ctx = self._memory.build_context()
            self._evaluate_staging(completed, percept=ctx.current_percept)
        except Exception:
            pass  # Staging is best-effort

    def contemplation_improvement_rate(self) -> dict[str, Any]:
        """Return contemplation quality metrics.

        Returns dict with success rates for contemplated vs uncontemplated
        goals and the improvement delta.
        """
        stats = self._contemplation_stats
        ct = stats["contemplated_total"]
        ut = stats["uncontemplated_total"]

        c_rate = stats["contemplated_success"] / ct if ct > 0 else None
        u_rate = stats["uncontemplated_success"] / ut if ut > 0 else None

        improvement = None
        if c_rate is not None and u_rate is not None:
            improvement = c_rate - u_rate

        return {
            "contemplated_success_rate": c_rate,
            "contemplated_total": ct,
            "uncontemplated_success_rate": u_rate,
            "uncontemplated_total": ut,
            "improvement_delta": improvement,
        }

    # ── Phase 3f: recall_deep tool ────────────────────────────────────

    def recall_deep(
        self,
        query: str,
        percept: dict[str, Any] | None = None,
        limit: int = 10,
    ) -> list[Any]:
        """Deep recall tool for ExecAgent. Wraps existing recall systems
        with broader search parameters.

        Ranks purely by context similarity — NOT recency. The agent is
        asking "what do I know about X?" not "what happened recently?"

        Search strategy: LSH seeds → recall_associated() spreading
        activation → a text-content fallback (``search_by_content``; the old
        ``recall_similar(query)`` passed a str where a ``Perception`` is
        required, raised, and was swallowed, #845).

        Dormant since 2026-10-06: no dispatcher. It is not a registered tool,
        and the only prompt that advertises it (``exec_prompts.SYSTEM_PROMPT``)
        is read only by ExecAgent's own LLM path, which is unreachable (see
        ``_invoke_llm_for_goal``). Behaviour tier: n/a. Owner decision on #845.
        """
        if self._hippocampus is None:
            return []

        scored: dict[str, tuple[Any, float]] = {}

        # 1. LSH candidates from context_index
        context_index = getattr(self, "_context_index_ref", None)
        if query and context_index is not None:
            try:
                for mid, sim in context_index.query_similar(query, min_similarity=0.2):
                    mem = self._hippocampus.get(mid)
                    if mem:
                        scored[mid] = (mem, sim)
            except Exception:
                pass

        # LSH candidates from percept_index
        percept_index = getattr(self, "_percept_index_ref", None)
        if percept and percept_index is not None:
            try:
                from maxim.memory.context_index import percept_to_canonical

                percept_str = percept_to_canonical(percept)
                for mid, sim in percept_index.query_similar(percept_str, min_similarity=0.2):
                    if mid not in scored:
                        mem = self._hippocampus.get(mid)
                        if mem:
                            scored[mid] = (mem, sim)
            except Exception:
                pass

        # 2. Spreading activation from top LSH matches
        if scored:
            try:
                seeds = sorted(scored.values(), key=lambda x: -x[1])[:3]
                for seed_mem, _ in seeds:
                    associated = self._hippocampus.recall_associated(seed_ids=[seed_mem.id], max_depth=2, decay=0.5)
                    for mem, activation in associated:
                        if mem.id not in scored:
                            scored[mem.id] = (mem, activation)
            except Exception:
                pass

        # 3. Fall back to a text-content search if still under limit
        if len(scored) < limit:
            try:
                similar = self._hippocampus.search_by_content(query, limit=limit - len(scored))
                for mem in similar:
                    if mem.id not in scored:
                        scored[mem.id] = (mem, 0.3)
            except Exception:
                pass

        # Rank by similarity score descending — NOT by time
        ranked = sorted(scored.values(), key=lambda x: -x[1])
        return [mem for mem, _ in ranked[:limit]]

    def _on_percept(self, percept: Percept) -> None:
        """Trigger goal proposal on significant percepts.

        Note: When Default Network is active, most percepts are filtered
        and only FilteredPercepts reach ExecAgent via _on_filtered_percept.
        This handler remains for backwards compatibility and direct percepts.
        """
        if percept.source == "cli":
            self._trigger_proposal(urgent=True)
            return

        # Always propose on inbound communications (SMS, voice call, etc.)
        if percept.source.startswith("comms:"):
            self._trigger_proposal(urgent=True)
            return

        # Always propose on voice commands
        if percept.has_maxim_keyword:
            self._trigger_proposal(urgent=True)
            return

        # Propose on high salience + novelty (not urgent — can wait for contemplation)
        if percept.salience > 0.5 and percept.novelty > 0.5:
            self._trigger_proposal(urgent=False)

    def _on_filtered_percept(self, filtered: FilteredPercept) -> None:
        """Handle percepts escalated by the Default Network.

        FilteredPercepts have already passed the ThalamicGate and are
        deemed worthy of deliberation. Always trigger a proposal.
        """
        # Log that we received an escalated percept
        log_structured(
            self.log,
            logging.DEBUG,
            "filtered_percept_received",
            {
                "reason": filtered.escalation_reason,
                "urgency": filtered.urgency,
                "source": filtered.original.source if filtered.original else "unknown",
            },
        )

        # Store escalation context for use in goal proposal
        with self._proposal_lock:
            self._pending_context = None  # Clear any stale context
            self._dn_escalation_context = {
                "reason": filtered.escalation_reason,
                "urgency": filtered.urgency,
                "dn_context": filtered.dn_context,
            }

        # Trigger proposal — mark as urgent if high-urgency escalation
        self._trigger_proposal(urgent=filtered.urgency >= 0.7)

    def _trigger_proposal(self, urgent: bool = False) -> None:
        """Signal that goal proposal is needed.

        Args:
            urgent: If True, also signals urgent preemption which interrupts
                    active contemplation. Use for CLI input, comms, voice
                    commands, and high-urgency escalated percepts.
        """
        self._work_available.set()
        if urgent:
            self._urgent_work_available.set()

    def _build_llm_context(self, ctx: StructuredContext, budget_context: str | None = None) -> str:
        """Build prompt from structured context. Dormant with ExecAgent's own LLM path (``_invoke_llm_for_goal``).
        A percept's or message's text from outside the agent is framed by its provenance, and no sender is shown
        (#1519; #1481's code review E2: a phone number never reaches a prompt)."""
        percept_str, percept_text_str = _percept_bodies(ctx.current_percept)

        # Detected objects
        obj_lines = []
        for obj in ctx.detected_objects[:5]:
            if not isinstance(obj, dict):
                continue
            obj_lines.append(f"  - class={obj.get('class_id')}, conf={obj.get('conf', 0):.2f}")
        obj_str = "\n".join(obj_lines) if obj_lines else "  (none)"

        # People
        people_str = f"{len(ctx.detected_people)} people detected" if ctx.detected_people else "No people detected"

        # Recent speech
        speech_str = _sourced_list(with_origins(ctx.detected_speech, ctx.detected_speech_origins))

        # Recent outcomes
        outcome_lines = []
        for out in ctx.recent_outcomes[-3:]:
            if not isinstance(out, dict):
                continue
            error = out.get("error")
            status = (
                "OK"
                if out.get("success")
                else (f"FAILED: {frame_external('tool_error', str(error), secret=True)}" if error else "FAILED")
            )
            outcome_lines.append(f"  - {out.get('tool_name', out.get('goal_id', '?'))}: {status}")
        outcome_str = neutralize_section_body("\n".join(outcome_lines)) if outcome_lines else "  (none)"

        # Relevant memories (dict format after Phase 0 unification)
        mem_lines = []
        for mem in ctx.relevant_memories[:3]:
            if isinstance(mem, dict):
                src = mem.get("source", "?")
                sal = mem.get("salience", 0.0)
                mem_lines.append(f"  - [{src}] salience={sal:.2f}")
            else:
                mem_lines.append(f"  - [{getattr(mem, 'source', '?')}] salience={getattr(mem, 'salience', 0.0):.2f}")
        mem_str = "\n".join(mem_lines) if mem_lines else "  (none)"

        # CLI inputs
        # the window ``context_origin`` counts (#1729), each line tagged by its own origin (#1943, O3)
        cli_str = _sourced_list(with_origins(ctx.cli_inputs, ctx.cli_input_origins)[-_LLM_CONTEXT_CLI_WINDOW:])

        comms_str = _comms_body(ctx.comms_messages)  # comms messages (inbound SMS/voice)

        # DN escalation context (if percept was escalated by Default Network)
        dn_str = ""
        with self._proposal_lock:
            if self._dn_escalation_context:
                dn_ctx = self._dn_escalation_context
                dn_str = f"""

DEFAULT NETWORK ESCALATION:
- Reason: {dn_ctx.get("reason", "unknown")}
- Urgency: {dn_ctx.get("urgency", 0.5):.2f}
- Context: {dn_ctx.get("dn_context", {})}
(This percept was pre-filtered by the reactive layer and deemed worthy of deliberation)"""
                # Clear after use
                self._dn_escalation_context = None

        # Working notes (persistent LLM self-context)
        notes_str = ""
        if ctx.working_notes:
            notes_str = f"""

WORKING NOTES (your persistent scratchpad — edit via write_file):
{ctx.working_notes}"""
        else:
            notes_str = (
                "\n\nWORKING NOTES: (empty — use write_file to "
                "'.maxim_workspace/notes/context.md' to pin important context)"
            )

        # Workspace file inventory
        workspace_str = ""
        if ctx.workspace_files:
            ws_lines = ["\n\nWORKSPACE (.maxim_workspace/):"]
            for wf in ctx.workspace_files:
                size = wf.get("size", 0)
                if size >= 1024:
                    size_str = f"{size / 1024:.1f} KB"
                else:
                    size_str = f"{size} bytes"
                mod_t = time.localtime(wf.get("modified", 0))
                mod_str = f"{mod_t.tm_year}-{mod_t.tm_mon:02d}-{mod_t.tm_mday:02d}"
                ws_lines.append(f"  - {wf['path']} ({size_str}, modified {mod_str})")
            workspace_str = "\n".join(ws_lines)

        # Statistical patterns (from StatisticianAgent via bus)
        stat_str = ""
        if ctx.statistical_context and ctx.active_pattern_count > 0:
            stat_str = f"""

STATISTICAL PATTERNS ({ctx.active_pattern_count} active):
{ctx.statistical_context}"""

            # Append actionable suggestions if available
            suggestions = getattr(ctx, "statistical_suggestions", [])
            if suggestions:
                suggestion_lines = ["\nSUGGESTED ANALYSES:"]
                for s in suggestions[:3]:
                    suggestion_lines.append(
                        f"  -> {s.get('tool_call', 'math')} {s.get('operation', '?')} "
                        f"on {s.get('metric', '?')} ({s.get('data_type', '?')}, "
                        f"{s.get('fsm_state', '?')}): {s.get('rationale', '')}"
                    )
                stat_str += "\n".join(suggestion_lines)

        budget_str = f"\n\n{budget_context}" if budget_context else ""

        # Causal predictions (learned outcome expectations from NAc)
        causal_str = ""
        if ctx.causal_context:
            causal_lines = ["\n\nCAUSAL PREDICTIONS (learned from past experience):"]
            for pred in ctx.causal_context[:5]:
                valence = pred.get("valence", "neutral")
                conf = pred.get("confidence", 0)
                event = pred.get("event", "?")
                secret = event_may_hold_command_text(event)
                what = frame_external("recalled_cause", f"{event} → {pred.get('outcome', '?')}", secret=secret)
                causal_lines.append(f"  - {what} (valence={valence}, confidence={conf:.2f})")
            causal_str = "\n".join(causal_lines)

        valence_str = ""
        if ctx.valence_context:
            valence_parts = []
            for entry in ctx.valence_context[:5]:
                v = entry.get("valence", 0.0)
                sentiment = "negative" if v < -0.1 else ("positive" if v > 0.1 else "neutral")
                name = str(entry.get("concept", "?"))
                concept = frame_external("recalled_association", name, secret=event_may_hold_command_text(name))
                valence_parts.append(f"{concept}: {sentiment} ({v:+.2f})")
            valence_str = "\n\nLEARNED ASSOCIATIONS: " + "; ".join(valence_parts)

        # Pre-deliberation enrichment (Layer 1): bio-system associations
        # injected by _run_pre_deliberation before this LLM call.
        bio_str = ""
        if ctx.bio_enrichment_context:
            bio_str = f"""

WHAT YOUR EXPERIENCE TELLS YOU (pause and consider before acting):
{ctx.bio_enrichment_context}
Use these associations to inform your reasoning. Think about what went well
or poorly in similar past situations before choosing an action."""

        # CURRENT PERCEPT TEXT is a plain marker: its redaction runs to the next known boundary, so it stays directly
        # before RECENT SPEECH, or DETECTED OBJECTS and PEOPLE would be redacted with it (fail-closed, but lost).
        # #1752: RELEVANT MEMORIES and everything after it are ONE redacted section (a plain marker runs to the end of
        # the text), so the whole tail is neutralized at once: a boundary line in any later body (working notes, the
        # bio enrichment, the workspace listing...) cannot end the redaction early, and a section added later is
        # covered without its own call.
        tail = neutralize_section_body(
            f"{mem_str}{causal_str}{valence_str}{bio_str}{notes_str}{workspace_str}{stat_str}{dn_str}{budget_str}"
        )
        return f"""ROOT GOAL: {ctx.root_goal}

CURRENT STATE:
- Mode: {ctx.mode}
- Active goal: {ctx.active_goal or "(none)"}

CURRENT PERCEPT:{percept_str}

DETECTED OBJECTS:
{obj_str}

PEOPLE: {people_str}

CURRENT PERCEPT TEXT:
{percept_text_str}

RECENT SPEECH:
  {speech_str}

RECENT CLI INPUTS:
  {cli_str}

COMMS MESSAGES (SMS/Voice):
  {comms_str}

RECENT OUTCOMES:
{outcome_str}

RELEVANT MEMORIES:
{tail}

Based on this context, what goal should be proposed?"""

    def _propose_goal(self, ctx: StructuredContext) -> ProposedGoal | None:
        """Use LLM to propose a goal.

        Layer 1 (pre-LLM deliberation):  Before calling the LLM, evaluate
        ThoughtGate on the current working-memory head.  If the gate fires,
        run BioEnrichmentPipeline on the percept text and inject the result
        into StructuredContext so ``_build_llm_context`` can include it.
        This is the thalamus → PFC path: salient stimuli get automatic
        retrieval of bio-system associations before the executive decision.
        """
        # Handle hard overrides without LLM; the goal takes the override percept's origin (#1729)
        if ctx.current_percept and ctx.current_percept.hard_override:
            return self._build_override_goal(ctx.current_percept.hard_override, origin=ctx.current_percept.origin)

        # Handle sleep mode
        if ctx.mode == "sleep":
            return None

        self._enforce_rate_limit()

        # ── Layer 1: Pre-LLM deliberation (thalamic relay) ────────────
        # Evaluate ThoughtGate on working memory BEFORE the LLM call.
        # If the gate fires and we have a BioEnrichmentPipeline, enrich
        # the current percept so the LLM's first proposal already
        # incorporates bio-system associations (memories, predictions,
        # concepts, affordances).
        pre_deliberation_enrichment = self._run_pre_deliberation(ctx)
        if pre_deliberation_enrichment:
            ctx.bio_enrichment_context = pre_deliberation_enrichment

        try:
            llm_worker = self._ensure_llm_worker()
            router = self._router or self._ensure_router()
            response, thinking_cfg = self._invoke_llm_for_goal(ctx, llm_worker, router)

            if not response or not isinstance(response, dict) or not response.get("goal_description"):
                return None

            response, contemplated, refined = self._maybe_contemplate(response, ctx, thinking_cfg)

            goal = self._build_proposed_goal_from_response(response)
            # #1729 (D-F): no percept triggers a goal, and several may have folded into ``ctx``: the goal's origin is
            # the least-trusted of everything ``_build_llm_context`` rendered as an instruction (the current percept,
            # the detected speech, ``cli_inputs[-3:]``, the inbound comms).
            goal.origin = context_origin(ctx, cli_window=_LLM_CONTEXT_CLI_WINDOW)
            self._record_contemplation_meta(goal.id, contemplated, refined)
            log_structured(
                self.log,
                logging.INFO,
                "goal_proposed",
                {
                    "goal_id": goal.id,
                    "description": text_shape(
                        str(goal.description)
                    ),  # #1775: by shape only (str: the field is unchecked JSON)
                    "priority": goal.priority.name,
                    "contemplated": contemplated,
                    "pre_deliberated": bool(pre_deliberation_enrichment),
                },
            )
            return goal

        except RUN_REFUSALS:
            # A refusal is not a "language model error" (#1315 item 10b); the worker loop ends on it. The router may be
            # built in this very call (``BUILD_OWN``), so a config refusal reaches here too (#2043).
            raise
        except Exception as e:
            warn("Language model error during plan generation: %s", e)
            return None

    def _run_pre_deliberation(self, ctx: StructuredContext) -> str:
        """Layer 1: Evaluate ThoughtGate and enrich percept before LLM call.

        Bio-plausible framing: the thalamus routes salient stimuli to PFC,
        which retrieves relevant context from long-term memory before the
        executive decision fires.  This is automatic — the PFC doesn't
        wait for the basal ganglia to request it.

        Returns formatted enrichment text, or empty string if gate rejects
        or enrichment is unavailable.

        Dormant since 2026-10-06 (the enrichment branch; see ``wire_bio_enrichment``,
        #994). If revived: it writes ``salience=result.valence`` on the working-memory
        THOUGHT entry, but valence is signed (-1..+1) and salience is a non-negative
        ranking score, so a negative entry would be dropped by ``min_salience >= 0``.
        """
        if self._thought_gate is None and self._bio_enrichment_pipeline is None:
            return ""

        # Extract percept text for enrichment.
        # In sim mode the text arrives as cli_input on the Percept, not
        # always as content/raw_transcript_text.
        percept_text = ""
        if ctx.current_percept is not None:
            percept_text = (
                ctx.current_percept.content
                or ctx.current_percept.cli_input
                or ctx.current_percept.raw_transcript_text
                or ""
            )
        if not percept_text and ctx.cli_inputs:
            percept_text = ctx.cli_inputs[-1]
        if not percept_text:
            return ""

        # Evaluate ThoughtGate on working memory head
        gate_passed = True  # Default: if no gate, always enrich
        gate_score = 0.0
        gate_threshold = 0.0
        if self._thought_gate is not None:
            from maxim.runtime.gating import GatingContext

            gate_ctx = GatingContext(
                active_goal=ctx.active_goal,
                goal_keywords=tuple(ctx.active_goal.split() if ctx.active_goal else []),
                energy=ctx.exploration_curiosity,
            )
            decision = self._thought_gate.should_think(
                working_memory=self.working_memory,
                context=gate_ctx,
                current_tick=self.working_memory.current_tick,
            )
            gate_passed = decision.passed

            log_structured(
                self.log,
                logging.DEBUG,
                "pre_deliberation_gate",
                {
                    "passed": decision.passed,
                    "reason": decision.reason,
                    "score": decision.score.combined,
                    "threshold": decision.threshold_used,
                },
            )
            gate_score = decision.score.combined
            gate_threshold = decision.threshold_used

        if not gate_passed:
            from maxim.simulation.sim_logger import sim_pre_deliberation

            sim_pre_deliberation(
                gate_passed=False,
                score=gate_score,
                threshold=gate_threshold,
                enrichment_sections=0,
                agent_id=self._agent_id,
            )
            return ""

        # Gate passed — run bio-enrichment on percept text
        if self._bio_enrichment_pipeline is None:
            return ""

        try:
            from maxim.integration.bio_enrichment import EnrichmentContext

            enrich_ctx = EnrichmentContext(
                active_goal=ctx.active_goal,
                goal_keywords=tuple(ctx.active_goal.split() if ctx.active_goal else []),
            )
            result = self._bio_enrichment_pipeline.enrich(
                percept_text,
                context=enrich_ctx,
                bypass_gate=True,
                working_memory=self.working_memory,
            )
            if result is not None:
                formatted = self._bio_enrichment_pipeline.format_thought_response(result)
                if formatted:
                    # Count how many bio-system sections contributed
                    _sections = sum(
                        1
                        for field in (
                            result.memories,
                            result.predictions,
                            result.concepts,
                            result.affordances,
                            result.recent_context,
                        )
                        if field
                    )
                    from maxim.simulation.sim_logger import sim_pre_deliberation

                    sim_pre_deliberation(
                        gate_passed=True,
                        score=gate_score,
                        threshold=gate_threshold,
                        enrichment_sections=_sections,
                        agent_id=self._agent_id,
                    )
                    # Record enrichment in working memory as a THOUGHT entry
                    self.working_memory.add(
                        kind=self._WorkingMemoryKind.THOUGHT,
                        content={"source": "pre_deliberation", "enrichment": formatted},
                        salience=result.valence,
                        provenance=Provenance.INTERNAL,
                    )
                    return formatted
        except Exception as e:
            log_structured(
                self.log,
                logging.DEBUG,
                "pre_deliberation_enrichment_failed",
                {"error": str(e)},
            )

        return ""

    @staticmethod
    def _build_override_goal(override: str, *, origin: InputSource) -> ProposedGoal:
        """Build a critical-priority ProposedGoal directly from a hard-override percept, with that percept's origin
        (#1729: required, so a voice override's ``maxim_command`` is gated like any voice action)."""
        return ProposedGoal(
            id=str(uuid.uuid4()),
            description=f"Execute hard override: {override}",
            priority=GoalPriority.CRITICAL,
            tool_name="maxim_command",
            tool_params={"command": override},
            reasoning="User explicitly requested mode change",
            confidence=1.0,
            origin=origin,
        )

    def _enforce_rate_limit(self) -> None:
        """Sleep if needed so successive ``_propose_goal`` calls respect ``_min_interval``."""
        now = time.time()
        elapsed = now - self._last_call_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_call_time = time.time()

    def _invoke_llm_for_goal(
        self,
        ctx: StructuredContext,
        llm_worker: Any | None,
        router: Any | None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Build the prompt + dispatch to whichever LLM transport is available.

        Returns ``(response_dict_or_None, thinking_cfg_or_None)``. The
        ``thinking_cfg`` is needed by the contemplation step to decide whether
        to wrap with critique+refine.

        Dormant since 2026-10-06: ExecAgent's own LLM path (this method,
        ``_build_llm_context``, contemplation and ``exec_prompts.SYSTEM_PROMPT``)
        is unreachable in production. It runs only from ``_propose_goal``, whose
        callers are ``_worker_loop`` (started only by ``ExecAgent.on_start``, which
        only ``MaximAgent.on_start`` calls, and no production code calls that) and
        ``deliberate`` (no callers). The live LLM prompt is built by ``PromptBuilder`` from
        ``run_agentic_loop``. Behaviour tier: n/a. Found by #845.
        """
        budget_context = llm_worker.get_budget_context() if llm_worker else ""
        prompt = self._build_llm_context(ctx, budget_context=budget_context)

        prompt_builder = ExecutivePrompt(self._system_prompt)
        prompt_profile = None
        if router is not None:
            profile_name = self._get_prompt_profile_name(router)
            prompt_profile = load_prompt_profile(router.cfg.prompt_profiles, profile_name)
        injected = prompt_builder.inject(prompt, prompt_profile)

        # Determine if cloud backend supports native tool use
        tool_use_tools = None
        thinking_cfg = None
        if router is not None and router.cloud_allowed():
            tool_use_tools = self._get_tool_definitions(router)
            thinking_cfg = self._get_thinking_config(router)

        request_id = f"exec-{uuid.uuid4()}"

        if llm_worker is not None:
            response = llm_worker.generate_json_direct(
                system=injected.system,
                user=injected.user,
                temperature=0.2,
                max_tokens=512,
                request_id=request_id,
                agent_name=self.agent_name,
                tools=tool_use_tools,
                thinking=thinking_cfg,
            )
        elif router is not None:
            request_context = {"agent": self.agent_name, "request_id": request_id, "lane": "large"}
            with role_scope(self.role):
                response = router.generate_json(
                    injected.user,
                    temperature=0.2,
                    system_override=injected.system,
                    request_context=request_context,
                    tools=tool_use_tools,
                    thinking=thinking_cfg,
                )
        else:
            llm = self._ensure_llm()
            if llm is None:
                return None, thinking_cfg
            response = llm.generate_json(prompt, temperature=0.2)

        return response, thinking_cfg

    def _maybe_contemplate(
        self,
        response: dict[str, Any],
        ctx: StructuredContext,
        thinking_cfg: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], bool, bool]:
        """Layer 3: Optionally critique-and-refine the draft plan.

        Returns ``(final_response, contemplated, refined)``.

        ThoughtGate is the sole gate — the old ``_should_contemplate``
        complexity heuristic (2+ sub_goals / HIGH priority) is dropped.
        The gate checks refractory window, energy budget, and
        novelty/salience of recent working memory.  This is more
        biologically grounded: the PFC decides whether to refine based
        on the salience of the current context, not the structural
        complexity of the LLM's output.

        Skip if extended thinking is active (cloud backend handles it).
        Skip if the response is empty or timed out.
        """
        if thinking_cfg:
            return response, False, False

        # Basic skip conditions (timeout, empty, idle)
        if response.get("_timeout") or not response.get("goal_description"):
            return response, False, False
        priority = str(response.get("priority", "")).upper()
        if priority == "IDLE":
            return response, False, False

        # ThoughtGate is the sole refinement gate.
        # If no gate is wired, fall back to always refining (backwards compat).
        contemplate_score = 0.0
        if self._thought_gate is not None:
            from maxim.runtime.gating import GatingContext

            gate_ctx = GatingContext(
                active_goal=ctx.active_goal,
                goal_keywords=tuple(ctx.active_goal.split() if ctx.active_goal else []),
                energy=ctx.exploration_curiosity,
            )
            decision = self._thought_gate.should_think(
                working_memory=self.working_memory,
                context=gate_ctx,
                current_tick=self.working_memory.current_tick,
            )
            contemplate_score = decision.score.combined
            if not decision.passed:
                from maxim.simulation.sim_logger import sim_contemplation

                sim_contemplation(
                    gate_passed=False,
                    refined=False,
                    score=contemplate_score,
                    agent_id=self._agent_id,
                )
                return response, False, False
        else:
            # No gate wired — use old complexity heuristic as fallback
            if not self._should_contemplate(response):
                from maxim.simulation.sim_logger import sim_contemplation

                sim_contemplation(
                    gate_passed=False,
                    refined=False,
                    score=0.0,
                    agent_id=self._agent_id,
                )
                return response, False, False

        draft = response
        refined_response = self._contemplate(response, ctx)
        refined = refined_response is not draft

        from maxim.simulation.sim_logger import sim_contemplation

        sim_contemplation(
            gate_passed=True,
            refined=refined,
            score=contemplate_score,
            agent_id=self._agent_id,
        )
        return refined_response, True, refined

    def _build_proposed_goal_from_response(self, response: dict[str, Any]) -> ProposedGoal:
        """Convert an LLM JSON response dict into a ``ProposedGoal``."""
        priority_str = response.get("priority", "MEDIUM").upper()
        try:
            priority = GoalPriority[priority_str]
        except KeyError:
            priority = GoalPriority.MEDIUM

        sub_goals: list[SubGoal] = []
        for i, sg_data in enumerate(response.get("sub_goals", [])):
            if isinstance(sg_data, dict) and sg_data.get("tool_name"):
                sub_goals.append(
                    SubGoal(
                        id=f"{uuid.uuid4()}-sg{i}",
                        description=sg_data.get("description", ""),
                        tool_name=sg_data["tool_name"],
                        tool_params=sg_data.get("tool_params", {}),
                    )
                )

        return ProposedGoal(
            id=str(uuid.uuid4()),
            description=response["goal_description"],
            priority=priority,
            tool_name=response.get("tool_name"),
            tool_params=response.get("tool_params", {}),
            reasoning=response.get("reasoning", ""),
            confidence=0.9,
            parent_goal="root",
            sub_goals=sub_goals,
        )

    def _record_contemplation_meta(self, goal_id: str, contemplated: bool, refined: bool) -> None:
        """Append a contemplation entry and bound the log to the latest 200."""
        self._contemplation_log[goal_id] = {
            "contemplated": contemplated,
            "refined": refined,
            "timestamp": time.time(),
        }
        if len(self._contemplation_log) > 200:
            oldest = sorted(self._contemplation_log, key=lambda k: self._contemplation_log[k]["timestamp"])
            for k in oldest[:50]:
                del self._contemplation_log[k]

    # ── Deliberation entry point (Stage 3) ─────────────────────────────

    def deliberate(self, ctx: StructuredContext) -> Any:
        """Primary deliberation entry point (Stage 3).

        Dormant since 2026-12-10: no caller (owner decision D5, #1288). Nothing in ``src/`` or ``scripts/`` calls it,
        so its ``speak_tools`` name list reads nothing a run said, and release-gate item
        ``1288.exec_agent-speak_tools`` is retired rather than converged. Resurrecting it means first classifying the
        intent by ``Tool.speech_params`` (M54), not the name list below.

        Runs the full proposal pipeline through ThoughtGate and returns
        a typed intent:
        - ``SpeakIntent``: deliberation converged on user-visible text
        - ``ActionIntent``: deliberation converged on a tool call / goal
        - ``NoOpIntent``: deliberation tick produced no output (silence)

        The existing ``_propose_goal`` stays as the underlying mechanism.
        This method adds intent typing as a layer on top.

        Convergence detection: if ``_propose_goal`` returns a ProposedGoal
        with a ``tool_name`` of "respond"/"speak"/"say", it's a SpeakIntent.
        Otherwise it's an ActionIntent.  No proposal → NoOpIntent.
        """
        from maxim.agents.bus import ActionIntent, NoOpIntent, SpeakIntent

        proposal = self._propose_goal(ctx)

        if proposal is None:
            return NoOpIntent(reason="no proposal generated")

        # Classify intent by tool name
        speak_tools = {"respond", "speak", "say"}
        if proposal.tool_name in speak_tools:
            content = proposal.tool_params.get("text", proposal.description)
            return SpeakIntent(
                content=content,
                channel=proposal.tool_name,
                reason=proposal.reasoning,
            )

        return ActionIntent(
            tool_name=proposal.tool_name or "unknown",
            tool_params=proposal.tool_params,
            reason=proposal.reasoning,
        )

    def _worker_loop(self) -> None:
        """Background worker for goal proposal."""
        while not self._stop_event.is_set():
            triggered = self._work_available.wait(timeout=0.5)
            if not triggered:
                continue
            self._work_available.clear()
            self._urgent_work_available.clear()

            if self._stop_event.is_set():
                break

            # Build context and propose
            ctx = self._memory.build_context()
            try:
                proposal = self._propose_goal_as_owner(ctx)
            except RUN_REFUSALS as refusal:
                # The run's router was refused (#1315 item 10b): said once, by name, and the worker ends, rather than
                # a dead thread or a "language model error" every turn. No caller starts this worker today
                # (MaximAgent.on_start is never called); this keeps the refusal typed for when one does.
                warn("ExecAgent stops proposing: %s", refusal)
                return

            if proposal:
                with self._proposal_lock:
                    self._latest_proposal = proposal
                self._bus.publish(proposal)

    def _propose_goal_as_owner(self, ctx: Any) -> Any:
        """One worker task under the owning agent's id (#1227, note §3.5): this thread is long-lived and copies no
        context, so each task binds ``agent_id`` itself, never from a start-time snapshot."""
        from maxim.utils.http import context_scope, new_request_context

        with context_scope(new_request_context(agent_id=self._agent_id)):
            return self._propose_goal(ctx)

    def get_latest_proposal(self) -> ProposedGoal | None:
        """Get and clear the latest proposal."""
        with self._proposal_lock:
            proposal = self._latest_proposal
            self._latest_proposal = None
            return proposal

    def propose_intent(self, state: Any, memory: Any, **kwargs: Any) -> dict[str, Any] | None:
        """Check for proposals and return as intent."""
        # Check startup
        if self._memory.check_startup():
            return {
                "goal": "read_readme",
                "confidence": 0.5,
                "source": "startup",
                "origin": InputSource.SELF,  # the agent's own (#1729)
            }

        # Check for file changes
        ctx = self._memory.build_context()
        if ctx.current_percept and ctx.current_percept.file_changed:
            return {
                "goal": "read_latest_transcript",
                "confidence": 1.0,
                "source": "file_change",
                "origin": InputSource.SELF,  # the agent's own (#1729)
            }

        # Trigger proposal if needed
        if ctx.current_percept:
            if (
                ctx.current_percept.has_maxim_keyword
                or (ctx.current_percept.salience > 0.5 and ctx.current_percept.novelty > 0.5)
                or ctx.current_percept.source == "cli"
            ):
                self._trigger_proposal()

        # Check for ready proposal
        proposal = self.get_latest_proposal()
        if proposal and proposal.tool_name:
            return {
                "proposed_goal": proposal,
                "goal": {"tool_name": proposal.tool_name, "params": proposal.tool_params},
                "confidence": proposal.confidence,
                "source": "exec_agent",
                "origin": proposal.origin,  # copied, never recomputed (#1729): the fallback's verdict reads it
            }

        # Reflection mode: introspective, minimal external activity
        # Only respond to direct address, otherwise remain idle
        if ctx.mode == "reflection":
            return None

        # For other active modes, only propose tracking actions when meaningful
        # This prevents continuous "Action from default_track" spam
        if ctx.mode in ("observe", "live", "train", "agentic", "exploration"):
            # Only track if:
            # 1. There are detected people (always worth tracking)
            # 2. There's high novelty in current percept
            # 3. User directly addressed the system
            has_people = bool(ctx.detected_people)
            has_high_novelty = ctx.current_percept and ctx.current_percept.novelty > 0.5
            has_user_address = ctx.current_percept and ctx.current_percept.has_maxim_keyword

            if has_people:
                return {
                    "goal": {
                        "tool_name": "track_target",
                        "params": {"prefer_people": True, "deadzone_px": 40},
                    },
                    "confidence": 0.6,
                    "source": "default_track",
                    "origin": InputSource.SELF,  # a reflex on what it sees (#1729)
                }

            if has_high_novelty or has_user_address:
                return {
                    "goal": {"tool_name": "focus_interests", "params": {}},
                    "confidence": 0.5,
                    "source": "default_focus",
                    # A reflex on novelty is the agent's own; one a person's address triggered is theirs (#1729,
                    # owner Q1: focus_interests stays gated on voice). has_user_address implies a percept; the
                    # UNKNOWN arm only lets the type checker narrow it, and fails closed if that ever stops holding.
                    "origin": (
                        (ctx.current_percept.origin if ctx.current_percept is not None else InputSource.UNKNOWN)
                        if has_user_address
                        else InputSource.SELF
                    ),
                }

            # Otherwise, no action needed - let the system idle
            return None

        return None

    def on_start(self, **kwargs: Any) -> None:
        """Start the background worker (the only production starter of goal proposals). An agent handed
        ``shared_router=None`` proposes no goals; that is said once per process, naming ``BUILD_OWN``, because None
        meant the lazy build before #1228."""
        if self._router is None and not self._builds_own:
            warn_no_router_start_once()
        if self._worker is None or not self._worker.is_alive():
            self._stop_event.clear()
            self._worker = threading.Thread(target=self._worker_loop, daemon=True)
            self._worker.start()

    def on_stop(self, **kwargs: Any) -> None:
        """Stop the background worker."""
        self._stop_event.set()
        self._work_available.set()
        self._urgent_work_available.set()
        if self._worker:
            self._worker.join(timeout=2.0)
        self._bus.unsubscribe(Percept, self._on_percept)
        self._bus.unsubscribe(FilteredPercept, self._on_filtered_percept)
        self._bus.unsubscribe(GoalCompleted, self._on_goal_completed)
        if self._llm_worker and self._owns_llm_worker:
            self._llm_worker.stop()
            self._llm_worker = None
        if self._llm:
            self._llm.on_stop()
