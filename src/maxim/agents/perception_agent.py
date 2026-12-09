"""PerceptionAgent: Pure observation and classification.

Transforms raw inputs into structured Percepts without decision-making.

Phase 3: Supports direct frame input from CaptureManager in addition to
JSONL-based observation polling.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from maxim.agents.base import Agent
from maxim.agents.bus import AgentBus, Percept
from maxim.agents.modality import SensoryModality, SensoryTag
from maxim.agents.percept_context import PerceptContext
from maxim.utils.input_source import InputSource, as_input_source
from maxim.utils.structured_logging import log_structured

if TYPE_CHECKING:
    from maxim.runtime.capture import CapturedFrame, CaptureManager


class PerceptionAgent(Agent):
    """
    Pure perception: observe and classify, no decisions.

    Responsibilities:
    - Normalize transcript text
    - Detect "maxim" keyword and hard overrides
    - Compute salience and novelty for vision
    - Watch for file changes
    - Publish structured Percept to bus

    Phase 3: Can receive frames directly from CaptureManager for
    lower-latency perception without JSONL intermediary.
    """

    agent_name = "perception"

    KEYWORD_ALIASES = {"maximum": "maxim", "maximums": "maxim", "maxims": "maxim"}

    def __init__(
        self,
        bus: AgentBus,
        *,
        name: str | None = None,
        enabled: bool = True,
        interests: set[int] | None = None,
        novelty_window: int = 10,
        capture_manager: CaptureManager | None = None,
        agent_id: str | None = None,
    ) -> None:
        super().__init__(name=name, enabled=enabled)
        self._bus = bus
        self._agent_id = agent_id
        self._interests = interests or set()
        self._recent_percepts: deque[Percept] = deque(maxlen=novelty_window)
        self._capture_manager = capture_manager

        # Thread pool for non-blocking percept publishing
        # This prevents the segmentation thread from being blocked by bus handlers
        self._publish_executor: ThreadPoolExecutor | None = None
        if capture_manager is not None:
            self._publish_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="percept_pub")

        # Register for segmented frame callbacks if capture manager provided
        # IMPORTANT: Use on_segmented_frame (not on_frame) to get detections
        # The DefaultNetwork needs detections for reactive head movements
        if self._capture_manager is not None:
            self._capture_manager.on_segmented_frame(self._on_captured_frame)

        # State
        self._last_transcript_path: str | None = None
        self._last_transcript_mtime: float | None = None
        self._last_chunk_index: int | None = None

    def _build_context(self) -> PerceptContext | None:
        """Build a PerceptContext stamping this agent's id onto produced percepts.

        Returns ``None`` when no agent_id is set so legacy single-agent code
        paths stay unaffected by F0.5. Once F0.6 consolidates construction
        into named factories this becomes unconditional.
        """
        if self._agent_id is None:
            return None
        return PerceptContext(agent_id=self._agent_id, timestamp=time.time())

    @staticmethod
    def _normalize_transcript_text(text: str) -> str:
        """Normalize transcript for keyword matching."""
        raw = str(text or "").strip().lower()
        if not raw:
            return ""
        cleaned = re.sub(r"[^\w\s]", " ", raw, flags=re.UNICODE)
        normalized = " ".join(cleaned.split())
        if not normalized:
            return ""
        tokens = [t for t in normalized.split() if t and t != "s"]
        for idx, token in enumerate(tokens):
            if token in PerceptionAgent.KEYWORD_ALIASES:
                tokens[idx] = PerceptionAgent.KEYWORD_ALIASES[token]
        return " ".join(tokens)

    def _detect_hard_override(self, tokens: list[str]) -> str | None:
        """Detect hard override commands."""
        if "sleep" in tokens:
            return "request_sleep"
        if "shutdown" in tokens or ("shut" in tokens and "down" in tokens):
            return "request_shutdown"
        return None

    def _compute_salience(self, detections: list[dict]) -> float:
        """Compute salience from vision detections."""
        if not detections:
            return 0.0
        max_sal = 0.0
        for det in detections:
            class_id = det.get("class_id", -1)
            conf = float(det.get("conf", 0.0))
            bbox = det.get("bbox_xyxy", [0, 0, 0, 0])
            w = abs(bbox[2] - bbox[0]) / 1920.0 if len(bbox) >= 4 else 0
            h = abs(bbox[3] - bbox[1]) / 1080.0 if len(bbox) >= 4 else 0
            area = w * h
            interest_mult = 2.0 if class_id in self._interests else 1.0
            sal = conf * (0.3 + 0.7 * area) * interest_mult
            max_sal = max(max_sal, sal)
        return min(1.0, max_sal)

    def _compute_novelty(self, detections: list[dict]) -> float:
        """Compute novelty via Jaccard similarity with recent percepts."""
        if not self._recent_percepts:
            return 1.0
        current_tracks = {d.get("track_id") for d in detections if d.get("track_id")}
        overlaps = []
        for past in self._recent_percepts:
            past_tracks = {d.get("track_id") for d in past.detections if d.get("track_id")}
            if not past_tracks and not current_tracks:
                overlaps.append(1.0)
            elif not past_tracks or not current_tracks:
                overlaps.append(0.0)
            else:
                jaccard = len(current_tracks & past_tracks) / len(current_tracks | past_tracks)
                overlaps.append(jaccard)
        return 1.0 - (sum(overlaps) / len(overlaps))

    def _check_transcript_file(self, obs: dict[str, Any]) -> tuple[bool, str | None]:
        """Check if transcript file changed."""
        latest_transcript = obs.get("latest_transcript")
        repo_root = obs.get("repo_root")
        if not isinstance(latest_transcript, str) or not latest_transcript.strip():
            return False, None
        path = latest_transcript.strip()
        abs_path = path
        try:
            if not os.path.isabs(abs_path) and isinstance(repo_root, str):
                abs_path = os.path.join(repo_root.strip(), abs_path)
        except Exception:
            abs_path = path
        try:
            mtime = float(os.path.getmtime(abs_path))
        except Exception:
            mtime = None
        changed = self._last_transcript_path != path or (
            mtime is not None and (self._last_transcript_mtime is None or mtime > self._last_transcript_mtime)
        )
        if changed:
            self._last_transcript_path = path
            self._last_transcript_mtime = mtime
        return changed, path

    def process_observation(self, obs: dict[str, Any], *, origin: InputSource) -> Percept:
        """Transform raw observation into Percept.

        ``origin`` is REQUIRED (#1729, the D-G hole): who the observation's instruction text came from, as the caller
        bound it. It is stamped on the percept and never re-derived here, not from ``obs["cli_input_field"]`` nor
        from the run's sim mode: this public method has no sim handle, and an embedder calling it must say."""
        if not isinstance(origin, InputSource):
            raise TypeError(f"process_observation(origin=) needs an InputSource, got {origin!r}")
        vision_event = obs.get("latest_vision_event") or {}
        transcript_rec = obs.get("latest_transcript_record") or {}
        maxim_runtime = obs.get("maxim_runtime")
        cli_input = obs.get("cli_input")

        detections = vision_event.get("detections", []) if isinstance(vision_event, dict) else []

        # Transcript processing
        transcript = None
        chunk_index = None
        raw_text = None
        normalized_tokens: list[str] = []
        has_maxim = False
        hard_override = None

        if cli_input:
            raw_text = str(cli_input).strip()
            transcript = self._normalize_transcript_text(raw_text)
            normalized_tokens = transcript.split() if transcript else []
            has_maxim = True
            hard_override = self._detect_hard_override(normalized_tokens)
        elif isinstance(transcript_rec, dict) and transcript_rec.get("text") is not None:
            raw_text = str(transcript_rec.get("text", "") or "").strip()
            transcript = self._normalize_transcript_text(raw_text)
            normalized_tokens = transcript.split() if transcript else []
            try:
                ci = transcript_rec.get("chunk_index")
                chunk_index = int(ci) if ci is not None else None
            except (ValueError, TypeError):
                chunk_index = None

            # Check for maxim keyword
            is_new_chunk = chunk_index is not None and chunk_index != self._last_chunk_index
            if is_new_chunk and "maxim" in normalized_tokens:
                has_maxim = True
                hard_override = self._detect_hard_override(normalized_tokens)
                self._last_chunk_index = chunk_index

        # Compute signals
        salience = self._compute_salience(detections)
        novelty = self._compute_novelty(detections)

        # Boost salience for voice commands
        if has_maxim:
            salience = max(salience, 0.9)

        # Determine source
        source = "idle"
        if cli_input:
            source = "cli"
        elif transcript and chunk_index != self._last_chunk_index:
            source = "transcript"
        elif detections:
            source = "vision"

        is_vision = source == "vision"
        sensory = SensoryTag(
            modality=SensoryModality.SIGHT if is_vision else SensoryModality.NARRATIVE,
            submodality="detection" if is_vision else ("cli" if cli_input else "transcript"),
        )
        percept = Percept(
            timestamp=time.time(),
            source=source,
            detections=detections,
            transcript_chunk=transcript,
            transcript_chunk_index=chunk_index,
            cli_input=cli_input,
            salience=salience,
            novelty=novelty,
            has_voice_command=bool(transcript and normalized_tokens),
            has_maxim_keyword=has_maxim,
            hard_override=hard_override,
            raw_transcript_text=raw_text,
            maxim_runtime=maxim_runtime,
            context=self._build_context(),
            modality="vision" if is_vision else "text",
            sensory=sensory,
            origin=origin,
        )

        self._recent_percepts.append(percept)

        # Log to abstraction stream (only significant percepts)
        if has_maxim or salience > 0.5:
            log_data = {
                "source": source,
                "salience": round(salience, 2),
                "novelty": round(novelty, 2),
                "has_maxim": has_maxim,
            }
            log_structured(
                self.log,
                logging.INFO,
                "percept",
                log_data,
            )

        return percept

    def publish_arrival(
        self, state: Any, text: str, *, source: str, origin: InputSource, addressed: bool
    ) -> str | None:
        """Publish an input as a ``Percept`` ONCE, when it arrives (Session R; the experience stream's first
        producer, docs/plans/experience_stream.md). The runtime decides what arrived and clears its slot
        (``loop_perception.take_user_input``); this reads the state and never changes it.

        It used to be published only by ``propose_intent`` at loop §3, which the loop skips while a proposal is
        pending -- in Talk, every turn -- from the one ``state.data["cli_input"]`` slot the next input overwrites:
        0 of 4 utterances reached memory in a measured Talk session. Also on the robot, whose CaptureManager makes
        ``propose_intent`` return early. ``source`` is the channel it came by. Returns the id of the record memory
        made of it, None if it made none: recall needs the turn's own capture by identity, not by its words (#1573).

        ``origin`` is REQUIRED (#1729, D-G): the arrival's bound ``InputSource`` (``loop_perception._entry``'s), passed
        to ``process_observation``. Never re-derived from the state: its ``cli_input_field`` belongs to the tick's
        observation, not to the slot this text was taken from.

        ``addressed`` is REQUIRED (#1928): whether the words address the agent. Addressed words are built by the same
        ``process_observation`` §3 used, over the state plus this input as ``cli_input``. Words that do not address it
        (a sim's vision or scenario line, game chat) are observed content: built over a MINIMAL observation (only
        ``maxim_runtime``: never a stale transcript record, which would be encoded in their place, raise the wake word
        or advance ``_last_chunk_index``, nor unrelated detections), with the words in ``percept.content`` and no
        ``cli_input``, so they carry no wake word, no salience boost, no hard override and never join memory's typed
        inputs.
        """
        data = getattr(state, "data", None)
        if addressed:
            obs = dict(data) if isinstance(data, dict) else {}
            obs["cli_input"] = text
            percept = self.process_observation(obs, origin=origin)
        else:
            runtime = data.get("maxim_runtime") if isinstance(data, dict) else None
            percept = self.process_observation({"maxim_runtime": runtime}, origin=origin)
            percept.content = text
            percept.observed_arrival = True
            # Observed words, not a transcript or typed input (no reader keys on submodality "transcript", #1928)
            percept.sensory = SensoryTag(modality=SensoryModality.NARRATIVE, submodality="observed")
        percept.source = source
        self._bus.publish(percept)
        return percept.capture_id

    def propose_intent(self, state: Any, memory: Any, **kwargs: Any) -> dict[str, Any] | None:
        """Process observation and publish percept.

        NOTE: If CaptureManager is active, the callback path (_on_captured_frame)
        handles Percept publishing. This method only publishes when the callback
        path is not active to avoid duplicate Percepts.
        """
        # Skip if CaptureManager callback is handling perception
        # The callback path publishes Percepts with actual detections
        if self._capture_manager is not None:
            return None

        obs = getattr(state, "data", None) if hasattr(state, "data") else None
        if not isinstance(obs, dict):
            obs = {}

        # Check file changes
        file_changed, file_path = self._check_transcript_file(obs)

        # #1729: the waiting text's origin, as its binder stored it with it (``run_agent_loop``'s
        # ``bind_agent_loop_input`` writes ``cli_input_origin``; the agentic loop keeps no waiting text, #1928); §3
        # has no sim handle, so it never binds. Missing is UNKNOWN (fail-closed).
        percept = self.process_observation(obs, origin=as_input_source(obs.get("cli_input_origin")))
        if file_changed:
            percept.file_changed = file_path
        # #1414: the user's input is consumed by the read that publishes it. It stays in ``state.data`` until then
        # (the loop skips this call while an LLM answer is pending, so dropping it per tick lost it), and leaves
        # it after, so a later tick never re-publishes it as a new Percept (Talk re-captured one every 0.5 s).
        # Its field and origin leave with it, one set (#1729).
        if obs.get("cli_input") and isinstance(getattr(state, "data", None), dict):
            state.data.pop("cli_input", None)
            state.data.pop("cli_input_field", None)
            state.data.pop("cli_input_origin", None)

        # Publish for downstream agents (only when no CaptureManager)
        self._bus.publish(percept)

        return None  # PerceptionAgent doesn't propose intents directly

    def update_interests(self, add: list[int] | None = None, remove: list[int] | None = None) -> None:
        """Update object class interests for salience boosting.

        Interest classes get a 2x salience multiplier. All COCO classes are
        always detected; this controls prioritization, not visibility.
        """
        if add:
            self._interests.update(add)
        if remove:
            self._interests.difference_update(remove)

    def _on_captured_frame(self, captured: CapturedFrame) -> None:
        """Handle segmented frame from CaptureManager (Phase 3).

        This receives frames AFTER YOLO segmentation completes, so detections
        are populated. The Percept is published to the bus for DefaultNetwork
        to enable reactive head movements.
        """
        # Build percept from captured frame
        detections = captured.detections

        salience = self._compute_salience(detections)
        novelty = self._compute_novelty(detections)

        source = "vision" if detections else "idle"

        sensory = SensoryTag(
            modality=SensoryModality.SIGHT,
            submodality="detection" if detections else "scene",
        )
        percept = Percept(
            timestamp=captured.timestamp,
            source=source,
            detections=detections,
            transcript_chunk=None,
            transcript_chunk_index=None,
            cli_input=None,
            salience=salience,
            novelty=novelty,
            has_voice_command=False,
            has_maxim_keyword=False,
            hard_override=None,
            raw_transcript_text=None,
            maxim_runtime=None,
            context=self._build_context(),
            modality="vision",
            sensory=sensory,
        )

        self._recent_percepts.append(percept)

        # Log significant percepts
        if salience > 0.5:
            log_structured(
                self.log,
                logging.INFO,
                "percept",
                {
                    "source": "capture_direct",
                    "salience": round(salience, 2),
                    "novelty": round(novelty, 2),
                    "frame_index": captured.frame_index,
                },
            )

        # Publish for downstream agents (async to avoid blocking segmentation thread)
        if self._publish_executor is not None:
            self._publish_executor.submit(self._bus.publish, percept)
        else:
            self._bus.publish(percept)

    def process_captured_frame(self, captured: CapturedFrame) -> Percept:
        """Process a captured frame into a Percept (public API).

        Use this for manual frame processing outside the callback flow.
        """
        detections = captured.detections
        salience = self._compute_salience(detections)
        novelty = self._compute_novelty(detections)
        source = "vision" if detections else "idle"

        sensory = SensoryTag(
            modality=SensoryModality.SIGHT,
            submodality="detection" if detections else "scene",
        )
        percept = Percept(
            timestamp=captured.timestamp,
            source=source,
            detections=detections,
            transcript_chunk=None,
            transcript_chunk_index=None,
            cli_input=None,
            salience=salience,
            novelty=novelty,
            has_voice_command=False,
            has_maxim_keyword=False,
            hard_override=None,
            raw_transcript_text=None,
            maxim_runtime=None,
            context=self._build_context(),
            modality="vision",
            sensory=sensory,
        )

        self._recent_percepts.append(percept)
        return percept

    def on_stop(self, **kwargs: Any) -> None:
        """Clean up on stop."""
        self._recent_percepts.clear()

        # Shutdown publish executor
        if self._publish_executor is not None:
            self._publish_executor.shutdown(wait=False)
            self._publish_executor = None
