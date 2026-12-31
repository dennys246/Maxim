"""Research Orchestrator — coordinates Researcher, Writer, and Reviewer agents.

Sequences the three agents through the research protocol:
1. Researcher runs experiments via simulation tools
2. Writer produces a structured paper from experiment data
3. Reviewer validates claims and requests revisions (max 3 rounds)

CLI: maxim --sim research --goal "..." [--campaign <yaml>] [--aut-model <model>]
"""

from __future__ import annotations

import json
import logging
import time
from typing import TYPE_CHECKING, Any
from dataclasses import dataclass
from pathlib import Path

from maxim.exceptions import RUN_REFUSALS
from maxim.mesh.bus import LocalMessageBus

if TYPE_CHECKING:
    from maxim.simulation.research_agents import PaperDraft, ReviewResult, WriterAgent
    from maxim.simulation.research_tools import ExperimentLog
    from maxim.simulation.sim_types import SimulationResult

logger = logging.getLogger(__name__)

MAX_REVISION_ROUNDS = 3


@dataclass
class ResearchResult:
    """Result from a completed research protocol run.

    ``review_verdict`` is ``"accept"``, ``"revise"`` or ``"reject"`` (the Reviewer's), ``"no_paper"`` (the Writer
    saved no paper, so nothing was reviewed; #1680), ``"aborted"`` (the underlying sim was not usable evidence, so
    neither ran) or ``"not_reviewed"`` (the default before a review). ``no_paper`` and ``reject`` exit 1 from the
    CLI (``cli.py::_research_result_exit_code``).
    """

    goal: str
    experiments_count: int = 0
    paper_path: str = ""
    review_verdict: str = "not_reviewed"
    review_confidence: float = 0.0
    revision_rounds: int = 0
    duration_s: float = 0.0
    cost_usd: float = 0.0
    aut_model: str = ""
    orchestrator_model: str = ""
    session_id: str = ""
    finish_reason: str = ""


def _persist_research_result(
    result: ResearchResult,
    session_dir: Path,
    bus: LocalMessageBus,
    *,
    review_issues: list[str] | None = None,
) -> None:
    """Persist the protocol result and bus history for every terminal path."""
    result_path = session_dir / "research_result.json"
    result_path.write_text(
        json.dumps(
            {
                "goal": result.goal,
                "experiments_count": result.experiments_count,
                "paper_path": result.paper_path,
                "review_verdict": result.review_verdict,
                "review_confidence": result.review_confidence,
                "revision_rounds": result.revision_rounds,
                "duration_s": round(result.duration_s, 1),
                "cost_usd": round(result.cost_usd, 4),
                "aut_model": result.aut_model,
                "orchestrator_model": result.orchestrator_model,
                "session_id": result.session_id,
                "finish_reason": result.finish_reason,
                "bus_messages": bus.message_count,
                "review_issues": review_issues or [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    bus_path = session_dir / "bus_history.json"
    bus_history = bus.get_history()
    bus_path.write_text(
        json.dumps(
            [message.to_dict() for message in bus_history],
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def _build_research_llm(language_model: str | None = None) -> Any:
    """The LLM router for the Writer + Reviewer, or None (they fall back to heuristics), on ``language_model`` when
    the caller has its own (#1586; None: the session's ``MAXIM_LLM_PROFILE``).

    A :data:`~maxim.exceptions.RUN_REFUSALS` refusal (a leader with no key, an exposed
    llama-cpp-server, a lane the offline latch refused) propagates: a security refusal is not an
    availability fallback. So does ``LocalModelUnavailable``: a named ``language_model`` that is
    missing and not downloaded refuses the run (owner decision OD2, #1396 bullet 2). ``RUN_REFUSALS`` also holds a model
    config that cannot be applied as written (``CONFIG_REFUSALS``, #1601).
    """
    from maxim.models.language.types import LocalModelUnavailable

    research_llm = None
    try:
        from maxim.runtime.lane_backends import build_run_router

        research_llm, _ = build_run_router(logger=logger, profile=language_model)
        if research_llm is not None:
            research_llm.warmup()
            research_llm.wait_ready(timeout=120.0)
    except RUN_REFUSALS:  # a refusal, or a malformed profiles.yml / llm.json (#1601): not an outage
        raise
    except LocalModelUnavailable:
        raise
    except Exception as e:
        logger.warning("Research LLM init failed: %s — Writer/Reviewer will use heuristics", e)
    return research_llm


def _load_campaign_turns(campaign: str | None) -> list[dict]:
    """The researcher's campaign turns (empty without a campaign), read strictly by the one scripted-turn loader,
    ``experiment.load_campaign_turns`` (#1621): an explicit campaign that fails to load, or holds a percept that is
    not a ``cli_input`` line, raises :class:`~maxim.exceptions.CampaignUnloadable`, so research never runs a
    free-form sim in its place and writes a paper about a different experiment."""
    if not campaign:
        return []
    from maxim.exceptions import CampaignUnloadable
    from maxim.simulation.experiment import load_campaign_turns
    from maxim.simulation.sim_logger import display_status

    try:
        campaign_turns = load_campaign_turns(campaign, strict=True)
    except (OSError, ValueError) as exc:
        raise CampaignUnloadable(campaign=str(campaign), reason=str(exc)) from exc
    display_status(f"Loaded {len(campaign_turns)} campaign turns from {campaign}")
    return campaign_turns


#: ``ResearchResult.review_verdict`` when the Writer saved no paper, so nothing was reviewed (#1680).
NO_PAPER_VERDICT = "no_paper"


def _review_phase(
    writer: WriterAgent,
    draft: PaperDraft,
    *,
    research_llm: Any,
    experiment_log: ExperimentLog,
    bus: LocalMessageBus,
    session_dir: Path,
    goal: str,
) -> tuple[PaperDraft, ReviewResult, int, list[str]]:
    """Phase 3: review the paper and revise it up to ``MAX_REVISION_ROUNDS``; ``(draft, review, rounds, issues)``.

    With no paper (``draft.output_path`` is None: the Writer got no text for any section) nothing is reviewed:
    an empty draft used to be reviewed and accepted, and the run reported "accept" with no paper (#1680). The
    verdict is then :data:`NO_PAPER_VERDICT` and ``issues`` names why.
    """
    from maxim.simulation.research_agents import ReviewerAgent, ReviewResult
    from maxim.simulation.sim_logger import display_status

    if draft.output_path is None:
        cause = (
            "no research LLM, so the Writer wrote no section"
            if research_llm is None
            else "the LLM returned no text for any paper section"
        )
        display_status(f"Phase 3 skipped: no paper ({cause})")
        return draft, ReviewResult(verdict=NO_PAPER_VERDICT), 0, [cause]

    display_status("Phase 3: Peer review...")
    reviewer = ReviewerAgent(llm=research_llm, experiment_log=experiment_log, bus=bus, session_dir=session_dir)
    review = reviewer.review(draft, goal)
    revision_round = 0
    while review.verdict == "revise" and revision_round < MAX_REVISION_ROUNDS:
        revision_round += 1
        display_status(f"Revision round {revision_round}/{MAX_REVISION_ROUNDS}...")
        display_status(f"Issues: {len(review.issues)}, Requests: {len(review.revision_requests)}")
        draft = writer.revise(review)  # the Writer revises from the feedback
        display_status(f"Writer revised {len(review.section_feedback)} sections")
        review = reviewer.review(draft, goal)  # the Reviewer re-evaluates
        display_status(f"Reviewer verdict: {review.verdict} (confidence: {review.confidence:.2f})")
    return draft, review, revision_round, review.issues


def _end_aborted_research(result: ResearchResult, session_dir: Path, bus: LocalMessageBus) -> None:
    """Persist and print a research run whose simulation was unusable: no Writer or Reviewer (moved out of
    :func:`start_research_mode`, #2087, rule T)."""
    from maxim.simulation.sim_logger import display_summary

    _persist_research_result(
        result,
        session_dir,
        bus,
        review_issues=[f"Underlying simulation was unusable: {result.finish_reason}"],
    )
    display_summary(
        [
            "RESEARCH PROTOCOL ABORTED",
            f"Goal: {result.goal}",
            f"Simulation finish: {result.finish_reason}",
            "Writer/reviewer skipped: underlying experiment is not valid evidence",
            f"Session: {session_dir}",
        ]
    )


def _run_research_sim(
    *,
    goal: str,
    mode: str,
    max_turns: int,
    debug: bool,
    sandbox_backend: str,
    aut_model: str | None,
    llm_profile: str | None,
    no_sim_env: bool,
    pre_campaign_turns: list[dict[str, Any]] | None,
    experiment_log: Any,
) -> SimulationResult:
    """The research run's simulation, inside :func:`~maxim.simulation.sim_teardown.unattended_run` (#1866 PR 1a):
    research has no human to stop a run whose AUT never exits, whether ``api.research`` or the CLI started it. The
    keywords are ``start_simulation_mode``'s, so mypy checks the call."""
    from maxim.simulation.orchestrator import start_simulation_mode
    from maxim.simulation.sim_teardown import unattended_run

    with unattended_run():
        return start_simulation_mode(
            goal=goal,
            mode=mode,
            max_turns=max_turns,
            debug=debug,
            sandbox_backend=sandbox_backend,
            aut_model=aut_model,
            llm_profile=llm_profile,
            no_sim_env=no_sim_env,
            pre_campaign_turns=pre_campaign_turns,
            experiment_log=experiment_log,
        )


def start_research_mode(
    goal: str,
    campaign: str | None = None,
    language_model: str | None = None,
    aut_model: str | None = None,
    debug: bool = False,
    sandbox_backend: str = "auto",
    max_turns: int = 50,
) -> ResearchResult:
    """Boot research mode: Researcher → Writer → Reviewer → revision loop.

    This is the main entry point called from cli.py when --sim research is used.

    Args:
        goal: The research question (e.g., "hippocampal recall under interference")
        campaign: Path to campaign YAML(s) for the researcher to run
        language_model: LLM profile for orchestrator/research agents
        aut_model: Separate LLM for the agent-under-test (dual-LLM mode)
        debug: Enable verbose tracing
        sandbox_backend: Sandbox type for sim runs (auto/tmpdir/docker)
        max_turns: Max simulation turns per experiment

    Returns:
        ResearchResult with protocol summary
    """
    from maxim.simulation.research_tools import ExperimentLog
    from maxim.simulation.research_agents import WriterAgent

    campaign_turns = _load_campaign_turns(campaign)  # refused before any session dir or LLM (#1621)
    start_time = time.time()
    session_id = time.strftime("%Y%m%d_%H%M%S")
    # Under the data home like every other simulation report (#932): a working-directory-relative
    # ./data/sim_reports/ was written wherever the command ran and read by nothing.
    from maxim.utils.paths import sim_reports

    session_dir = sim_reports() / f"research_{session_id}"
    session_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Research session directory: %s", session_dir)

    # ── Setup ────────────────────────────────────────────────────────────
    bus = LocalMessageBus()
    experiment_log = ExperimentLog(session_dir=session_dir, agent_nickname="researcher")

    # Build the LLM router for Writer + Reviewer (research agents)
    research_llm = _build_research_llm(language_model)

    from maxim.simulation.sim_logger import display_status, display_summary

    # ── Phase 1: Researcher ──────────────────────────────────────────────
    # separator removed — display tier handles formatting
    display_status("RESEARCH PROTOCOL")
    display_status(f"Goal: {goal}")
    if campaign:
        display_status(f"Campaign: {campaign}")
    if aut_model:
        display_status(f"AUT model: {aut_model}")
    # separator removed

    display_status("Phase 1: Running experiments...")

    # Run the simulation. Campaign turns are injected directly through
    # the bridge, and post-campaign analysis runs programmatically.
    # The orchestrator LLM is only used for non-campaign simulations.
    # Pass our experiment_log so the orchestrator's research tools write to
    # the same log the Writer/Reviewer will read from (D-0a fix).
    sim_result = _run_research_sim(
        goal=goal,  # campaign runs bypass the orchestrator LLM; a goal run is driven by it
        mode="research",
        max_turns=max_turns,
        debug=debug,
        sandbox_backend=sandbox_backend,
        aut_model=aut_model,
        llm_profile=language_model,
        no_sim_env=True,
        pre_campaign_turns=campaign_turns if campaign_turns else None,
        experiment_log=experiment_log,
    )

    from maxim.simulation.sim_types import is_simulation_run_failure

    # None named: the served model, which the sim's result holds unless the AUT ran its own (#2087)
    orchestrator_model = language_model or ("" if aut_model else sim_result.language_model)
    sim_finish_reason = str(sim_result.finish_reason or "")
    if is_simulation_run_failure(sim_finish_reason):
        duration = time.time() - start_time
        result = ResearchResult(
            goal=goal,
            review_verdict="aborted",
            duration_s=duration,
            aut_model=aut_model or "",
            orchestrator_model=orchestrator_model,
            session_id=session_id,
            finish_reason=sim_finish_reason,
        )
        _end_aborted_research(result, session_dir, bus)
        return result

    # Record analysis as an experiment — works for both campaign and non-campaign runs (D-0b fix).
    if sim_result.campaign_analysis:
        analysis = sim_result.campaign_analysis
        stats_data = analysis.get("system_stats", {})
        turns_data = analysis.get("turns", [])

        # Extract memory recall data dynamically — check memory_recall dict
        # for any seed keyword results (D-0d fix: no hardcoded keys).
        memory_recall = analysis.get("memory_recall", {})
        recall_summary_parts = []
        any_recall_found = False
        for keyword, recall_data in memory_recall.items():
            found = bool(recall_data) and "error" not in recall_data
            count = recall_data.get("count", 0) if isinstance(recall_data, dict) else 0
            recall_summary_parts.append(f"{keyword}: {'found' if found else 'not found'} ({count} hit(s))")
            if found:
                any_recall_found = True

        hippo_stats = stats_data.get("hippocampus", {}) if isinstance(stats_data, dict) else {}
        mem_count = hippo_stats.get("total_memories", 0)
        graph_edges = hippo_stats.get("graph_edges", 0)

        recall_summary = "; ".join(recall_summary_parts) if recall_summary_parts else "no recall queries"
        n_turns = len(turns_data)

        experiment_log.record(
            hypothesis=f"Simulation goal: {goal}",
            method=f"{'Direct bridge injection of ' + str(n_turns) + ' campaign turns' if n_turns else 'Free-form simulation with orchestrator LLM'}",
            result=f"Memory recall: {recall_summary}. {mem_count} total memories, {graph_edges} graph edges.",
            conclusion=f"AUT formed {mem_count} episodic memories with {graph_edges} associative edges. Recall: {recall_summary}.",
            tags=["auto_recorded", "campaign" if n_turns else "freeform"],
            metrics={
                "any_recall_found": 1.0 if any_recall_found else 0.0,
                "total_memories": mem_count,
                "graph_edges": graph_edges,
                "campaign_turns": n_turns,
                "duration_s": sim_result.duration_s,
            },
        )

    exp_count = len(experiment_log)
    display_status(f"Researcher completed: {exp_count} experiments recorded")
    display_status(f"Sim result: {sim_result.turns} turns, {sim_result.total_actions} actions")

    # ── Phase 2: Writer ──────────────────────────────────────────────────
    display_status("Phase 2: Writing paper...")

    writer = WriterAgent(
        llm=research_llm,
        experiment_log=experiment_log,
        bus=bus,
        session_dir=session_dir,
    )
    draft = writer.run(goal)
    sections_written = len(draft.sections)
    display_status(f"Writer completed: {sections_written} sections written")

    # ── Phase 3: Reviewer (none without a paper: an empty draft would be reviewed, and accepted, as one) ──
    draft, review, revision_round, issues = _review_phase(
        writer,
        draft,
        research_llm=research_llm,
        experiment_log=experiment_log,
        bus=bus,
        session_dir=session_dir,
        goal=goal,
    )

    # ── Final report ─────────────────────────────────────────────────────
    duration = time.time() - start_time
    cost = 0.0
    if research_llm is not None:
        cost = getattr(research_llm, "session_cost", 0.0) or 0.0

    result = ResearchResult(
        goal=goal,
        experiments_count=exp_count,
        paper_path=str(draft.output_path) if draft.output_path else "",
        review_verdict=review.verdict,
        review_confidence=review.confidence,
        revision_rounds=revision_round,
        duration_s=duration,
        cost_usd=cost,
        aut_model=aut_model or "",
        orchestrator_model=orchestrator_model,
        session_id=session_id,
        finish_reason=sim_finish_reason,
    )

    _persist_research_result(result, session_dir, bus, review_issues=issues)

    # Print summary
    summary_lines = [
        "RESEARCH PROTOCOL COMPLETE",
        f"Goal: {goal}",
        f"Experiments: {exp_count}",
        f"Paper: {draft.output_path or 'none'}",
        f"Verdict: {review.verdict} (confidence: {review.confidence:.2f})",
        *([f"No paper: {issues[0]}"] if review.verdict == NO_PAPER_VERDICT else []),
        f"Revisions: {revision_round}",
        f"Duration: {duration:.1f}s",
    ]
    if cost > 0:
        summary_lines.append(f"Cost: ${cost:.4f}")
    summary_lines.append(f"Session: {session_dir}")
    display_summary(summary_lines)

    return result
