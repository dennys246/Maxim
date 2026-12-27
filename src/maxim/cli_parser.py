"""CLI argument parser for Maxim.

Extracted from cli.py for modularity.
"""

from __future__ import annotations

import argparse

from maxim.modes.definitions import RUN_MODES


def _add_tts_arguments(group: argparse._ArgumentGroup) -> None:
    """``--tts`` and ``--tts-model``: spoken responses, on the CLI or the robot (#1437)."""
    group.add_argument(
        "--tts",
        action="store_true",
        help="Speak responses (also MAXIM_TTS_ENABLED); refuses at start, exit 2, when it cannot play.",
    )
    group.add_argument(
        "--tts-model",
        type=str,
        default=None,  # None: MAXIM_TTS_MODEL, else the default voice
        help="TTS voice model name (default: $MAXIM_TTS_MODEL, else en_US-lessac-medium).",
    )


def _add_turn_cap_arguments(sim: argparse._ArgumentGroup) -> None:
    """The sim's turn flags: the cap (``--sim-max-turns``), ``--sim-run-full-turns`` and ``--sim-script``, whose
    length must equal the cap (``cli._sim_script_turns``)."""
    sim.add_argument(
        "--sim-max-turns",
        type=int,
        default=None,  # unset = 50 (cli._sim_turn_caps); --sim-script requires it given
        dest="sim_max_turns",
        metavar="N",
        help="Maximum simulation turns before forced termination. "
        "When reached, the stall detector injects a max_turns termination "
        "into the bridge so the report shows finish_reason='max_turns'. "
        "Default: 50.",
    )
    sim.add_argument(
        "--sim-script",
        type=str,
        default=None,
        dest="sim_script",
        metavar="PATH",
        help="A scripted narrator: a percept YAML (percepts: - cli_input: <line>) whose lines are sent to the agent "
        "one per turn, in place of the narrator's, before the run ends 'completed'. Only on a plain --sim \"<goal>\" "
        "run (no arc; refused with any other mode or driver flag), with --interactive false and --sim-max-turns "
        "equal to its line count; combines with --resume-sim.",
    )
    sim.add_argument(
        "--sim-run-full-turns",
        action="store_true",
        dest="sim_run_full_turns",
        help="Run every --sim-max-turns turn: the narrator's finish_simulation is refused before the cap (re-run "
        "harnesses use this so a phase cannot end early; observe-only sessions are exempt).",
    )


def _add_cloud_args(parser: argparse.ArgumentParser) -> None:
    """``_build_parser``'s cloud LLM provider options (moved verbatim for rule T when ``--cloud-lane`` became large-only,
    #1781)."""
    # ── Cloud LLM ──────────────────────────────────────────────────────
    cloud = parser.add_argument_group("cloud", "Cloud LLM provider options")
    cloud.add_argument(
        "--cloud-fallback",
        type=str,
        default=None,
        metavar="MODEL",
        help="Add a cloud model as fallback on the infer lane (e.g., claude-sonnet, gpt-4o-mini). "
        "Used when the primary (local/self-hosted) provider fails or is rate-limited.",
    )
    cloud.add_argument(
        "--cloud-lane",
        type=str,
        nargs=2,
        default=None,
        metavar=("LANE", "MODEL"),
        help="Serve the large lane from a cloud model (e.g., --cloud-lane large claude-haiku). Only 'large' is "
        "accepted: the medium and small lanes serve no model call, so naming them is refused (#1781).",
    )
    cloud.add_argument(
        "--cloud-budget",
        type=float,
        default=None,
        metavar="DOLLARS",
        help="Max session cost in USD for cloud providers (default: $5.00).",
    )


def _add_dm_argument(sim: argparse._ActionsContainer) -> None:
    """``--dm`` (moved out of ``_build_parser``, rule T, carrying the help text's edit: where ``--dm`` runs and where
    it is refused)."""
    sim.add_argument(
        "--dm",
        action="store_true",
        default=False,
        help="Dungeon Master mode. With --sim <path.yaml>: run as a DM campaign "
        "(redundant — campaign YAML is auto-detected). With --sim <goal>: run the "
        "generative narrative campaign runner labelled 'dm' on the goal's builtin arc "
        "(a goal that selects no arc is refused); it does NOT author campaign YAML "
        "(the architect path is not implemented). Refused anywhere else.",
    )


def _add_resume_sim_argument(sim: argparse._ActionsContainer) -> None:
    """``--resume-sim`` (moved out of ``_build_parser``, rule T, carrying #932's help text: how a session is named and
    that an unknown one is an error)."""
    sim.add_argument(
        "--resume-sim",
        type=str,
        default=None,
        metavar="SESSION_ID",
        help="Resume a previous simulation session by ID, path, or a prefix of exactly one session ID. "
        "Restores AUT memory state and provides previous findings as context. "
        'Taken by a goal string (--sim "<goal>") and --sim agent only. '
        "An unknown session, or a prefix of several, exits 1 before the run starts.",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="maxim",
        description=(
            "Maxim — bio-inspired cognitive architecture for AI agents.\n\n"
            "Quick start:\n"
            "  maxim                              Interactive menu\n"
            '  maxim --sim "test memory recall"   Run a simulation\n'
            "  maxim --llm claude-sonnet          Use Claude as the LLM backend\n"
            "  maxim --list-models                Show available models\n"
            "  maxim doctor                       Run environment diagnostics\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── Core ───────────────────────────────────────────────────────────
    core = parser.add_argument_group("core", "Runtime and model configuration")
    core.add_argument(
        "--display",
        type=str,
        default="bio",
        choices=["clean", "bio", "debug"],
        help="Output detail: bio (+ memory/learning annotations, DEFAULT), "
        "clean (narrative only), debug (+ full system traces).",
    )
    core.add_argument(
        "--interactive",
        nargs="?",
        const="true",
        default=None,
        help="Enable interactive terminal input. Use bare --interactive "
        "to enable, or --interactive false to disable. When unset, "
        "auto-enables for DM campaigns and disables for generative sims.",
    )
    core.add_argument(
        "--log-level",
        "--verbosity",
        type=int,
        default=1,
        choices=[0, 1, 2],
        dest="verbosity",
        help="Logging level: 0=warnings/errors, 1=info, 2=debug. "
        "Alias: --verbosity (deprecated, will be removed before 1.0).",
    )
    core.add_argument(
        "--mode",
        type=str,
        default="exploration",
        choices=list(RUN_MODES),
        help="Run mode: exploration (DEFAULT), agentic (full agent loop), "
        "sleep (audio-only), live (no training), train (update MotorCortex), "
        "reflection (memory consolidation).",
    )
    core.add_argument(
        "--operational-mode",
        type=str,
        default=None,
        choices=["passive", "active", "singularity"],
        help="Operational mode (capability) the operator grants at launch: passive, active, or singularity "
        "(code execution; logged loudly). Default: derived from the run mode. The agent itself can "
        "never raise it at runtime (#924); this flag is the human grant (#829).",
    )
    core.add_argument(
        "--language-model",
        "--llm",
        type=str,
        default=None,
        help="LLM profile name (overrides ~/.maxim/config/llm.json and $MAXIM_LLM_PROFILE).",
    )
    core.add_argument(
        "--auto-download",
        action="store_true",
        default=False,
        dest="auto_download",
        help="Skip the interactive 'download model? [y/N]' prompt and proceed "
        "with any GGUF download required for the active LLM profile. "
        "Equivalent to MAXIM_AUTO_DOWNLOAD_MODELS=1. Use in scripts and "
        "headless deployments.",
    )
    core.add_argument(
        "--llm-n-ctx",
        type=int,
        default=None,
        dest="llm_n_ctx",
        metavar="N",
        help="Override auto-computed llama.cpp n_ctx (context window). "
        "Use for tuning against specific VRAM budgets. Warning: a value "
        "above the formula estimate may OOM the GPU at load time.",
    )
    core.add_argument(
        "--embodiment",
        type=str,
        default=None,
        metavar="REF",
        help="SEM component reference for the agent's body (e.g. "
        "'weapons/rusty_sword'). Loads the component, auto-generates "
        "affordance tools, and wires the pain cascade through NAc. "
        "Works with --sim across all modes (since 0.6).",
    )
    core.add_argument(
        "--no-embodiment",
        action="store_true",
        default=False,
        help="Disable default embodiment in sim mode. By default, sims use "
        "bodies/base_humanoid so the agent has physical affordances. "
        "Pass this flag to run without a body (pre-0.7 behavior).",
    )
    core.add_argument(
        "--deep-embodiment",
        action="store_true",
        default=False,
        help="[experimental] Enable level-3 deep embodiment: per-sub-sensor "
        "damage routing via damage_affinities, individual sub-sensor "
        "exposure to the agent. Requires a capable LLM — level 2 "
        "(default) collapses sub-sensors to a single integrity value per "
        "body part. Env var: MAXIM_DEEP_EMBODIMENT=1.",
    )
    core.add_argument(
        "--epochs",
        type=int,
        default=0,
        help="Epochs to run Maxim for (0 = unlimited).",
    )
    core.add_argument(
        "--home-dir",
        default="data",
        help="Data directory for run artifacts (default: 'data').",
    )
    core.add_argument(
        "--list-models",
        action="store_true",
        help="List available LLM model profiles and exit.",
    )
    core.add_argument(
        "--delete-model",
        type=str,
        default=None,
        metavar="MODEL",
        help="Delete a downloaded local LLM model to free disk space.",
    )

    _add_cloud_args(parser)  # moved out for rule T (#1781)

    # ── Autonomy ───────────────────────────────────────────────────────
    autonomy = parser.add_argument_group("autonomy", "Agent autonomy and permissions")
    autonomy.add_argument(
        "--autonomy",
        type=str,
        default="planning",
        choices=["planning", "supervised", "autonomous"],
        help="Initial autonomy level: planning (propose only), supervised (act within bounds), "
        "autonomous (full agency).",
    )
    autonomy.add_argument(
        "--autonomy-duration",
        type=float,
        default=None,
        help="Limit autonomous mode to N seconds, then revert to supervised. "
        "Only applies when --autonomy autonomous is set.",
    )
    inet = autonomy.add_mutually_exclusive_group()
    inet.add_argument(
        "--internet-access",
        action="store_true",
        default=True,
        help="Enable internet access for search and fetch tools (default).",
    )
    inet.add_argument(
        "--no-internet",
        action="store_true",
        help="Disable internet access for all tools.",
    )

    # ── Memory ─────────────────────────────────────────────────────────
    _add_memory_args(parser)

    # ── Robot/Hardware ─────────────────────────────────────────────────
    _add_hardware_args(parser)

    # ── Agentic ────────────────────────────────────────────────────────
    agentic = parser.add_argument_group("agentic", "Agent loop display and logging")
    agentic.add_argument(
        "--no-agentic-console",
        action="store_true",
        dest="no_agentic_console",
        help="Disable agentic event output to console.",
    )

    # ── Simulation ─────────────────────────────────────────────────────
    sim = parser.add_argument_group("simulation", "Simulation mode (--sim)")
    sim.add_argument(
        "--sim",
        type=str,
        nargs="?",
        const="interactive",
        default=None,
        metavar="GOAL_OR_PATH",
        help="Run simulation. String: goal for generative campaign. "
        "YAML path: run scenario/campaign directly. "
        "'agent'/'research'/'benchmark': legacy mode aliases. "
        "No argument: interactive REPL.",
    )
    sim.add_argument(
        "--sim-goal",
        "--goal",
        type=str,
        default=None,
        dest="sim_goal",
        metavar="GOAL",
        help="Simulation goal (alternative to passing goal as --sim value). Alias: --goal",
    )
    _add_dm_argument(sim)
    sim.add_argument(
        "--reap-orphans",
        action="store_true",
        default=False,
        help="[experimental] Kill stale maxim sim processes detected at startup "
        "(safety net for runaway runs that may still be hitting the LLM backend). "
        "Equivalent to MAXIM_REAP_ORPHANS=1.",
    )
    _add_turn_cap_arguments(sim)
    sim.add_argument(
        "--research",
        action="store_true",
        help="[experimental] Generate research report (Writer + Reviewer agents) "
        "after simulation completes. Surface still evolving — see docs/user/stable_api.md.",
    )
    # --persona / --sim-persona were REMOVED in 1.1 (deprecated in 0.9; the
    # persona system was hard-deleted per
    # docs/plans/archive/persona_cleanup_and_mode_transition.md Stages 3-5).
    # Note: the short alias `--mode` is intentionally NOT added here because
    # the core run-mode flag at line 57 already owns that token (live/train/
    # reflection/sleep/agentic/exploration). Freeing `--mode` for sim use is
    # a separate breaking change with its own deprecation cycle.
    sim.add_argument(
        "--sim-mode",
        type=str,
        default=argparse.SUPPRESS,
        dest="sim_mode",
        metavar="MODE",
        help="Orchestrator flow-shape label recorded in reports/logs "
        "(default: generative; the dm/research/benchmark dispatch paths set "
        "their own). Free-form; replaced the removed --persona flag.",
    )
    sim.add_argument(
        "--aut-model",
        type=str,
        default=None,
        dest="aut_model",
        metavar="MODEL",
        help="Separate LLM for the agent-under-test (e.g., mistral-7b). "
        "Orchestrator/research agents use --language-model.",
    )
    sim.add_argument(
        "--aut-mode",
        type=str,
        default="llm-primary",
        dest="aut_mode",
        choices=["llm-primary", "substrate-primary"],
        metavar="MODE",
        help="[experimental] AUT action-selection mode. 'llm-primary' (default) "
        "uses the LLM to propose actions. 'substrate-primary' skips the LLM "
        "and proposes via NAc.recommend_action() — Phase -1 of the grounded "
        "language acquisition program. See "
        "docs/plans/grounded_language_acquisition.md.",
    )
    sim.add_argument(
        "--campaign",
        type=str,
        default=None,
        dest="campaign",
        metavar="PATH",
        help="Campaign YAML(s) for --sim research mode. Glob patterns accepted.",
    )
    sim.add_argument(
        "--continuous",
        action="store_true",
        help="Continuous simulation: never auto-complete, keep testing until /cancel.",
    )
    sim.add_argument(
        "--no-sim-env",
        action="store_true",
        help="Skip simulated filesystem with pain-triggering files (empty sandbox).",
    )
    sim.add_argument(
        "--sandbox",
        dest="sandbox_backend",
        type=str,
        default="auto",
        choices=["auto", "docker", "tmpdir"],
        help="Sandbox backend: 'auto' (Docker if available, else tmpdir), "
        "'docker' (requires Docker), 'tmpdir' (host-based isolation).",
    )
    sim.add_argument(
        "--sandbox-image",
        type=str,
        default="python:3.12-slim",
        metavar="IMAGE",
        help="Docker image for the sandbox container (default: python:3.12-slim).",
    )
    sim.add_argument(
        "--sandbox-network",
        type=str,
        default="none",
        choices=["none", "bridge", "host"],
        help="Container network mode: 'none' (isolated, default), 'bridge' (outbound traffic), 'host' (shared).",
    )
    _add_resume_sim_argument(sim)
    sim.add_argument(
        "--sim-report",
        type=str,
        default=None,
        metavar="PATH",
        help="Write scenario results to a JSON file (requires --sim).",
    )
    sim.add_argument(
        "--report-json",
        type=str,
        default=None,
        metavar="PATH",
        help="Emit the full SimulationReport as JSON. Use '-' for stdout, "
        "or a file path. Useful for CI / grading pipelines that need a "
        "structured artifact without parsing the human report.",
    )
    sim.add_argument(
        "--seed",
        type=int,
        default=None,
        metavar="N",
        help="Global deterministic seed. Sets PYTHONHASHSEED, random, numpy, "
        "and torch seeds for reproducible fixture runs. Byte-identical "
        "determinism requires fixture-driven mode (no live LLM).",
    )

    # ── Asset Foundry ─────────────────────────────────────────────────
    foundry = parser.add_argument_group("foundry", "Asset Foundry — LLM-driven SEM component generation")
    foundry.add_argument(
        "--foundry",
        type=str,
        default=None,
        metavar="THEME",
        help="[experimental] Run the Asset Foundry pipeline. Generates SEM "
        "components from a theme prompt, validates, tests, and scores them. "
        "Example: maxim --foundry 'cyberpunk weapons' --count 10",
    )
    foundry.add_argument(
        "--foundry-count",
        "--count",
        type=int,
        default=10,
        metavar="N",
        help="[experimental] Number of components to generate (default: 10).",
    )
    foundry.add_argument(
        "--foundry-genre",
        type=str,
        default="fantasy",
        metavar="GENRE",
        help="[experimental] Genre tag for generated components (default: fantasy).",
    )
    foundry.add_argument(
        "--foundry-category",
        type=str,
        default=None,
        metavar="CATEGORY",
        help="[experimental] Specific category (weapons, creatures, npcs, items, etc.). "
        "If omitted, distributes across categories.",
    )
    foundry.add_argument(
        "--foundry-dry-run",
        action="store_true",
        default=False,
        help="[experimental] Generate + validate only, skip gauntlet testing.",
    )

    # ── Auto-Curation ─────────────────────────────────────────────────
    curation = parser.add_argument_group("curation", "Pre-sim auto-curation of SEM components")
    curation.add_argument(
        "--auto-curate",
        action="store_true",
        default=False,
        help="[experimental] Before sim, check genre/category coverage and run "
        "foundry to fill gaps. Promoted components go to ~/.maxim/components/.",
    )
    curation.add_argument(
        "--curate-threshold",
        type=int,
        default=5,
        metavar="N",
        help="[experimental] Min components per genre/category before auto-curate triggers (default: 5).",
    )
    curation.add_argument(
        "--no-curate",
        action="store_true",
        default=False,
        help="[experimental] Explicit opt-out of auto-curation (overrides config defaults).",
    )

    # ── Debug/Trace ────────────────────────────────────────────────────
    dbg = parser.add_argument_group("debug", "Debug tracing and output filtering")
    dbg.add_argument(
        "--trace",
        "--debug",
        "--sim-debug",
        dest="debug",
        nargs="?",
        const="all",
        default=None,
        metavar="SUBSYSTEMS",
        help="Enable detailed bio-system traces to stderr. Without args: all. "
        "With args: comma-separated (e.g., --trace hippo,nac). "
        "Subsystems: hippo/memory, nac/causal/reward, atl/semantic, "
        "scn/temporal, all. --debug and --sim-debug are synonyms.",
    )
    dbg.add_argument(
        "--show",
        dest="show_channels",
        default=None,
        metavar="CHANNELS",
        help="Filter simulation output by channel. Comma-separated: "
        "bio, bio-only (learning mechanisms only), exec, sim, memory, safety, all (default). "
        "Example: --show bio-only",
    )

    # ── Benchmark ──────────────────────────────────────────────────────
    bench = parser.add_argument_group("benchmark", "Multi-model benchmarking (--benchmark)")
    bench.add_argument(
        "--benchmark",
        type=str,
        nargs="?",
        const="all",
        default=None,
        metavar="TIERS",
        help="Run tiered benchmarks. Values: tier1, tier2, tier3, all, or comma-separated. "
        "Requires --models. Without --campaign only tier1/all resolve to a shipped suite "
        "(cognitive_suite.yaml); tier2/tier3 name suites that do not exist — pass --campaign.",
    )
    bench.add_argument(
        "--models",
        type=str,
        default=None,
        metavar="MODEL1,MODEL2,...",
        help="Comma-separated model profiles for benchmarking.",
    )
    bench.add_argument(
        "--runs",
        type=int,
        default=1,
        metavar="N",
        help="Runs per model in benchmark (default: 1). Multiple runs enable variance measurement.",
    )
    bench.add_argument(
        "--benchmark-output",
        type=str,
        default=None,
        metavar="DIR",
        help="Output directory for benchmark reports (default: ~/.maxim/benchmarks).",
    )
    bench.add_argument(
        "--baseline",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to a previous benchmark_report.json for comparison.",
    )
    bench.add_argument(
        "--write-paper",
        action="store_true",
        default=False,
        dest="write_paper",
        help="Generate a comparative research paper from benchmark results.",
    )

    # ── Utilities ──────────────────────────────────────────────────────
    util = parser.add_argument_group("utilities", "Maintenance and generation tools")
    util.add_argument(
        "--clear-cache",
        action="store_true",
        help="Clear Python bytecode cache (__pycache__) before running.",
    )
    util.add_argument(
        "--audit-architecture",
        action="store_true",
        help="Audit layer imports against the reviewed accepted-debt baseline (utils/architecture_baseline.json) and exit; exit 1 on new, stale, or unreviewed findings.",
    )
    util.add_argument(
        "--generate-simulation",
        type=str,
        default=None,
        metavar="DESCRIPTION",
        help="[experimental] Generate a simulation scenario YAML from a natural language description.",
    )
    util.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        metavar="PATH",
        help="Output path for --generate-simulation (default: stdout).",
    )
    util.add_argument(
        "--last",
        nargs="?",
        const=1,
        type=int,
        default=None,
        metavar="N",
        help="Re-run a recent invocation. --last (most recent), --last 2 (second most recent).",
    )
    util.add_argument(
        "--show-last",
        action="store_true",
        help="Show the last saved invocation and exit.",
    )
    util.add_argument(
        "--clear-last",
        action="store_true",
        help="Clear the saved last invocation and exit.",
    )
    return parser


def _add_hardware_args(parser: argparse.ArgumentParser) -> None:
    """The ``hardware`` argument group: the robot's daemon name (``--robot-name``/``--robot``), ``--device`` and
    ``--unpinned`` (#1806 PR 1c), connection timeout, vision engine, audio, TTS and ``--comms``."""
    hw = parser.add_argument_group("hardware", "Robot and hardware options")
    # ``--robot`` is an explicit alias (#1806 PR 0): before, it worked only as an argparse prefix abbreviation of
    # ``--robot-name``. Defining it makes ``--rob``/``--robo`` ambiguous (an error), which cli-reference.md states.
    # The default is None, not ``$MAXIM_ROBOT_NAME``: the variable is read where the name is resolved
    # (``embodied_runtime.selfy.Maxim``), so a bare ``maxim`` with it set does not count as a robot run
    # (``cli._requested_run_action``) and a re-exec never replays an environment value as a typed flag.
    hw.add_argument(
        "--robot-name",
        "--robot",
        dest="robot_name",
        default=None,
        help="Reachy Mini daemon robot_name; alias --robot. Typing it starts the robot runtime "
        "(default: unset, then $MAXIM_ROBOT_NAME, else 'reachy_mini').",
    )
    # #1806 PR 1c (approach note §3.1): the strict selection surfaces. ``--device`` beats ``$MAXIM_DEVICE``; given
    # with --robot/--robot-name it is refused. Both are read by ``hardware/config.py::robot_request``; the re-exec
    # replays only what was typed (``cli_utils.reexec_with_mode``).
    hw.add_argument(
        "--device",
        dest="device",
        default=None,
        metavar="NAME",
        help="[experimental] Connect only the robots.yaml entry named exactly NAME (refused otherwise; an unpinned "
        "entry also needs --unpinned). Typing it starts the robot runtime. Env: $MAXIM_DEVICE.",
    )
    hw.add_argument(
        "--unpinned",
        action="store_true",
        default=False,
        help="Allow a robot without an identity check: an unpinned entry named by --device/$MAXIM_DEVICE, or any "
        "non-pinned robot when robots.yaml pins one.",
    )
    hw.add_argument(
        "--require-media",
        action="store_true",
        default=False,
        help="Refuse to start unless the robot's camera is live at connect (a frame within 5 s), rather than run "
        "without it or headless. Camera only; the microphone is not checked. Needs an explicit embodied --mode; "
        "enforced in exploration and live, and carried through sleep, train and reflection so a later switch back "
        "stays strict. [experimental]",
    )
    hw.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for the robot connection (default: 30).",
    )
    hw.add_argument(
        "--segmentation-model",
        type=str,
        default=None,
        help="Vision engine (default: rtm). Options: rtm, yolo (requires [yolo] extra).",
    )
    hw.add_argument(
        "--audio",
        type=str,
        default="true",
        help="Record + transcribe audio (True/False).",
    )
    hw.add_argument(
        "--audio_len",
        type=float,
        default=5.0,
        help="Seconds per transcription chunk (default: 5.0).",
    )
    _add_tts_arguments(hw)
    hw.add_argument(
        "--comms",
        action="store_true",
        help="Enable Twilio SMS/Voice communication (requires TWILIO_* env vars).",
    )


def _add_memory_args(parser: argparse.ArgumentParser) -> None:
    """The ``memory`` argument group: persistence paths, embeddings, ``--clear-memory`` and its ``--yes``."""
    memory = parser.add_argument_group("memory", "Persistent memory management")
    memory.add_argument(
        "--memory-path",
        type=str,
        default=None,
        help="Path for memory persistence (agentic mode). Default: {home_dir}/memory/memories.json",
    )
    memory.add_argument(
        "--reset",
        action="store_true",
        help="Reset memory on startup (agentic mode).",
    )
    memory.add_argument(
        "--enable-embeddings",
        action="store_true",
        help="Enable embedding-based memory similarity (requires sentence-transformers).",
    )
    memory.add_argument(
        "--clear-memory",
        type=str,
        nargs="?",
        const="all",
        default=None,
        metavar="TYPE",
        help=(
            "Clear persistent memory in the data home (~/.maxim or $MAXIM_DATA_HOME; also --home-dir when "
            "passed) and exit. Lists what it will delete and asks first (see --yes). "
            "Agent stores (cleared in every agent home: agents/<id>/, memory/, orchestrator/, sessions/): "
            "hippo, nac, ec, scn, atl, angular_gyrus, cerebellum, memory_hub "
            "(nac and ec are a pair — clearing either clears both). "
            "Global learners: focus, bounds, escalation, fear, threshold, pain, statistician, significance, "
            "short_term, cross_layer, semantic, tool_index. Also: planning, runtime_state (the loop's per-run "
            "state snapshots). Use 'all' (default) for everything; "
            "sim_reports/ (run archives) is never cleared. Can specify multiple comma-separated types."
        ),
    )
    memory.add_argument(
        "--yes",
        action="store_true",
        help=(
            "Confirm --clear-memory without asking. Without it, --clear-memory lists what it will delete and "
            "asks at a terminal, and refuses when stdin is not a terminal."
        ),
    )
