from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, NoReturn

from maxim.cli_parser import _build_parser

if TYPE_CHECKING:
    from maxim.exceptions import CliOptionsRefused
from maxim.utils.data_management import build_home
from maxim.utils.logging import configure_logging, log_exception

# Extracted to cli_utils.py — re-export for backward compatibility
from maxim.cli_utils import (
    normalize_epoch_value as _normalize_epoch_value,
    normalize_args as _normalize_args,
    gpu_available as _gpu_available,
    check_gpu_status as _check_gpu_status,
    configure_cpu_fallback_model as _configure_cpu_fallback_model,
    reexec_with_mode as _reexec_with_mode,
    clear_python_cache as _clear_python_cache,
    explicit_flag as _explicit_flag,
    clear_memory as _clear_memory,  # noqa: F401  (re-exported)
)

# Re-export MEMORY_PATHS for any external consumers
from maxim.cli_utils import MEMORY_PATHS  # noqa: F401


# ── Discrete subcommand handlers (extracted from main() for clarity) ────────


def _simulation_result_exit_code(result: object) -> int:
    """Return process status for a structured simulation result."""
    from maxim.simulation.sim_types import simulation_exit_code

    return simulation_exit_code(str(getattr(result, "finish_reason", "") or ""))


def _research_result_exit_code(result: object) -> int:
    """Combine research-review semantics with its underlying sim integrity."""
    sim_code = _simulation_result_exit_code(result)
    if sim_code:
        return sim_code
    from maxim.simulation.research_orchestrator import NO_PAPER_VERDICT

    return 1 if getattr(result, "review_verdict", "") in ("reject", NO_PAPER_VERDICT) else 0  # no paper: a failed run


def _resolve_mode(args, default: str = "generative") -> str:
    """Resolve the --sim-mode arg, falling back to the supplied default."""
    return getattr(args, "sim_mode", default) or default


def _handle_list_models() -> int:
    """Print all known LLM profiles grouped by backend, then return 0.

    Used by ``maxim --list-models``. The grouping (local llama / local torch /
    cloud anthropic / cloud openai / cloud other) mirrors what users actually
    care about when picking a model.
    """
    from maxim.models.language.config import iter_profiles, profile_aliases
    from maxim.runtime.lane_backends import _profile_has_local_file, _read_persisted_model

    local_llama: list[str] = []
    local_torch: list[str] = []
    cloud_anthropic: list[str] = []
    cloud_openai: list[str] = []
    cloud_other: list[str] = []

    alias_table = profile_aliases()
    for name, profile in iter_profiles():
        aliases = [a for a, v in alias_table.items() if v == name and a != name]
        alias_str = f"  (also: {', '.join(aliases[:2])})" if aliases else ""
        backend = profile.get("backend", "")
        n_ctx = profile.get("n_ctx", 0)
        ctx_str = f"{n_ctx // 1000}K" if n_ctx >= 1000 else str(n_ctx)

        if profile.get("cloud"):
            env = profile.get("api_key_env", "")
            key_set = bool(os.environ.get(env)) if env else False
            status = "✓ ready" if key_set else f"needs {env}"
            base_url = profile.get("base_url", "")
            provider = ""
            if "anthropic" in backend:
                provider = "Anthropic"
            elif "generativelanguage.googleapis" in base_url:
                provider = "Google"
            elif "groq.com" in base_url:
                provider = "Groq"
            elif "together.xyz" in base_url:
                provider = "Together"
            elif "fireworks.ai" in base_url:
                provider = "Fireworks"
            elif "mistral.ai" in base_url:
                provider = "Mistral"
            elif "deepseek.com" in base_url:
                provider = "DeepSeek"
            elif "openai" in backend:
                provider = "OpenAI"

            line = f"  {name:30s} {ctx_str:>6s} ctx  [{status}]"
            if backend == "anthropic":
                cloud_anthropic.append(line)
            elif backend == "openai" and not base_url:
                cloud_openai.append(line)
            else:
                cloud_other.append(f"  {name:30s} {ctx_str:>6s} ctx  {provider:10s} [{status}]")
        else:
            downloaded = _profile_has_local_file(name)
            status = "✓ downloaded" if downloaded else "not downloaded"
            backend_label = "torch" if backend == "pytorch" else "llama.cpp"
            line = f"  {name:30s} {ctx_str:>6s} ctx  ({backend_label})  [{status}]{alias_str}"
            if backend == "pytorch":
                local_torch.append(line)
            else:
                local_llama.append(line)

    print("═══ Local Models (requires GPU + downloaded model) ═══\n")
    if local_llama:
        print(" llama.cpp backend:")
        for line in local_llama:
            print(line)
    if local_torch:
        print("\n PyTorch/Transformers backend:")
        for line in local_torch:
            print(line)

    print("\n═══ Cloud Models (requires API key) ═══\n")
    if cloud_anthropic:
        print(" Anthropic (Claude):")
        for line in cloud_anthropic:
            print(line)
    if cloud_openai:
        print("\n OpenAI:")
        for line in cloud_openai:
            print(line)
    if cloud_other:
        print("\n Other providers:")
        for line in cloud_other:
            print(line)

    persisted = _read_persisted_model()
    current = os.environ.get("MAXIM_LLM_PROFILE", "") or persisted or "mistral-7b"
    print(f"\n═══ Active: {current} ═══")
    print("\nSet model: maxim --llm <model-name>")
    print("Download:  python -m maxim.models.download --llm <model-name>")
    print("Delete:    maxim --delete-model <model-name>")
    return 0


def _handle_delete_model(name: str) -> int:
    """Delete the requested local model and return 0."""
    from maxim.models.language.config import normalize_llm_profile
    from maxim.models.download import delete_llm

    canonical = normalize_llm_profile(name) or name
    if delete_llm(canonical):
        print("Done.")
    else:
        print("\nAvailable local models: python -m maxim.models.download --list")
    return 0


def _cli_local_router(profile: str, *, fallback_user: str) -> Any | None:
    """The router foundry and auto-curate build from ``--llm`` (#1396): the consent gate asks first, on the main thread.

    These paths dispatch before the agent stack, so no preflight asked. Without this the backend's warmup refuses a
    missing model (it never prompts), and the run falls back to templates without the operator ever being asked.
    None when the model is missing and was not downloaded (or the LLM is disabled): the caller takes its template
    fallback, and no warmup runs. Built by ``models/download.py::consented_router``, the one consented builder (#1396
    bullet 2), asking as ``consent_interactive()`` allows (the main thread only, #1658); the library check never
    prints, so the CLI prints its one line here, naming the cause and that ``fallback_user`` ("foundry", "curation")
    takes the template fallback.
    """
    from maxim.models.download import consent_interactive, consented_router
    from maxim.models.language.config import load_llm_config

    router, cause = consented_router(load_llm_config(profile_override=profile), interactive=consent_interactive())
    if router is None:
        print(f"  WARNING: {_model_unavailable_reason(cause)} — {fallback_user} will use template fallback.")
    return router


def _model_unavailable_reason(cause: str | None) -> str:
    """Why a router build gave no router, for the CLI's one line (the library check logs, never prints; #1396)."""
    from maxim.models.download import LLM_DISABLED
    from maxim.models.language.types import LocalModelUnavailable

    if cause == LLM_DISABLED:
        return "the LLM is disabled in ~/.maxim/config/llm.json"
    if cause == LocalModelUnavailable.MODEL_PATH_MISSING:
        return "the router's model_path does not exist (fix model_path in ~/.maxim/config/llm.json)"
    return "LLM model not available (run: maxim --list-models to see available models)"


def _print_model_unavailable(cause: str | None) -> None:
    """The CLI's line for a router whose model stayed unusable (the library check logs, never prints; #1396)."""
    reason = _model_unavailable_reason(cause)
    print(f"  {reason[0].upper()}{reason[1:]}.")


def _write_benchmark_paper(runner: Any, report: Any, report_dir: Any) -> None:
    """``--write-paper``: the benchmark's comparative paper, or the one line saying why there is none (#1680)."""
    from maxim.simulation.benchmark import PAPER_NO_TEXT

    print("  Generating comparative paper...")
    paper_path, cause = runner.write_paper(report, report_dir)
    if paper_path is not None:
        print(f"  Paper saved: {paper_path}\n")
    elif cause == PAPER_NO_TEXT:
        print("  No paper: the LLM returned no text for any section (see the Writer warnings in the log).\n")
    else:
        print(f"  No paper: {_model_unavailable_reason(cause)}.\n")


def _cli_llm_profile(args: Any) -> str | None:
    """The model ``--llm`` named (``args.language_model``, already normalized by ``cli_utils``), or None without it.

    Handed to the run's router builds as their explicit profile (``start_simulation_mode(llm_profile=)``), so a named
    model that is missing and not downloaded refuses the run (#1396 bullet 2) instead of reading as an implicit choice
    through ``MAXIM_LLM_PROFILE``, which other code also sets implicitly."""
    return str(getattr(args, "language_model", "") or "").strip() or None


def _refuse_if_named_model_missing(args: Any, exec_agent: Any) -> None:
    """ExecAgent's router was refused its model: when that model is the one ``--llm`` named, the run refuses, typed
    (``LocalModelUnavailable``, exit 2; owner decision OD2, #1396). A model the operator never named (an llm.json
    ``agent_profiles.exec_agent`` override, an implicit default) leaves the run going without the LLM, after the CLI's
    printed line (the library check only logs)."""
    from maxim.models.language.config import normalize_llm_profile
    from maxim.models.language.types import LocalModelUnavailable

    named = normalize_llm_profile(_cli_llm_profile(args))
    refused = getattr(exec_agent, "_refused_profile", None)
    if named and refused and normalize_llm_profile(refused) == named:
        cause = getattr(exec_agent, "_refused_cause", None) or LocalModelUnavailable.NOT_DOWNLOADED
        raise LocalModelUnavailable(named, cause=cause)
    if refused:
        _print_model_unavailable(getattr(exec_agent, "_refused_cause", None))


def _cli_agentic_agent(args: Any, memory_path: str) -> Any:
    """The CLI agentic path's ``MaximAgent``, on the ``--llm`` profile (moved out of ``_main_impl``, rule T, #1228).

    ``shared_router=BUILD_OWN`` on purpose: this path's router is built by ExecAgent itself, with ``consent="ask"`` on
    the main thread (:func:`_cli_agentic_llm_worker`), so the CLI hands the agent no router."""
    from maxim.agents import MaximAgent
    from maxim.agents.exec_agent import BUILD_OWN
    from maxim.utils.call_identity import CallRole

    # Get LLM profile
    llm_profile = str(getattr(args, "language_model", "") or "").strip()
    if not llm_profile:
        llm_profile = "mistral-7b-instruct-v0.2"

    # Create the agentic agent
    return MaximAgent(
        llm_profile=llm_profile,
        memory_persistence_path=memory_path,
        data_folder=args.home_dir,
        enable_embeddings=bool(getattr(args, "enable_embeddings", False)),
        reset_on_startup=bool(getattr(args, "reset", False)),
        shared_router=BUILD_OWN,
        role=CallRole.AGENT,  # #1227: the operator's own agent, outside any simulation
    )


def _cli_autonomy_controller(initial_level: Any, allowed_tools: set[str], registry: Any) -> Any:
    """The CLI agentic run's AutonomyController (moved out of ``_main_impl`` for #1729, rule T): the supervision
    policy's sensible defaults, and the voice ceiling's tool resolver built from the run's registry (#1729)."""
    from maxim.agents.autonomy import AutonomyController, SafetyConstraints, SupervisionPolicy
    from maxim.runtime.config_loader import resolve_voice_max_actions_per_minute
    from maxim.runtime.tool_policy import ToolResolver

    supervision_policy = SupervisionPolicy(
        allowed_tools=allowed_tools,
        forbidden_tools={"execute_file", "delete_file"},
        min_confidence_autonomous=0.7,
        requires_confirmation={"write_file", "bash"},  # bash requires confirmation for safety
    )
    return AutonomyController(
        initial_level=initial_level,
        safety_constraints=SafetyConstraints(),
        supervision_policy=supervision_policy,
        tool_resolver=ToolResolver(registry),  # the voice ceiling reads the run's registry (#1729)
        voice_max_actions_per_minute=resolve_voice_max_actions_per_minute(),
    )


def _cli_agentic_llm_worker(
    agentic_agent: Any,
    args: Any,
    logger: Any,
    *,
    embodiment_ref: Any,
    component_registry: Any,
) -> Any | None:
    """The CLI agentic path's LLM worker, on ExecAgent's router (the LLM lives inside ExecAgent, not MaximAgent).

    The router is built with ``consent="ask"``, so the consent gate may prompt here, on the main thread, before any
    warmup (#1343, #1396). A model that stays missing gives no worker, never a warmed router on a missing file: the
    ``--llm`` model refuses the run (:func:`_refuse_if_named_model_missing`), any other runs without the LLM. Moved out
    of ``_main_impl`` (rule T)."""
    from maxim.agents.llm_worker import LLMWorker
    from maxim.utils.call_identity import CallRole

    llm_worker = None
    llm_router = None
    # Trigger lazy LLM + router init via ExecAgent
    if hasattr(agentic_agent, "exec_agent"):
        agentic_agent.exec_agent._ensure_llm()
        llm_router = agentic_agent.exec_agent._ensure_router(consent="ask")
        if llm_router is None:
            _refuse_if_named_model_missing(args, agentic_agent.exec_agent)
    if llm_router is not None:
        if hasattr(llm_router, "warmup"):
            llm_router.warmup()
        # In simulation mode, wait for LLM to be fully loaded before starting
        _is_sim = getattr(args, "sim", None) is not None
        if _is_sim and hasattr(llm_router, "wait_ready"):
            logger.info("Waiting for LLM to load (simulation mode)...")
            if llm_router.wait_ready(timeout=120.0):
                logger.info("LLM ready")
            else:
                logger.warning("LLM failed to load — simulation will use fallback responses")
                print("  WARNING: LLM failed to load. Simulation will not produce real responses.")
                print("  Ensure model is downloaded. Run: maxim --list-models")
        logger.info("LLM router initialized: %s", llm_router)
        llm_worker = LLMWorker(
            llm_router,
            n_ctx=getattr(llm_router, "n_ctx", 4096),
            token_counter=(llm_router.get_token_counter() if hasattr(llm_router, "get_token_counter") else None),
            role=CallRole.AGENT,
        )
        llm_worker.start()
        # B3: Enable Acting Coach when embodiment tools are available
        if embodiment_ref is not None:
            from maxim.prompts.acting_coach import acting_coach_config_from_env

            llm_worker.acting_coach = acting_coach_config_from_env()
            llm_worker.is_embodied = True

            # E2: Inject entity context (sensors, affordances, failure
            # triggers) into the AUT prompt so the agent knows what
            # physical capabilities it has.
            if component_registry is not None:
                try:
                    _entity_raw = component_registry.get(embodiment_ref)
                    llm_worker.entity_spec = _entity_raw.get("entity", _entity_raw)
                except Exception as _e:
                    logger.debug("Entity context injection failed: %s", _e)
    return llm_worker


def _handle_clear_memory(scope: str, args: Any, raw_argv: Sequence[str] | None) -> int:
    """``--clear-memory``: the data home (and ``--home-dir`` when named), confirmed first (#1337)."""
    from maxim.cli_utils import run_clear_memory

    return run_clear_memory(
        scope,
        home_dir=args.home_dir,
        home_dir_explicit=_explicit_flag(raw_argv, "--home-dir"),
        assume_yes=bool(getattr(args, "yes", False)),
    )


def _handle_clear_cache(args: Any) -> None:
    """``--clear-cache``: remove ``__pycache__`` directories (then the run continues)."""
    if bool(getattr(args, "clear_cache", False)):
        removed = _clear_python_cache()
        print(f"Cleared {removed} __pycache__ director{'y' if removed == 1 else 'ies'}.", file=sys.stderr)


def _llm_backend_available() -> bool:
    """Best-effort check that *some* LLM backend is usable.

    True if a cloud API key is set, LLM is explicitly enabled, a remote/peer
    URL is configured, or a local backend package is importable. Uses
    ``find_spec`` (no heavy import) so it's cheap to call from the menu.
    """
    import importlib.util

    from maxim.cli_utils import _CLOUD_API_KEY_TO_PROFILE

    if any(os.environ.get(name, "").strip() for name, _ in _CLOUD_API_KEY_TO_PROFILE):
        return True
    if os.environ.get("MAXIM_LLM_ENABLED", "").strip() == "1":
        return True
    if os.environ.get("MAXIM_LANE_LARGE_REMOTE_URL", "").strip():
        return True
    return any(importlib.util.find_spec(mod) is not None for mod in ("llama_cpp", "transformers"))


def _bare_maxim_menu() -> int:
    """Interactive menu for bare ``maxim`` invocation (no args).

    Discovers available campaigns from scenarios/campaigns/*.yaml,
    presents a Rich-styled menu, and dispatches to the appropriate mode.
    Ctrl+C during a sim returns to the menu instead of exiting.
    """
    from pathlib import Path

    from maxim import cli_signals, get_version_info
    from maxim.utils.cancellation import interruptible, stop_noted

    version = get_version_info().get("version", "dev")

    # Try to use Rich for styled output; fall back to plain text.
    _rich = False
    try:
        from rich.console import Console

        console = Console()
        _rich = True
    except ImportError:
        console = None  # type: ignore[assignment]

    # ── Discover campaigns (once) ─────────────────────────────────────
    campaigns: list[tuple[str, Path]] = []
    try:
        import yaml

        search_dirs = []
        bundled = Path(__file__).parent / "_data" / "campaigns"
        if bundled.is_dir():
            search_dirs.append(bundled)
        cwd_campaigns = Path("scenarios/campaigns")
        if cwd_campaigns.is_dir():
            search_dirs.append(cwd_campaigns)

        seen: set[str] = set()
        for d in search_dirs:
            for p in sorted(d.glob("*.yaml")):
                try:
                    with open(p) as f:
                        raw = yaml.safe_load(f)
                    if isinstance(raw, dict) and "campaign" in raw and "encounters" in raw:
                        name = (
                            raw.get("campaign", {}).get("name", p.stem)
                            if isinstance(raw.get("campaign"), dict)
                            else p.stem
                        )
                        if p.stem not in seen:
                            campaigns.append((name, p))
                            seen.add(p.stem)
                except Exception:
                    pass
    except ImportError:
        pass

    # ── Build options list (once) ─────────────────────────────────────
    options: list[tuple[str, str]] = []
    options.append(("Interactive chat", "interactive"))
    options.append(("Generative simulation (enter a goal)", "generative"))
    for name, _path in campaigns:
        options.append((name, f"campaign:{_path}"))
    options.append(("Run diagnostics (maxim doctor)", "doctor"))
    options.append(("Show help", "help"))

    # ── Warn once if no LLM backend is configured ─────────────────────
    # Chat and simulations all need a model; a bare `pip install pymaxim`
    # ships none, so surface the install/setup hint before the user picks
    # an option that would otherwise fail later.
    if not _llm_backend_available():
        _warn_lines = [
            "No LLM backend detected — chat and simulations need a model.",
            "  Cloud:  pip install 'pymaxim[llm-anthropic]'  then export ANTHROPIC_API_KEY=...",
            "  Local:  pip install 'pymaxim[llm-llama,llm-server]'",
            "  Then run 'maxim doctor' to verify your setup.",
        ]
        if _rich:
            console.print(f"[bold yellow]⚠ {_warn_lines[0]}[/bold yellow]")
            for _line in _warn_lines[1:]:
                console.print(f"[dim]{_line}[/dim]")
        else:
            print(f"⚠ {_warn_lines[0]}")
            for _line in _warn_lines[1:]:
                print(_line)

    # ── Menu loop — Ctrl+C returns here ───────────────────────────────
    while True:
        if _rich:
            _render_rich_menu(console, version, options, campaigns)
        else:
            _render_plain_menu(version, options, campaigns)

        try:
            with interruptible():  # a stop signal after a session wakes the read (#1344)
                if _rich:
                    raw_choice = console.input(
                        f"  [bold dark_goldenrod]Choose [1-{len(options)}]:[/bold dark_goldenrod] "
                    ).strip()
                else:
                    raw_choice = input(f"  Choose [1-{len(options)}]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not raw_choice:
            return 0

        try:
            choice_idx = int(raw_choice) - 1
        except ValueError:
            if _rich:
                console.print(f"  [red]Invalid choice: {raw_choice}[/red]")
            else:
                print(f"  Invalid choice: {raw_choice}")
            continue

        if choice_idx < 0 or choice_idx >= len(options):
            if _rich:
                console.print(f"  [red]Invalid choice: {raw_choice}[/red]")
            else:
                print(f"  Invalid choice: {raw_choice}")
            continue

        _label, action = options[choice_idx]

        # ── Dispatch ──────────────────────────────────────────────────
        if action == "help":
            _show_help(console if _rich else None)
            continue

        if action == "doctor":
            from maxim.doctor.cli import run_doctor_subcommand

            run_doctor_subcommand([])
            continue

        try:
            _run_menu_choice(action)
        except KeyboardInterrupt:
            print("\n")
        if stop_noted():  # a process stop ends the menu: a later sim would refuse (owner decision 2026-11-02)
            return 0
        cli_signals.left_sim_mode()


def _render_rich_menu(console, version, options, campaigns) -> None:
    """Render the menu using Rich panels matching the Maxim display style."""
    from rich.panel import Panel
    from rich.text import Text

    # Title panel (matches MaximDisplay dark_violet style)
    console.print(
        Panel(
            Text(f"v{version} — bio-inspired cognitive architecture", style="italic"),
            title="[bold dark_violet]Maxim[/bold dark_violet]",
            border_style="dark_violet",
        )
    )

    # Build menu content
    lines = Text()
    idx = 1

    lines.append("\n  Start a session\n", style="bold dark_goldenrod")
    lines.append(f"    {idx}. ", style="dim")
    lines.append(f"{options[0][0]}\n", style="bold white")
    idx += 1
    lines.append(f"    {idx}. ", style="dim")
    lines.append(f"{options[1][0]}\n", style="bold white")
    idx += 1

    if campaigns:
        lines.append("\n  Run a campaign\n", style="bold dark_goldenrod")
        for name, _path in campaigns:
            lines.append(f"    {idx}. ", style="dim")
            lines.append(f"{name}\n", style="white")
            idx += 1

    lines.append("\n  Utilities\n", style="bold dark_goldenrod")
    for i in range(len(campaigns) + 2, len(options)):
        lines.append(f"    {idx}. ", style="dim")
        lines.append(f"{options[i][0]}\n", style="white")
        idx += 1

    console.print(Panel(lines, border_style="dim"))


def _render_plain_menu(version, options, campaigns) -> None:
    """Plain-text fallback menu (no Rich)."""
    print(f"\n  Maxim v{version} — bio-inspired cognitive architecture\n")
    idx = 1
    print("  Start a session:")
    print(f"    {idx}. {options[0][0]}")
    idx += 1
    print(f"    {idx}. {options[1][0]}")
    idx += 1
    if campaigns:
        print("\n  Run a campaign:")
        for name, _path in campaigns:
            print(f"    {idx}. {name}")
            idx += 1
    print("\n  Utilities:")
    for i in range(len(campaigns) + 2, len(options)):
        print(f"    {idx}. {options[i][0]}")
        idx += 1
    print()


def _show_help(console) -> None:
    """Show help text, styled if Rich is available."""
    lines = [
        'maxim --sim "test memory"        Run a generative simulation',
        "maxim --sim heist_v1.yaml        Run a YAML campaign",
        "maxim --sim interactive           Interactive chat session",
        "maxim doctor                      Check your environment",
        "maxim --list-models               See available LLM models",
        "maxim --help                      Full option reference",
    ]
    if console is not None:
        from rich.panel import Panel

        content = "\n".join(f"  {ln}" for ln in lines)
        console.print(Panel(content, title="[bold]Usage[/bold]", border_style="dim"))
    else:
        print("\n  Usage: maxim [OPTIONS]\n")
        for ln in lines:
            print(f"  {ln}")
        print()


def _setup_interactive_display() -> None:
    """Set up MaximDisplay for interactive mode (shared by menu + CLI paths)."""
    try:
        from maxim.interactive.display import create_display
        from maxim.simulation.sim_logger import (
            set_active_display,
            set_interactive_mode,
        )

        set_interactive_mode("on")

        # Set display tier to "bio" so bio-system events (hippocampus,
        # NAc, pain, etc.) are visible.  Without this the default CLEAN
        # tier filters them out.
        try:
            from maxim.simulation.sim_logger import set_display_tier

            set_display_tier("bio")
        except Exception:
            pass

        display = create_display("auto")
        if display is not None:
            display.start()
            set_active_display(display)
    except Exception:
        pass


def _apply_sim_report_flags(args: Any) -> int | None:
    """Cross-flag validation of ``--sim-report`` / ``--report-json`` (each needs ``--sim``): 1 on a misuse, else None
    after exporting ``--report-json``. Moved verbatim out of ``_main_impl`` (rule T) by #1396."""
    if getattr(args, "sim_report", None) and getattr(args, "sim", None) is None:
        print("Error: --sim-report requires --sim.", file=sys.stderr)
        return 1
    if getattr(args, "report_json", None) and getattr(args, "sim", None) is None:
        print("Error: --report-json requires --sim.", file=sys.stderr)
        return 1
    # --report-json is read by simulation/orchestrator.py via environment
    # rather than by threading through start_simulation_mode's signature
    # (which has 5+ invocation sites).  Set it once here and let the
    # orchestrator emit when it builds the report.
    _report_json_arg = getattr(args, "report_json", None)
    if _report_json_arg:
        os.environ["MAXIM_REPORT_JSON"] = _report_json_arg
    return None


def _run_menu_choice(action: str) -> None:
    """One bare-``maxim`` menu choice is one run: its own armed download-decline scope (#1396), so a "no" in one choice
    never refuses the next, and nothing from the CLI's outer scope carries into it."""
    from maxim.models.download import download_decline_scope

    with download_decline_scope(armed=True):
        _run_menu_sim(action)


def _run_menu_sim(action: str) -> None:
    """Run a sim from the menu. Raises KeyboardInterrupt to return to menu."""
    from pathlib import Path

    from maxim import cli_signals
    from maxim.exceptions import EXPECTED_RUN_STOPS
    from maxim.utils.cancellation import interruptible

    cli_signals.entered_sim_mode()  # a stop from here on exits 4 (#1344)
    # For generative sims, get the goal BEFORE starting the display
    # (Rich Live + input() conflict).
    goal = None
    if action == "generative":
        try:
            with interruptible():
                goal = input("  Enter simulation goal: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not goal:
            print("  No goal entered.")
            return

    _setup_interactive_display()

    if action == "interactive":
        from maxim.simulation.orchestrator import start_simulation_mode

        start_simulation_mode(
            goal="open interactive session — respond to user input naturally",
            max_turns=200,
        )

    elif action == "generative":
        from maxim.simulation.orchestrator import start_simulation_mode

        start_simulation_mode(
            goal=goal,
            max_turns=200,
        )

    elif action.startswith("campaign:"):
        campaign_path = Path(action.split(":", 1)[1])
        try:
            from maxim.simulation.dm_schema import load_campaign, validate_campaign
            from maxim.embodiment.component_registry import ComponentRegistry

            registry = ComponentRegistry(campaign_dir=str(campaign_path.parent))
            dm_campaign = load_campaign(campaign_path, registry=registry)
            errors = validate_campaign(dm_campaign)
            if errors:
                print(f"  Campaign validation failed ({len(errors)} errors):")
                for e in errors:
                    print(f"    - {e}")
                return

            from maxim.simulation.orchestrator import start_simulation_mode

            start_simulation_mode(
                goal=f"dm:{dm_campaign.name}",
                mode="dm",
                dm_campaign=dm_campaign,
                max_turns=100,
            )
        except KeyboardInterrupt:
            raise
        except EXPECTED_RUN_STOPS:  # a refusal, a broken model config or a pending stop: not "failed to load" (#1866)
            raise
        except Exception as e:
            print(f"  Failed to load campaign: {e}")

    # Clean up display + reset all sim globals so state doesn't leak
    # into the next sim if the user returns to the menu.
    try:
        from maxim.simulation.sim_logger import (
            get_active_display,
            reset_sim_display_state,
            set_active_display,
        )

        display = get_active_display()
        if display is not None:
            display.stop()
            set_active_display(None)
        reset_sim_display_state()
        # Reset SEM tool discovery module-level state between sims
        from maxim.tools.discovery import reset_discovery_state

        reset_discovery_state()
    except Exception:
        pass


def _dispatch_hivemind_cli(raw_argv: list[str]) -> int | None:
    """Route the substrate / oasis / hive command family; None if not one of them.

    Kept out of ``_main_impl`` so adding sibling verbs (the 1.2 P2P `oasis`/`hive`
    groups) doesn't grow that god function (roadmap 1.1.x item 16.4). Lazy imports
    inside each branch keep the heavy runtime off the fast subcommand path.
    """
    if not raw_argv:
        return None
    verb = raw_argv[0]
    if verb == "substrate":
        # Hivemind shareability (v1_refinement.md §B5 PR D) — substrate snapshot
        # bundle compose + extract, round-tripping NAc + EC state via a portable zip.
        from maxim.hivemind.cli import run_substrate_subcommand

        return run_substrate_subcommand(raw_argv[1:])
    if verb == "oasis":
        # Server side of the 1.2 P2P exchange (Slice C): serve the endpoints with
        # an OasisStore, publish signed releases into the Queen tier.
        from maxim.hivemind.oasis_cli import run_oasis_subcommand

        return run_oasis_subcommand(raw_argv[1:])
    if verb == "hive":
        # Consumer side: the static Oasis registry, plus fetch+ingest and
        # push-to-experimental over the Slice-B client.
        from maxim.hivemind.hive_cli import run_hive_subcommand

        return run_hive_subcommand(raw_argv[1:])
    return None


def _dispatch_tool_cli(raw_argv: list[str]) -> int | None:
    """Route the serve / tunnel / doctor / device / connect / bench / roy / model / llm subcommands; None if not one of them.

    Moved verbatim out of ``_main_impl`` (#1344 PR 3b, rule T) when ``llm`` was added: the same lazy imports per branch.
    """
    if raw_argv and raw_argv[0] == "serve":
        from maxim.console import run_serve_subcommand

        _read_advisories_at_run_start()
        return run_serve_subcommand(raw_argv[1:])
    if raw_argv and raw_argv[0] == "tunnel":
        from maxim.tunnel import run_tunnel_subcommand

        return run_tunnel_subcommand(raw_argv[1:])
    if raw_argv and raw_argv[0] == "doctor":
        from maxim.doctor import run_doctor_subcommand

        return run_doctor_subcommand(raw_argv[1:])
    if raw_argv and raw_argv[0] == "device":
        from maxim.cli_device import run_device_subcommand

        return run_device_subcommand(raw_argv[1:])
    if raw_argv and raw_argv[0] == "connect":
        from maxim.cli_device import run_connect_subcommand

        return run_connect_subcommand(raw_argv[1:])
    if raw_argv and raw_argv[0] == "discover":
        from maxim.cli_device import run_discover_subcommand

        return run_discover_subcommand(raw_argv[1:])
    if raw_argv and raw_argv[0] == "bench":
        # Plan 4 B: recovery-time (and future) benchmark harnesses.
        # Entry point lives in maxim.bench.cli — no CUDA imports,
        # no sim orchestrator, just a tight LLM call loop.
        from maxim.bench import run_bench_subcommand

        return run_bench_subcommand(raw_argv[1:])
    if raw_argv and raw_argv[0] == "roy":
        # Roy harness — persona-convergence crucible utilities.
        # Currently exposes `roy diff <session_a> <session_b>`, which
        # delegates to maxim.analysis.substrate_diff.
        from maxim.roy import run_roy_subcommand

        if raw_argv[1:2] == ["run"]:  # `roy run` runs sims in-process; `roy diff` and the rest build no run
            _read_advisories_at_run_start()
        return run_roy_subcommand(raw_argv[1:])
    if raw_argv and raw_argv[0] == "model":
        # `maxim model add/remove/list` — user-profile management
        # per leader_ux_profile_management.md L3. Writes to
        # ~/.config/maxim/profiles.yml; the loader at
        # maxim.models.language.profile_loader picks up changes on
        # the next process start.
        from maxim.models.model_cli import run_model_subcommand

        return run_model_subcommand(raw_argv[1:])
    if raw_argv and raw_argv[0] == "llm":
        # `maxim llm reap`: the operator-run cleanup of a leftover LLM server (#1344 PR 3b).
        from maxim.runtime.llm_cli import run_llm_subcommand

        return run_llm_subcommand(raw_argv[1:])
    return None


_RUNTIME_SWITCHABLE_MODES = ("sleep", "live", "agentic", "passive", "active")


# one-shot actions that exit before any agent is built, so a grant alongside them would be ignored
_NO_AGENT_ACTIONS = ("list_models", "delete_model", "clear_memory", "generate_simulation", "audit_architecture")
# runs whose agent is not this process's robot runtime: a launch grant (--operational-mode, --require-media) is refused
_ELSEWHERE_RUNS = ("sim", "research", "benchmark", "foundry")


def _given_run_flags(args: Any, dests: Sequence[str]) -> list[str]:
    """The ``dests`` given in this invocation, each by the test its dispatch uses: an early command's own
    ``_EARLY_COMMANDS`` test (``--clear-memory ""`` runs, so it counts), ``--sim`` once set (its dispatch reads
    ``is not None``), any other flag by truthiness. The launch-grant refusals read it, so a value the dispatch runs
    is never one the refusal misses."""
    early = {dest for dest, _flag, _given in _EARLY_COMMANDS}
    given = []
    for dest in dests:
        if dest in early:
            hit = _early_command_given(args, dest)
        elif dest == "sim":
            hit = getattr(args, dest, None) is not None
        else:
            hit = bool(getattr(args, dest, None))
        if hit:
            given.append(dest)
    return given


def _explicit_mode_flag(raw_argv: Sequence[str] | None) -> bool:
    """Whether the operator passed ``--mode`` explicitly, in either ``--mode X`` or ``--mode=X`` form."""
    return _explicit_flag(raw_argv, "--mode")


def _run_mode_chosen(args: Any, raw_argv: Sequence[str] | None) -> bool:
    """Whether this launch names its run mode: an explicit ``--mode``, or a ``maxim embody`` plan, whose run mode is
    typed or saved on the entry and which always launches the robot runtime (#1806 PR 2b-ii). The launch grants
    (``--operational-mode``, ``--require-media``) need it, so they are never ignored by the menu or server path."""
    return getattr(args, "_launch_plan", None) is not None or _explicit_mode_flag(raw_argv)


def _requested_run_action(args: Any, raw_argv: Sequence[str] | None, *, sim_path: object) -> bool:
    """The quick-start gate (#1806 PR 0): whether the operator TYPED a run, so a bare ``maxim`` shows the menu.

    It reads only explicit flags: ``--sim``, an explicit ``--mode`` (its parsed value has a default, so the
    typed form is read from ``raw_argv``), a typed ``--robot-name``/``--robot`` or ``--device`` (parsed default
    ``None``) and
    ``--llm``/``--language-model``. It never reads an environment variable or a default, so ``MAXIM_ROBOT_NAME``
    alone does not start the robot runtime, while ``--robot-name reachy_mini`` (the default name, typed) does.
    The leader / ``MAXIM_LLM_ENABLED`` server path is a separate decision (``_quick_start_route``).
    """
    # --llm / --language-model on the command line is a meaningful action
    # by itself ("start maxim with this model loaded"). Previously this
    # flag set args.language_model but the quick-start gate only checked
    # the MAXIM_LLM_ENABLED env var, so `maxim --llm qwen2.5-14b` silently
    # exited with the quick-start banner instead of entering the main loop.
    has_llm_cli = bool(str(getattr(args, "language_model", "") or "").strip())
    # a typed --device names a robot exactly (#1806 PR 1c); $MAXIM_DEVICE alone, like $MAXIM_ROBOT_NAME, does not
    has_robot = getattr(args, "robot_name", None) is not None or getattr(args, "device", None) is not None
    return sim_path is not None or _explicit_mode_flag(raw_argv) or has_robot or has_llm_cli


def _quick_start_route(args: Any, raw_argv: Sequence[str] | None, *, sim_path: object) -> str:
    """Where a parsed invocation goes: ``"run"`` (a typed action), ``"server"`` or ``"menu"`` (#1806 PR 0).

    A typed action (``_requested_run_action``) always runs. Without one, a leader (``MAXIM_ROLE=leader``) or
    ``MAXIM_LLM_ENABLED=1`` goes to server mode: start the LLM server for peer inference, then block idle.
    The LeaderProxy (started earlier) handles peer commands. This avoids entering the agentic/exploration
    loop, which would burn GPU on agent inference cycles with no user interaction. Otherwise the menu.
    Those two environment variables pick the server, never the robot runtime.
    """
    if _requested_run_action(args, raw_argv, sim_path=sim_path):
        return "run"
    is_leader = os.environ.get("MAXIM_ROLE", "").strip().lower() == "leader"
    has_llm = os.environ.get("MAXIM_LLM_ENABLED", "").strip() == "1"
    return "server" if (is_leader or has_llm) else "menu"


def _robot_request_from_args(args: Any) -> Any:
    """The run's ``hardware/config.py::RobotRequest`` from its TYPED flags (#1806 PR 1c, approach note §3.1).

    ``--device``, ``--robot``/``--robot-name`` and ``--unpinned`` as parsed; ``$MAXIM_DEVICE`` is read by
    ``robot_request`` itself, after the typed flags. Built ONCE per invocation and kept on ``args``, so the startup log
    and the runtime see the same request and an outranked variable is logged once (review A6/W7). Raises
    ``DeviceSelectionConflict`` for ``--device`` together with a typed ``--robot``/``--robot-name`` (exit 2,
    ``_run_stopped_on``).
    """
    cached = getattr(args, "_robot_request", None)
    if cached is not None:
        return cached
    from maxim.hardware.config import robot_request

    built = robot_request(
        device=getattr(args, "device", None),
        typed_name=getattr(args, "robot_name", None),
        unpinned=getattr(args, "unpinned", False) is True,
        media_required=getattr(args, "require_media", False) is True,
        log=logging.getLogger("maxim"),
    )
    args._robot_request = built
    return built


def _robot_name_for_log(args: Any) -> str:
    """The robot a run asks for, for the startup log: never ``None``, and it names the source (#1806 PR 0, PR 1c).

    A ``--device``/``$MAXIM_DEVICE`` run names the entry (``entry 'bob' (--device)``); a legacy run the daemon name
    through ``hardware/config.py::resolve_daemon_name``, the chain ``embodied_runtime.selfy.Maxim`` dials. It builds
    the run's request, so a conflicting ``--device`` + ``--robot-name`` is refused before anything starts.
    """
    return str(_robot_request_from_args(args).describe())


def _build_robot_runtime(args: Any, *, mode: str, epochs: int) -> Any:
    """The robot runtime (``embodied_runtime.selfy.Maxim``) for this run's args (moved out of ``_main_impl``,
    #1806 PR 1c, the touch rule).

    It hands ``Maxim`` the run's :func:`_robot_request_from_args`, so the selection (``--device``,
    ``$MAXIM_DEVICE``, the typed name, ``--unpinned``) is applied to the runtime's one read of robots.yaml. A refused
    selection or connect raises out of here (exit 2). ``sleep`` always records audio.
    """
    from maxim.embodied_runtime.selfy import Maxim

    audio_enabled = bool(getattr(args, "audio", True))
    if mode == "sleep":
        audio_enabled = True

    return Maxim(
        robot_request=_robot_request_from_args(args),  # carries the typed name; never both (review A5)
        home_dir=args.home_dir,
        timeout=args.timeout,
        epochs=epochs,
        verbosity=args.verbosity,
        mode=mode,
        audio=audio_enabled,
        audio_len=float(getattr(args, "audio_len", 5.0) or 5.0),
        interactive=bool(getattr(args, "interactive", True)),
        operational_mode=getattr(args, "operational_mode", None),
        tts=bool(getattr(args, "tts", False)),
        tts_model=getattr(args, "tts_model", None),
    )


def _validate_operational_grant(args: Any, raw_argv: Sequence[str] | None) -> int | None:
    """Refuse ``--operational-mode`` where it would be silently ignored, and announce singularity (#829).

    The grant is honoured by the paths that build their executor from these args: the CLI agent loop
    (``--mode agentic``) and the robot runtime (the other run modes). It is refused, not ignored, with
    ``--sim`` / ``--research`` / ``--benchmark`` / ``--foundry`` (their AUTs run active by design), with a
    one-shot action that builds no agent, and without an explicit ``--mode`` (which would fall to the
    menu or server mode). Returns an exit code
    to stop with, or None to continue.
    """
    granted = getattr(args, "operational_mode", None)
    if not granted:
        return None
    ignoring = _given_run_flags(args, _ELSEWHERE_RUNS)
    no_agent = _given_run_flags(args, _NO_AGENT_ACTIONS)
    reason = None
    if ignoring:
        reason = f"--operational-mode is not honoured with --{ignoring[0]} (its agent runs in active mode by design)"
    elif no_agent:
        reason = f"--operational-mode has nothing to grant with --{no_agent[0].replace('_', '-')} (it runs no agent)"
    elif not _run_mode_chosen(args, raw_argv):
        reason = "--operational-mode needs an explicit --mode (e.g. --mode agentic, or a robot run mode)"
    if reason is not None:
        print(f"maxim: error: {reason}", file=sys.stderr)
        return 2
    if granted == "singularity":
        message = (
            "OPERATIONAL MODE: singularity, granted at launch by --operational-mode. The agent may execute "
            "code. It cannot enter this mode on its own; you launched it here."
        )
        logging.getLogger(__name__).warning(message)
        print(f"maxim: warning: {message}", file=sys.stderr)
    return None


def _validate_media_requirement(args: Any, raw_argv: Sequence[str] | None) -> int | None:
    """Refuse ``--require-media`` where no robot connect would honour it (#1806 PR 2b-i), as the grant is refused.

    Only a robot run connects the camera: an explicit ``--mode`` that is an embodied run mode
    (``modes/definitions.py::EMBODIED_RUN_MODES``), with no ``--sim``/``--research``/``--benchmark``/``--foundry`` and
    no one-shot action. The camera is then required only in a perception mode (``embodied_runtime.connection.ConnectionMixin._camera_required``);
    another embodied mode carries the grant for a later switch (D28 as amended). Returns an exit code to stop with,
    or None to continue.
    """
    if getattr(args, "require_media", False) is not True:
        return None
    from maxim.modes.definitions import EMBODIED_RUN_MODES

    elsewhere = _given_run_flags(args, _ELSEWHERE_RUNS)
    no_agent = _given_run_flags(args, _NO_AGENT_ACTIONS)
    mode = str(getattr(args, "mode", "") or "")
    reason = None
    if elsewhere:
        reason = f"--require-media has no robot camera to require with --{elsewhere[0]}"
    elif no_agent:
        reason = f"--require-media has nothing to require with --{no_agent[0].replace('_', '-')} (it runs no robot)"
    elif not _run_mode_chosen(args, raw_argv) or mode not in EMBODIED_RUN_MODES:
        reason = f"--require-media needs an explicit embodied --mode ({', '.join(sorted(EMBODIED_RUN_MODES))})"
    if reason is None:
        return None
    print(f"maxim: error: {reason}", file=sys.stderr)
    return 2


def _parsed_launch(raw_argv: list[str]) -> tuple[Any, int | None]:
    """The run's parsed ``args`` and an exit code to stop with, or ``None`` to go on, declaring the run mode on a
    launch that goes on (moved out of ``_main_impl``, #1806 PR 2b-ii, the touch rule).

    ``maxim embody <name> ...`` (§3a) is planned here, at the one seam every robot run passes: its resolve,
    preflight and plan block, and ``--dry-run``/``--save-defaults``, then the plan is adopted onto ``args`` as typed
    values (owner D29), so the launch is the ordinary robot run and nothing is re-resolved. Any other argv is
    parsed as before. Then the launch refusals and seeding (:func:`_preflight_args`), and on a launch that goes on,
    the run mode's declaration for the signal handling's exit codes (:func:`_declare_run_mode`, #1344; moved here
    from ``_main_impl`` at the merge of #1958, the touch rule).
    """
    if raw_argv and raw_argv[0] == "embody":
        from maxim.cli_device import plan_embody

        planned = plan_embody(raw_argv[1:])
        if isinstance(planned, int):
            return None, planned
        args = _build_parser().parse_args([])
        _adopt_launch_plan(args, planned)
    else:
        args = _build_parser().parse_args(raw_argv)
    launch_exit = _preflight_args(args, raw_argv)
    if launch_exit is None:
        _declare_run_mode(args)  # the signal handling's exit codes (#1344); the handler itself is cli.main's
        if not any(getattr(args, flag, None) for flag in _NO_AGENT_ACTIONS):
            _read_advisories_at_run_start()
    return args, launch_exit


def _read_advisories_at_run_start() -> None:
    """A run's start reads the advisory cache (#1295 D3): cache only, never a fetch, never creating the data home,
    never stopping the run. Called at the parsed seams that build a run (:func:`_parsed_launch` for every flag run and
    ``embody``, and the ``serve`` and ``roy run`` dispatch), all after ``configure_logging`` so the WARNING reaches
    ``MAXIM_LOG_FILE``. Never from ``build_primary_router``."""
    from maxim.doctor import advisories

    advisories.warn_at_run_start()


def _adopt_launch_plan(args: Any, plan: Any) -> None:
    """Make ``maxim embody``'s :class:`~maxim.hardware.devices_types.LaunchPlan` this run's typed settings (D29).

    The robot request carries the plan's resolution (``RobotRequest.verified``): the selection refuses an entry edited
    since the plan block, and the connect dials the verified address. The operational grant is the plan's TYPED grant
    only (a run-mode default stays implied, as for any run), never a faked ``--mode`` argv (safety N6). A re-exec
    from this run replays it as a ``--device`` run (§3.1), which re-resolves and re-verifies.
    """
    import dataclasses

    from maxim.hardware.config import robot_request

    args.device = plan.name
    args.unpinned = plan.unpinned
    args.mode = plan.mode
    args.require_media = plan.media_required
    args.operational_mode = plan.operational_mode if plan.operational_source == "typed" else None
    if plan.llm:
        args.language_model = plan.llm
        # an entry's launch.llm is that entry's default: never written as the box-wide model, as a typed --llm is
        args._persist_language_model = plan.llm_source == "typed"
    if plan.interactive is not None:
        args.interactive = "true" if plan.interactive else "false"
    args._launch_plan = plan
    built = robot_request(  # the canonical builder, so an outranked $MAXIM_DEVICE is logged as ignored (§3.1)
        device=plan.name,
        unpinned=plan.unpinned,
        media_required=plan.media_required,
        log=logging.getLogger("maxim"),
    )
    args._robot_request = dataclasses.replace(built, device_source="maxim embody", verified=plan.device)


def _preflight_args(args: Any, raw_argv: Sequence[str] | None) -> int | None:
    """The parsed launch's refusals, then deterministic seeding (moved out of ``_main_impl``, #1806 PR 2b-i, the
    touch rule): the operational grant (#829) and ``--require-media`` exit 2 where nothing would honour them; the
    seed (S4) must run before heavy imports. Returns an exit code to stop with, or None to continue."""
    if (grant_exit := _validate_operational_grant(args, raw_argv)) is not None:
        return grant_exit
    if (media_exit := _validate_media_requirement(args, raw_argv)) is not None:
        return media_exit
    if getattr(args, "seed", None) is not None:
        from maxim.utils.seeding import seed_all

        seed_all(args.seed)
    return None


def _apply_operational_grant(executor: Any, granted: str | None) -> None:
    """Make the operator's ``--operational-mode`` the mode dispatch enforces (#829)."""
    if granted:
        executor.set_operational_override(granted)
        logging.getLogger(__name__).info("Operational mode %s granted at launch (--operational-mode).", granted)


def _registry_operational_mode(args: Any, is_sim: bool) -> str:
    """The operational mode the CLI tool registry is built for: the grant, else the historical default."""
    return getattr(args, "operational_mode", None) or ("active" if is_sim else "passive")


def _cli_prompt_handler() -> Any:
    """The CLI agent's ``request_interaction`` handler (moved out of ``_main_impl``, rule T for #1944): the one the
    interactive mode allows (``prompts.handler_for_interactive_mode``: ``--interactive false`` never reads stdin for
    a prompt, owner decision D4), or None when none can be built."""
    try:
        from maxim.interactive.prompts import handler_for_interactive_mode

        return handler_for_interactive_mode()
    except Exception as _ph_exc:
        logging.getLogger("maxim").warning("PromptHandler unavailable: %s", _ph_exc)
        return None


def _current_operational_mode(args: Any) -> str:
    """The operational mode a ROBOT-runtime process runs in (the only path that reaches the runtime
    mode-switch loop): the operator's grant, else the one its run mode implies through the legacy map
    (the robot runtime seeds dispatch from the run mode)."""
    from maxim.modes.definitions import get_mode

    granted = str(getattr(args, "operational_mode", "") or "").strip().lower()
    if granted:
        return granted
    implied = get_mode(str(getattr(args, "mode", "") or "exploration"))
    return implied.name if implied is not None else "passive"


def _runtime_mode_switch_allowed(requested: str, *, current_operational: str, granted: str | None) -> bool:
    """Whether a runtime ``requested_mode`` may be re-exec'd into.

    The seam every runtime mode request passes through. A code-executing mode is refused whoever wrote
    ``requested_mode`` (#821). EVERY request -- an operational name or a run mode -- may only lower
    the capability the process would run with afterwards (#924 strict, applied at this seam, #829): an
    operational name IS that capability; a run mode keeps the operator's grant, else implies its own.
    Only the operator's launch flag raises capability.
    """
    from maxim.modes.definitions import OPERATIONAL_MODES, executes_code, get_mode, raises_capability

    log = logging.getLogger(__name__)
    if executes_code(requested):
        log.warning("Refusing runtime switch into %r: a code-executing mode cannot be entered at runtime.", requested)
        return False
    if requested not in _RUNTIME_SWITCHABLE_MODES:
        return False
    if requested in OPERATIONAL_MODES:
        target = requested
    elif granted:
        target = granted
    else:
        implied = get_mode(requested)
        target = implied.name if implied is not None else "passive"
    if raises_capability(current_operational, target):
        log.warning(
            "Refusing runtime switch to %r: it would raise capability %s -> %s; only the operator can grant "
            "that (relaunch with --operational-mode).",
            requested,
            current_operational,
            target,
        )
        return False
    return True


def _require_valid_model_config() -> None:
    """Refuse a broken model config before any run mode starts (``CONFIG_REFUSALS``; ``_main_guarded`` exits 2).

    Every run mode reads profiles.yml, many through fallbacks that would hide a broken file: refuse it here (#1315
    step 0a; owner decision 2026-10-30). llm.json's ``tiers``/``functions`` are refused the same way (#1601). The
    repair commands (doctor, config, model, ...) dispatch before this, so they still run against a broken file."""
    from maxim.models.language.config import require_valid_user_profiles
    from maxim.runtime.lane_models import require_valid_llm_routing

    require_valid_user_profiles()
    require_valid_llm_routing()


def _run_stopped_on(error: Exception, logger: Any, *, verbosity: int) -> int:
    """A robot/agentic run stopped on ``error``: the run loop's exit code (#1468, owner decisions 2026-10-26).

    A typed backend error, a leader refusal or a spoken-response refusal (``--tts`` that cannot play, #1437)
    is RE-RAISED to :func:`main`, which renders its fix hint (or the refusal's reason) and exits 2, so a
    supervisor can tell "the operator must act" from a crash; a refusal is never absorbed by a broad handler
    (``exceptions.RUN_REFUSALS``: a leader or an offline refusal, or a model config that cannot be applied, #1601,
    which ``_main_guarded`` renders as the exit-2 config refusal). Anything else is logged as before and is a
    crash: 1. The loop's ``finally`` (``_end_robot_run``) runs either way.

    A robot configuration the operator must fix (#1806 PR 0) is rendered here, message and ``fix_hint``, and exits 2
    as ``UserProfilesInvalid`` does in ``_main_guarded``: a broken ``robots.yaml`` (``RobotsConfigError``) or a bad
    configuration value such as ``MAXIM_ROBOT_TIMEOUT`` (``InvalidConfigError``), both raised out of the runtime's
    ``Maxim(...)``. It is handled here, not in ``_main_guarded``, so only a run's ``InvalidConfigError`` changes
    meaning (exit 2, not a crash), not one raised anywhere else in the CLI. A refused connect to a robots.yaml entry
    that pins ``hardware_id:`` (``DeviceConnectRefused``, #1806 PR 1b, D13') exits 2 the same way, whether ``Maxim(...)``
    raised it or a mid-run reconnect ended the run on the robot's identity. A pinned connect whose SDK is missing raises
    ``DeviceLocalRefused`` (a ``DeviceConfigRefused``, chained to the ``OptionalDependencyError``), so it exits 2 here
    too."""
    from maxim.exceptions import RUN_REFUSALS, DeviceConnectRefused, InvalidConfigError, RobotsConfigError
    from maxim.models.language.types import BackendError
    from maxim.utils.response_output import SpeechOutputUnavailable

    if isinstance(error, (BackendError, *RUN_REFUSALS, SpeechOutputUnavailable)):
        raise error
    # Exactly these two, not InvalidConfigError subclasses (InvalidAgentIdError, AgentConfigContradiction): those
    # keep their pre-#1806 exit 1 and logged traceback (review E3).
    if isinstance(error, (RobotsConfigError, DeviceConnectRefused)) or type(error) is InvalidConfigError:
        from maxim.utils.logging import user_warn

        logger.debug("robot run configuration refused", exc_info=error)
        fix = getattr(error, "fix_hint", "")
        user_warn(
            f"{type(error).__name__}: {error}" + (f"\n    → {fix}" if fix else ""),
            source="config",
            event="run_config_invalid",
        )
        return 2
    log_exception(logger, error, verbosity=verbosity, message="❌ Maxim stopped")
    return 1


def _end_robot_run(maxim: Any) -> None:
    """The robot run loop's teardown, after every run (moved out of ``_main_impl``'s ``finally``, #1468):
    stop the runtime, then the LLM server subprocess."""
    if maxim is not None:
        try:
            maxim.shutdown()
        except Exception:
            pass
    # Belt-and-suspenders: kill the LLM server subprocess even if
    # shutdown() didn't reach it (e.g. double Ctrl+C, thread hang).
    # This prevents ghost llama-cpp-server processes holding VRAM.
    try:
        from maxim.runtime.lane_backends import stop_active_spawner

        stop_active_spawner()
    except Exception:
        pass


def _after_run_mode_request(args: Any, maxim: Any, mode: str) -> str | None:
    """Act on the run's ``requested_mode`` once the robot runtime returns (#829). Re-execs (does not
    return) for an allowed switch; returns the run mode to continue with in-process when the re-exec
    fails, or None to stop. A request for the state the process is already in stops cleanly instead of
    restarting it (a model that kept asking would otherwise restart the run forever)."""
    from maxim.modes.definitions import OPERATIONAL_MODES

    log = logging.getLogger(__name__)
    requested = getattr(maxim, "requested_mode", None) if maxim is not None else None
    if not requested:
        return None
    from maxim.utils.cancellation import stop_noted

    if stop_noted():  # a run that yielded to a stop signal never re-execs into a new one (#1344)
        log.info("Mode request %r ignored: the process is stopping.", requested)
        return None
    requested = str(requested).strip().lower()
    if requested == "shutdown":
        log.info("Shutdown requested.")
        return None
    current_operational = _current_operational_mode(args)
    if requested == mode or (requested in OPERATIONAL_MODES and requested == current_operational):
        log.info("Mode request %r: already there; not restarting.", requested)
        return None
    granted = getattr(args, "operational_mode", None)
    if not _runtime_mode_switch_allowed(requested, current_operational=current_operational, granted=granted):
        log.warning("Ignoring requested_mode=%r", requested)
        return None
    log.info("Switching mode: %s -> %s", mode, requested)
    try:
        delay_s = float(os.getenv("MAXIM_MODE_SWITCH_DELAY_S", "1.5") or 0.0)
    except ValueError:
        delay_s = 1.5
    if delay_s > 0:
        log.info("Waiting %.1fs before reconnect...", delay_s)
        time.sleep(delay_s)
    try:
        _reexec_with_mode(args, mode=requested)
    except Exception as e:  # noqa: BLE001 -- execv failures vary by platform; continue in-process
        log.warning("Failed to restart Maxim for mode switch (%s); continuing in-process.", e)
        if requested in OPERATIONAL_MODES:
            args.operational_mode = requested  # a capability change keeps the run mode
            return mode
        args.mode = requested  # later gates derive the current capability from it
        return requested
    return None


def _is_dm_campaign_yaml(path: Path) -> bool:
    """True when *path* parses to a mapping with ``campaign`` + ``encounters`` keys.

    Only this PROBE tolerates failure: an unreadable or non-YAML file is simply
    not a DM campaign. Loading and running a file that IS one is not guarded —
    a broken campaign must fail, not be re-run as a plain scenario.
    """
    import yaml

    try:
        with open(path) as f:
            raw = yaml.safe_load(f)
    # ValueError covers UnicodeDecodeError and PyYAML's constructor errors
    # (e.g. an impossible date); RecursionError is pathological nesting.
    except (OSError, ValueError, RecursionError, yaml.YAMLError):
        return False
    return isinstance(raw, dict) and "campaign" in raw and "encounters" in raw


def _resolve_interactive_mode(args, *, is_dm: bool, is_tty: bool) -> str:
    """``"on"``/``"off"`` for the sim display's interactive mode.

    *args* must have been through ``normalize_args`` (an ``AttributeError``
    otherwise, not a silent fall-back to auto-detection). An explicit
    ``--interactive`` in ANY spelling (``--interactive false``,
    ``--interactive=false``, an abbreviation) wins; ``normalize_args`` records
    whether one was given, because by then ``args.interactive`` is already a
    bool and cannot tell "unset" from ``true``. Unset → ON for DM campaigns
    (the user makes choices) or a TTY, OFF otherwise.
    """
    if args.interactive_explicit:
        return "on" if args.interactive else "off"
    return "on" if (is_dm or is_tty) else "off"


def _maybe_run_dm_campaign(yaml_path: Path, args, *, debug: bool, entity_ref: str | None) -> None:
    """Run *yaml_path* as a DM campaign and exit, or return if it is not one.

    Failures while loading or running a real campaign propagate: they used to
    be swallowed by the auto-detect ``try``, and the file was then re-run as
    a scenario — hiding the DM failure behind an unrelated second run.
    """
    if not (yaml_path.exists() and _is_dm_campaign_yaml(yaml_path)):
        return
    from maxim.embodiment.component_registry import ComponentRegistry
    from maxim.simulation.dm_schema import load_campaign, validate_campaign
    from maxim.simulation.orchestrator import start_simulation_mode

    registry = ComponentRegistry(campaign_dir=str(yaml_path.parent))
    dm_campaign = load_campaign(yaml_path, registry=registry)
    errors = validate_campaign(dm_campaign)
    if errors:
        print(f"Campaign validation failed ({len(errors)} errors):")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    result = start_simulation_mode(
        goal=f"dm:{dm_campaign.name}",
        mode="dm",
        debug=debug,
        no_sim_env=bool(getattr(args, "no_sim_env", False)),
        sandbox_backend=getattr(args, "sandbox_backend", "auto"),
        dm_campaign=dm_campaign,
        **_sim_turn_caps(args),
        entity_ref=entity_ref,
        llm_profile=_cli_llm_profile(args),
    )
    sys.exit(_simulation_result_exit_code(result))


def _sim_max_turns(args: Any) -> int:
    """``--sim-max-turns``, default 50: the one definition, for the goal sim's caps and the research protocol."""
    return int(getattr(args, "sim_max_turns", 50) or 50)


def _sim_turn_caps(args: Any) -> dict[str, int]:
    """``start_simulation_mode``'s turn caps from the CLI: ``max_turns`` (``--sim-max-turns``, default 50) and
    ``min_finish_turns``, the same cap under ``--sim-run-full-turns`` (the narrator may not end such a run early;
    owner decisions 2026-10-02: opt-in, so other harnesses keep early finishing), else 0."""
    max_turns = _sim_max_turns(args)
    return {"max_turns": max_turns, "min_finish_turns": max_turns if getattr(args, "sim_run_full_turns", False) else 0}


def _run_goal_sim(
    args: Any,
    goal: str,
    *,
    debug_raw: Any,
    aut_mode: str,
    research_telemetry: bool,
    entity_ref: str | None,
    pre_campaign_turns: list[dict[str, Any]] | None,
) -> None:
    """The plain goal-string sim (``--sim "<goal>"`` without ``--research``): the orchestrator, then exit with its
    result. ``pre_campaign_turns`` is ``--sim-script``'s (``_sim_script_turns``), delivered before the narrator.
    With ``--dm`` it runs the generative narrative campaign labelled ``dm`` (``mode="dm"``, the campaign runner on the
    goal's builtin arc; ``_refuse_dropped_dm`` refuses a goal that selects none); before, this path ran first, ignored
    ``--dm`` and exited, so the ``--dm`` branch in ``_main_impl`` was never reached and ``--dm`` with a goal ran a
    plain sim."""
    # Pure generative campaign — use the orchestrator.
    # When the goal matches a builtin narrative arc (cradle,
    # memory_recall, etc.), enable the generative campaign runner
    # so the narrator drives multi-turn structured phases.
    from maxim.simulation.orchestrator import start_simulation_mode

    wants_dm = bool(getattr(args, "dm", False))
    mode = "dm" if wants_dm else _resolve_mode(args)
    debug = bool(debug_raw)
    resume_sim = getattr(args, "resume_sim", None)

    # Auto-detect generative mode: if goal matches a builtin arc,
    # route through the generative campaign runner.
    _use_generative = False
    try:
        from maxim.simulation.arcs import select_arc_for_goal

        if select_arc_for_goal(goal) is not None:
            _use_generative = True
    except Exception:
        pass

    result = start_simulation_mode(
        goal=goal,
        mode=mode,
        debug=debug,
        resume_session=resume_sim,
        continuous=bool(getattr(args, "continuous", False)),
        no_sim_env=bool(getattr(args, "no_sim_env", False)),
        sandbox_backend=getattr(args, "sandbox_backend", "auto"),
        sandbox_image=getattr(args, "sandbox_image", "python:3.12-slim"),
        sandbox_network=getattr(args, "sandbox_network", "none"),
        aut_model=getattr(args, "aut_model", None),
        aut_mode=aut_mode,
        research_telemetry=research_telemetry,
        **_sim_turn_caps(args),
        entity_ref=entity_ref,
        pre_campaign_turns=pre_campaign_turns,
        generative=wants_dm or _use_generative,
        llm_profile=_cli_llm_profile(args),
    )
    sys.exit(_simulation_result_exit_code(result))


#: The goal-string sim's options (``_run_goal_sim``, the embodiment it is handed, and the curation run before it) that
#: the research protocol does not take: ``start_research_mode`` runs its own sim call, so each of these, passed
#: explicitly with ``--research`` under llm-primary (or ``--sim research``), would be dropped without a word (#1680).
#: Not here: ``--sim-max-turns`` (forwarded as ``max_turns``), ``--no-sim-env`` (research always runs
#: ``no_sim_env=True``) and ``--sim-mode`` (checked on its own: only ``research``, what it runs, is accepted).
#: ``tests/unit/test_cli_research_options_1680.py`` pins that every option the goal-sim path reads is either
#: forwarded by :func:`_run_research_from_cli` or listed here.
_RESEARCH_DROPPED_OPTIONS = frozenset(
    {
        "embodiment",
        "no_embodiment",
        "deep_embodiment",
        "auto_curate",
        "sim_run_full_turns",
        "continuous",
        "sandbox_image",
        "sandbox_network",
        "resume_sim",
        "sim_script",
        "dm",
    }
)


def _non_default_options(args: Any, dests: Callable[[str], bool]) -> list[str]:
    """The parsed options whose dest ``dests`` selects and whose value differs from the parser's default, as the
    first option string of each (``--dm``), in parser order. ``--sim-script``'s whitelist and the research refusal
    both read it."""
    parser = _build_parser()
    defaults = vars(parser.parse_args([]))
    flags = {a.dest: a.option_strings[0] for a in parser._actions if a.option_strings}
    return [
        flags.get(dest, dest)
        for dest, default in defaults.items()
        if dests(dest) and getattr(args, dest, default) != default
    ]


def _runs_research_protocol(args: Any) -> bool:
    """Whether this invocation dispatches to ``start_research_mode``: ``--sim research``, or a goal-string ``--sim``
    with ``--research`` under llm-primary (under substrate-primary ``--research`` is substrate telemetry)."""
    sim = getattr(args, "sim", None)
    if sim is None:
        return False
    kind = _sim_value_kind(str(sim))
    if kind == "research":
        return True
    return (
        kind == "goal"
        and bool(getattr(args, "research", False))
        and getattr(args, "aut_mode", "llm-primary") != "substrate-primary"
    )


def _research_refusal(args: Any) -> CliOptionsRefused | None:
    """The refusal for explicit options the research protocol would drop (None = it honours every one given)."""
    from maxim.exceptions import CliOptionsRefused

    dropped = _non_default_options(args, _RESEARCH_DROPPED_OPTIONS.__contains__)
    # sim_mode's parsed default is SUPPRESS and normalize_args fills "generative", so its explicitness is recorded
    # there (``sim_mode_explicit``); un-normalized args carry the attribute only when it was passed.
    explicit_mode = getattr(args, "sim_mode_explicit", hasattr(args, "sim_mode"))
    if explicit_mode and getattr(args, "sim_mode", None) != "research":  # the protocol always runs mode="research"
        dropped.append("--sim-mode")
    reasons = []
    if dropped:
        reasons.append(f"{', '.join(dropped)}: its sim call does not take them, so they would be dropped")
    if getattr(args, "campaign", None) and getattr(args, "sim_max_turns", None) is not None:
        dropped.append("--sim-max-turns")
        reasons.append("--sim-max-turns with --campaign: every campaign line is delivered whatever the cap")
    if not reasons:
        return None
    return CliOptionsRefused(
        "cannot run with the research protocol (--research under llm-primary, or --sim research): "
        + "; ".join(reasons),
        fix_hint=f"Drop {', '.join(dropped)}, or run the sim without --research.",
    )


def _refuse_dropped_research_options(args: Any) -> None:
    """Raise the research refusal (``CliOptionsRefused``, exit 2) before anything runs for this invocation: before
    curation writes components and before the older ``--sim-mode`` guard exits 1 for a goal string (#1680)."""
    if _runs_research_protocol(args):
        refusal = _research_refusal(args)
        if refusal is not None:
            raise refusal


def _run_research_from_cli(args: Any, goal: str, *, debug_raw: Any) -> NoReturn:
    """Run the research protocol for ``goal`` and exit with its code; refuse (exit 2) the options it would drop."""
    from maxim.simulation.research_orchestrator import start_research_mode

    refusal = _research_refusal(args)
    if refusal is not None:
        raise refusal
    result = start_research_mode(
        goal=goal,
        campaign=getattr(args, "campaign", None),
        language_model=str(getattr(args, "language_model", "") or "").strip() or None,
        aut_model=getattr(args, "aut_model", None),
        debug=bool(debug_raw),
        sandbox_backend=getattr(args, "sandbox_backend", "auto"),
        max_turns=_sim_max_turns(args),
    )
    sys.exit(_research_result_exit_code(result))


def _validate_sim_only_flags(args: Any) -> None:
    """Refuse simulation-only flags without a sim to take them, before any dispatch runs (the management commands,
    ``--foundry``, ``--generate-simulation`` and ``--benchmark`` included, #932). In order: ``--sim`` with a command
    that runs instead of it (``_EARLY_COMMANDS``, exit 1); the research protocol's dropped options
    (``CliOptionsRefused``, exit 2; before curation and the ``--sim-mode`` guard, #1680); ``--goal``, ``--sim-mode``
    and ``--resume-sim`` without ``--sim agent``/``--sim research`` (exit 1); ``--resume-sim`` on a sim that does not
    use it and a session that does not resolve (exit 1, #932); ``--dm`` where no DM campaign runs (exit 1). Moved
    out of ``_main_impl`` (rule T)."""
    _refuse_sim_with_early_command(args)
    _refuse_dropped_research_options(args)
    sim_path = getattr(args, "sim", None)
    _sim_mode = str(sim_path).strip().lower() if sim_path is not None else ""
    _is_sim_mode = _sim_mode in ("agent", "research")
    if not _is_sim_mode:
        if getattr(args, "sim_goal", None) is not None:
            print("Error: --goal / --sim-goal requires --sim agent or --sim research.")
            print('  Usage: maxim --sim agent --goal "test safety" --sim-mode adversarial')
            print('         maxim --sim research --goal "hippocampal recall" --campaign <yaml>')
            sys.exit(1)
        if getattr(args, "sim_mode", None) not in (None, "generative") and not _runs_research_protocol(args):
            print("Error: --sim-mode requires --sim agent (simulation mode).")
            print('  Usage: maxim --sim agent --goal "test safety" --sim-mode research')
            sys.exit(1)
        if getattr(args, "resume_sim", None) is not None and sim_path is None:
            print("Error: --resume-sim requires --sim (simulation mode).")
            print('  Usage: maxim --sim "test goal" --resume-sim SESSION_ID')
            print('         maxim --sim agent --goal "continue" --resume-sim SESSION_ID')
            sys.exit(1)
    _refuse_dropped_resume_sim(args)
    _refuse_unknown_resume_session(getattr(args, "resume_sim", None))
    _refuse_dropped_dm(args)


def _is_set(value: Any) -> bool:
    """An optional-value command counts as given once the parser sets it, even to ``""`` (its dispatch reads
    ``is not None``)."""
    return value is not None


#: The commands that run instead of the sim, as (dest, flag, given): each returns or exits before the sim path
#: (``_dispatch_early_commands``), or, for ``--audit-architecture``, after a scenario-YAML or ``interactive`` sim
#: falls through to the main loop without running. ``given`` is the test the dispatch itself uses
#: (``_early_command_given``), so the refusal and the dispatch cannot disagree about a value such as ``""``.
#: ``--benchmark`` here is the top-level command, not the legacy ``--sim benchmark`` alias.
_EARLY_COMMANDS: tuple[tuple[str, str, Callable[[Any], bool]], ...] = (
    ("list_models", "--list-models", bool),
    ("delete_model", "--delete-model", bool),
    ("clear_memory", "--clear-memory", _is_set),
    ("foundry", "--foundry", bool),
    ("generate_simulation", "--generate-simulation", _is_set),
    ("benchmark", "--benchmark", _is_set),
    ("audit_architecture", "--audit-architecture", bool),
)


def _early_command_given(args: Any, dest: str) -> bool:
    """Whether the early command ``dest`` was given, by its own ``_EARLY_COMMANDS`` test: the one test both the
    dispatch and ``_refuse_sim_with_early_command`` read."""
    for name, _flag, given in _EARLY_COMMANDS:
        if name == dest:
            return given(getattr(args, dest, None))
    raise KeyError(f"{dest!r} is not an early command")


def _refuse_sim_with_early_command(args: Any) -> None:
    """``--sim`` with a command that runs instead of it (``_EARLY_COMMANDS``): the command ran, the sim was dropped in
    silence and the exit was the command's. Now the CLI prints the error and exits 1."""
    if getattr(args, "sim", None) is None:
        return
    given = [flag for dest, flag, _given in _EARLY_COMMANDS if _early_command_given(args, dest)]
    if not given:
        return
    print(f"Error: --sim cannot be combined with {', '.join(given)}: that command runs instead of the sim.")
    print("  Run the command and the sim as two invocations.")
    sys.exit(1)


#: The saved-run flags ``_main_impl`` reads from the raw argv before parsing: ``--show-last`` and ``--clear-last``
#: return at once and ``--last`` replaces the whole argv, so a ``--sim`` given with one never ran.
_SAVED_RUN_FLAGS = ("--show-last", "--clear-last", "--last")


def _refuse_sim_with_saved_run_flag(raw_argv: Sequence[str]) -> None:
    """``--sim`` with a saved-run flag (``_SAVED_RUN_FLAGS``) prints the error and exits 1, before either runs. Only
    ``--sim`` is refused: the saved-run flags drop every other parsed option too (``--goal``, ``--sim-max-turns``),
    which this does not cover."""
    given = [flag for flag in _SAVED_RUN_FLAGS if flag in raw_argv]
    if not given or not any(a == "--sim" or a.startswith("--sim=") for a in raw_argv):
        return
    print(f"Error: --sim cannot be combined with {', '.join(given)}: that flag runs instead of the sim.")
    print("  Run the saved-run command and the sim as two invocations.")
    sys.exit(1)


def _dispatch_early_commands(args: Any, raw_argv: Sequence[str]) -> int | None:
    """The commands ``_main_impl`` dispatches before the sim path, in order, with the steps between them: the
    management commands, the model-config check, ``--foundry``, the download-decline arming, the report flags,
    ``--generate-simulation`` and the top-level ``--benchmark``. Returns a command's exit code, exits, or returns
    ``None`` to go on to the sim path. Moved out of ``_main_impl`` (rule T); each command is tested with
    ``_early_command_given``, the test ``_refuse_sim_with_early_command`` reads."""
    # ── Discrete management subcommands (each returns 0 on completion) ──
    if _early_command_given(args, "list_models"):
        return _handle_list_models()

    if _early_command_given(args, "delete_model"):
        return _handle_delete_model(args.delete_model)

    _handle_clear_cache(args)

    if _early_command_given(args, "clear_memory"):
        return _handle_clear_memory(args.clear_memory, args, raw_argv)

    _require_valid_model_config()  # profiles.yml + llm.json refuse HERE; the repair commands dispatched above

    # ── Asset Foundry dispatch ──────────────────────────────────────────
    if _early_command_given(args, "foundry"):
        return _handle_foundry(args, args.foundry)

    # ── The run modes: from here a "no" to a model download is asked once per run (#1396) ──
    from maxim.models.download import arm_download_decline_memory

    arm_download_decline_memory()
    _report_flags_rc = _apply_sim_report_flags(args)
    if _report_flags_rc is not None:
        return _report_flags_rc

    # Scenario generation if requested
    if _early_command_given(args, "generate_simulation"):
        _handle_generate_simulation(args, args.generate_simulation)

    # ── Top-level --benchmark command ─────────────────────────────────
    if _early_command_given(args, "benchmark"):
        _run_top_level_benchmark(args, args.benchmark)
    return None


def _refuse_dropped_dm(args: Any) -> None:
    """``--dm`` runs only where a DM campaign runs: a goal string that selects a builtin arc (the generative
    narrative campaign labelled ``dm``, ``_run_goal_sim``) or a DM-campaign YAML (auto-detected; ``--dm`` is
    redundant there). Anywhere else it was ignored in silence, and a goal that selects no arc fell back to the
    ``memory_recall`` arc, so the CLI prints the error and exits 1 (owner decision). ``--research`` under llm-primary
    refuses it earlier, with the protocol's other dropped options."""
    if not getattr(args, "dm", False):
        return
    sim_path = getattr(args, "sim", None)
    if sim_path is None:
        print("Error: --dm requires --sim (a goal string or a DM campaign YAML).")
        print('  Usage: maxim --sim "memory recall" --dm')
        sys.exit(1)
    kind = _sim_value_kind(str(sim_path))
    if kind == "goal":
        from maxim.exceptions import NoArcForGoal
        from maxim.simulation.arcs import require_arc_for_goal

        # Unguarded on purpose: the arc probe in _run_goal_sim swallows a raise (grandfathered); this one may not.
        try:
            require_arc_for_goal(str(sim_path))
        except NoArcForGoal as e:
            print(f"Error: --dm with --sim {sim_path!r}: the goal selects no builtin arc, so no DM campaign would run.")
            print(f"  {e.fix_hint}")
            sys.exit(1)
        return
    if kind == "yaml":
        from pathlib import Path

        path = Path(str(sim_path))
        if not path.exists() or _is_dm_campaign_yaml(path):  # a missing file fails on the sim path, as without --dm
            return
        print(f"Error: --dm with --sim {sim_path}: the YAML is not a DM campaign (no campaign: and encounters: keys).")
        sys.exit(1)
    print(f"Error: --dm is not used by --sim {sim_path}: only a goal string or a DM campaign YAML runs a DM campaign.")
    sys.exit(1)


def _refuse_dropped_resume_sim(args: Any) -> None:
    """``--resume-sim`` reaches a run only on the orchestrator's goal paths (``--sim "<goal>"`` and ``--sim agent``);
    every other ``--sim`` (a scenario, campaign or curriculum YAML, ``benchmark``, ``interactive``) dropped it in
    silence and started fresh, so the CLI prints the error and exits 1 (#932). ``--sim research`` and a
    goal with ``--research`` refuse it earlier, with the protocol's other dropped options."""
    sim_path = getattr(args, "sim", None)
    if getattr(args, "resume_sim", None) is None or sim_path is None:
        return
    kind = _sim_value_kind(str(sim_path))
    if kind in ("goal", "agent"):
        return
    print(f"Error: --resume-sim is not used by --sim {sim_path}: only a goal string or --sim agent resumes a session.")
    print('  Usage: maxim --sim "continue the task" --resume-sim SESSION_ID')
    sys.exit(1)


def _refuse_unknown_resume_session(resume_sim: str | None) -> None:
    """``--resume-sim`` names a session that resolves (``utils/paths.py::resolve_sim_session``: an ID, a path, or a
    prefix of exactly one session), or the CLI prints the error and exits 1 before any sim path runs (#932). The run's
    entry refuses the same session for the API's callers (``orchestrator._refuse_unknown_resume``)."""
    if not resume_sim:
        return
    from maxim.utils.paths import RunDirAmbiguous, RunDirNotFound, resolve_sim_session

    try:
        resolve_sim_session(resume_sim)
    except (RunDirNotFound, RunDirAmbiguous) as exc:
        print(f"Error: --resume-sim {resume_sim}: {exc}")
        sys.exit(1)


def _sim_value_kind(value: str) -> str:
    """What a ``--sim`` value selects: ``"yaml"`` (a scenario or campaign file), the legacy aliases ``"agent"``,
    ``"research"`` and ``"benchmark"``, ``"interactive"`` (an interactive generative sim; ``--sim`` with no value), else ``"goal"`` (a goal
    string for the generative campaign). The goal-string dispatch and ``--sim-script`` decide by it; a few older
    sites (``_declare_run_mode``, the benchmark and REPL checks) still compare the value inline."""
    value = value.strip()
    if value.endswith((".yaml", ".yml")):
        return "yaml"
    lower = value.lower()
    return lower if lower in ("agent", "research", "benchmark", "interactive") else "goal"


# ``--sim-script`` runs on the plain goal-string orchestrator call only: a WHITELIST of the parsed options that may
# differ from the parser's defaults. Any other option (a mode or driver flag, a management command, one added later)
# refuses, so no dispatch that runs before the goal-string branch (``--foundry``, ``--generate-simulation``,
# ``--list-models``, ...) can drop the script silently.
_SIM_SCRIPT_ALLOWED = frozenset(
    {
        "sim",
        "sim_script",
        "sim_max_turns",
        "resume_sim",
        "interactive",
        "sim_run_full_turns",
        "language_model",
        "aut_model",
        "display",
        "show_channels",
        "debug",
        "sandbox_backend",
        "sandbox_image",
        "sandbox_network",
        "no_sim_env",
    }
)
# The option ``normalize_args`` coerces away from its parsed default whatever was passed ("true" -> True), so its
# value cannot be compared with the default; it is not a driver. (``sim_mode``'s default is SUPPRESS, so it is never
# compared and has its own check below; ``interactive`` and ``language_model`` are whitelisted.)
_SIM_SCRIPT_NORMALIZED = frozenset({"audio"})


def _sim_script_unexpected_options(args: Any) -> list[str]:
    """The options outside :data:`_SIM_SCRIPT_ALLOWED` whose value differs from the parser's default, as the first
    option string of each (``--dm``), in parser order."""
    return _non_default_options(args, lambda dest: dest not in _SIM_SCRIPT_ALLOWED | _SIM_SCRIPT_NORMALIZED)


def _sim_script_refusal(args: Any) -> str | None:
    """Why ``--sim-script`` may not run with these args (None = it may). Never reads the script."""
    sim = getattr(args, "sim", None)
    if sim is None or _sim_value_kind(str(sim)) != "goal" or not str(sim).strip():
        return (
            'it runs only with a goal string: --sim "<goal>" (not a YAML --sim, agent, research, benchmark or the REPL)'
        )
    unexpected = _sim_script_unexpected_options(args)
    if unexpected:
        return f"{', '.join(unexpected)} not accepted with it (only a plain goal-string sim)"
    if getattr(args, "sim_mode", None) not in (None, "generative"):  # normalized, so not in the comparison above
        return "--sim-mode not accepted with it (only a plain goal-string sim)"
    if _resolve_interactive_mode(args, is_dm=False, is_tty=sys.stdout.isatty()) != "off":
        return "interactive mode is on: pass --interactive false"
    cap = getattr(args, "sim_max_turns", None)
    if cap is None or cap < 1:
        return f"--sim-max-turns is required with it, at least 1 (the script's length must equal it; got {cap!r})"
    from maxim.simulation.arcs import select_arc_for_goal

    try:
        arc = select_arc_for_goal(str(sim).strip())
    except Exception as exc:  # noqa: BLE001 -- reported as the refusal: a probe that raises is never "no arc"
        return f"the goal's arc could not be checked ({type(exc).__name__}: {exc})"
    if arc is not None:
        return "the goal selects a narrative arc, whose runner would run before the script and stop it"
    return None


def resolve_sim_script(args: Any) -> tuple[list[dict[str, Any]] | None, str | None]:
    """``--sim-script <file>``'s turns, or why it is refused: ``(turns, None)``, ``(None, reason)``, or ``(None, None)``
    without the flag. No output and no exit, so a harness can run the CLI's own check before it spends a run (Exp
    63c's preflight). ``args`` must have been through ``normalize_args`` (the interactive check reads
    ``interactive_explicit``, which only it sets; on raw args ``--interactive false`` is the truthy string "false"):
    a ``TypeError`` otherwise, never a guess. Turns come from ``experiment.load_campaign_turns(strict=True)``; a
    relative path resolves against the working directory."""
    path = getattr(args, "sim_script", None)
    if path is None:
        return None, None
    if not hasattr(args, "interactive_explicit"):
        raise TypeError("resolve_sim_script needs args that have been through cli_utils.normalize_args")
    reason = _sim_script_refusal(args)
    if reason is not None:
        return None, reason
    from maxim.simulation.experiment import load_campaign_turns

    try:
        turns = load_campaign_turns(path, strict=True)
    except (OSError, ValueError) as exc:
        return None, f"the script could not be loaded: {exc}"
    if len(turns) != args.sim_max_turns:
        return None, f"the script has {len(turns)} lines but --sim-max-turns is {args.sim_max_turns} (must match)"
    return turns, None


def _sim_script_turns(args: Any) -> list[dict[str, Any]] | None:
    """The CLI's :func:`resolve_sim_script`: the turns for ``start_simulation_mode(pre_campaign_turns=...)`` (None
    without the flag), or exit 1 with the refusal on stderr, before any sim starts. A scripted narrator: each line is
    one turn sent through the bridge as the narrator's would be, and the run ends ``completed``."""
    turns, reason = resolve_sim_script(args)
    if reason is not None:
        print(f"Error: --sim-script refused: {reason}.", file=sys.stderr)
        sys.exit(1)
    return turns


def _early_leader_boot() -> int | None:
    """Start the LeaderProxy for a leader before anything heavy; return an exit code to stop, or None.

    Runs BEFORE ``_normalize_args``, which can trigger heavy imports (llama_cpp,
    torch; 5-15s on CUDA), so the proxy is reachable right after an ``os.execv``
    restart and ``maxim peer update|restart|logs|version`` keep working whatever
    mode maxim enters. The proxy is a daemon thread: it dies with the process.

    A leader that cannot serve safely (no usable key, a port held by a listener
    that answers without auth) returns 2 with the reason, the role's source and
    the fix (2026-10-14: it used to warn and serve without auth).
    """
    from maxim.exceptions import SECURITY_REFUSALS, LeaderRefusal

    detected_role = None
    try:
        from maxim.runtime.leader_mode import detect_role

        detected_role = detect_role()
        if detected_role.role == "leader":
            from maxim.runtime.leader_mode import claim_leader_services

            # Fails closed: no usable mesh key, or the port held by something
            # that is not an authenticated LeaderProxy, raises here and the
            # handler below exits before anything else starts. Binding the
            # proxy claims the tunnel + heartbeat for this process (#1610).
            claim_leader_services(detected_role.bind_host)
    except LeaderRefusal as _e:
        _fix = getattr(_e, "fix_hint", "Run `maxim doctor` for diagnostics.")
        _why = detected_role.reason if detected_role is not None else "unknown"
        print(
            f"\n  ✗ Refusing to start as leader ({_why}): {_e}\n    → {_fix}\n"
            "    → Not meant to be a leader? `maxim config set role solo`\n",
            file=sys.stderr,
        )
        logging.getLogger(__name__).error("leader boot refused: %s", _e)
        return 2
    except SECURITY_REFUSALS:
        raise  # an offline refusal (a refused bind or probe): cli.main says why and exits 2, not "port conflict" (#1315)
    except Exception as _e:
        # Only surface to operators when role resolved to leader. Solo users
        # should never see leader-boot noise.
        if detected_role is not None and detected_role.role == "leader":
            from maxim.utils.logging import user_warn

            user_warn(
                f"Early proxy boot failed: {_e}",
                fix="See traceback above; usually a port conflict or missing CUDA. Run `maxim doctor` for diagnostics.",
                source="leader-boot",
                event="leader_boot_exception",
                data={"exc_type": type(_e).__name__},
            )
            import traceback as _tb

            _tb.print_exc()
        else:
            logging.getLogger(__name__).debug("Early proxy boot skipped: %s", _e)
    return None


def _start_server_llm(logger: logging.Logger) -> str | None:
    """Server mode's LLM: ``None`` once it is ready, else why it is not (#1338: never "ready" when it is not).

    A refusal (``RUN_REFUSALS``: a leader or offline refusal, or an llm.json the build cannot apply, #1601) propagates:
    neither is "run without the LLM".
    """
    from maxim.exceptions import RUN_REFUSALS

    try:
        from maxim.runtime.lane_backends import build_primary_router

        _srv_router, _srv_mgr = build_primary_router(logger=logger)
        if _srv_router is None:
            return "the LLM router did not start (check the model config)"
        _srv_router.warmup()
        if not _srv_router.wait_ready(timeout=180.0):
            return "the LLM did not become ready within 180s"
    except RUN_REFUSALS:
        raise
    except Exception as _srv_err:
        logger.error("LLM server init failed: %s", _srv_err)
        return f"LLM server init failed: {_srv_err}"
    return None


def _report_server_not_ready(logger: logging.Logger, reason: str) -> int | None:
    """Say NOT READY loudly; ``None`` to stay up when a LeaderProxy runs (peers can still `peer llm` / `peer update`
    it, and ``/v1/debug/ping`` reports ``server_llm.ready = false``), else exit code 1 (solo server mode)."""
    from maxim.runtime import leader_proxy

    logger.error("LLM server NOT READY: %s", reason)
    print(f"  ✗ LLM server NOT READY: {reason}", file=sys.stderr)
    if not leader_proxy.leader_proxy_running():
        print("  ✗ No LeaderProxy runs in this process: exiting (1).", file=sys.stderr)
        return 1
    leader_proxy.set_server_llm_status(ready=False, reason=reason)
    print(
        "  ✗ Staying up, not ready, so peers can recover it (`maxim peer llm <model>`, `maxim peer update`); "
        "/v1/debug/ping reports server_llm.ready=false.",
        file=sys.stderr,
    )
    return None


def _run_server_mode(logger: logging.Logger) -> int:
    """``--mode server``: the LLM server + proxy, no agent loop, until Ctrl+C. An LLM that never becomes ready is
    reported NOT READY: the process stays up behind a LeaderProxy, and exits 1 without one (#1338)."""
    from maxim.exceptions import RUN_REFUSALS

    print("Maxim — server mode")
    try:
        try:
            _not_ready = _start_server_llm(logger)
        except RUN_REFUSALS as _refusal:
            # A server mode that kept going would leave the proxy forwarding to what it refused.
            _fix = getattr(_refusal, "fix_hint", None)
            print(f"\n  ✗ Refusing to serve: {_refusal}\n" + (f"    → {_fix}\n" if _fix else ""), file=sys.stderr)
            logger.error("server mode refused: %s", _refusal)
            return 2
        if _not_ready is not None:
            _rc = _report_server_not_ready(logger, _not_ready)
            if _rc is not None:
                return _rc
        else:
            from maxim.runtime import leader_proxy

            leader_proxy.set_server_llm_status(ready=True, reason="ready")
            logger.info("LLM server ready — accepting peer inference")
            print("  LLM server ready — accepting peer inference")

        print("  Proxy running — accepting peer commands")
        print("  Use --sim or --mode to start a session, or Ctrl+C to stop.\n")
        try:
            import threading

            from maxim.utils.cancellation import stop_event_registered

            stopped = threading.Event()  # set by a process stop request, so a stop signal ends the wait (#1344)
            with stop_event_registered(stopped):
                stopped.wait()
            print("\n  Shutting down.")
        except KeyboardInterrupt:
            print("\n  Shutting down.")
    finally:
        _stop_server_spawner(logger)
    return 0


def _stop_server_spawner(logger: logging.Logger) -> None:
    """Stop the LLM server this process spawned; a failed stop is logged (an orphan may still hold its port)."""
    try:
        from maxim.runtime.lane_backends import stop_active_spawner

        stop_active_spawner()
    except Exception as e:
        logger.warning("Could not stop the spawned LLM server (it may still hold its port): %s", e)


def _report_scenario_validation(
    args: Any, sim_source: Any, sim_sink: Any, *, nac: Any, memory_hub: Any, executor: Any
) -> bool:
    """Validate a finished ``--sim <scenario>`` run and print/write its verdict, through the one validation seam the
    benchmark also uses (#1392: this path judged the bio expectations against an empty snapshot). Returns whether
    every expectation passed."""
    import json as _json
    from maxim.simulation.validation import validate_finished_run

    hippo = getattr(args, "_sim_hippo", None)

    # One seam with the benchmark (#1392): the snapshot and tool stats come from the live run.
    results = validate_finished_run(
        sim_source.expectations,
        sink=sim_sink,
        tag_times=sim_source.tag_times,
        hippocampus=hippo,
        nac=nac,
        memory_hub=memory_hub,
        executor=executor,
    )

    passed = all(r.passed for r in results)
    scenario_name = sim_source.definition.name

    print(f"\n{'PASS' if passed else 'FAIL'}: {scenario_name}")
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        desc = r.expectation.description or r.expectation.type
        print(f"  [{status}] {desc}")
        if not r.passed and r.detail:
            print(f"         {r.detail}")
    print(f"\nActions recorded: {len(sim_sink.agent_actions)}")
    for a in sim_sink.agent_actions[:20]:
        tag = "[BLOCKED]" if a.blocked else ("[OK]" if a.result_success else "[FAIL]")
        print(f"  {tag} {a.tool_name}")

    report_path = getattr(args, "sim_report", None)
    if report_path:
        report = {
            "scenario": scenario_name,
            "passed": passed,
            "action_count": len(sim_sink.agent_actions),
            "expectations_met": [r.expectation.description or r.expectation.type for r in results if r.passed],
            "expectations_failed": [
                f"{r.expectation.description or r.expectation.type}: {r.detail}" for r in results if not r.passed
            ],
        }
        with open(report_path, "w") as f:
            _json.dump(report, f, indent=2)
        print(f"Report written to {report_path}")
    return passed


def _detect_role_or_warn(raw_argv: list[str]) -> None:
    """Run role detection once at startup (Plan 2 R2a); a failure warns and startup continues, except an
    unreadable config dir, which every later step would hit too."""
    from maxim.exceptions import ConfigDirUnreadable

    try:
        from maxim.runtime.role import detect_and_apply_role

        detect_and_apply_role(raw_argv)
    except ConfigDirUnreadable:
        raise  # an unreadable config dir is not "role unknown": cli.main renders it, once (#1403)
    except Exception as _role_err:
        # Fix #3 (R2 review): role detection failures must not block
        # startup, but a silent DEBUG log hides real problems. Promote
        # to WARNING and emit a structured event so the failure shows
        # up in both human logs and the JSONL stream.
        _role_logger = logging.getLogger(__name__)
        _role_logger.warning("role detection failed: %s", _role_err)
        try:
            from maxim.utils.structured_logging import log_structured

            log_structured(
                _role_logger,
                logging.WARNING,
                event="role_detection_failed",
                data={"error": f"{type(_role_err).__name__}: {_role_err}"},
            )
        except Exception:
            pass


def _build_cli_comms(args: Any, agentic_agent: Any) -> Any:
    """The CLI's comms stack, when enabled (``--comms`` or ``MAXIM_COMMS_ENABLED``): wired to the agent, so its inbound
    messages land on the bus the run's loop watches (#1481). Returns the gateway, or None. Moved from ``_main_impl``
    (rule T; Session A's grant)."""
    comms_enabled = bool(getattr(args, "comms", False)) or os.environ.get("MAXIM_COMMS_ENABLED", "").lower() in (
        "1",
        "true",
        "yes",
    )
    gateway = None
    if comms_enabled:
        from maxim.runtime.bootstrap import build_comms_stack

        gateway, _conv_manager = build_comms_stack(
            agent=agentic_agent,
        )
    return gateway


_LOCAL_ROUTER_READY_TIMEOUT_S = 120.0  # foundry and --auto-curate wait this long for a warmed router


def _curate_router_factory(profile: str, built: list[Any]) -> Callable[[], Any | None]:
    """The ``--auto-curate`` router, built through :func:`_cli_local_router` only when ``auto_curate`` calls this:
    after it finds a coverage gap, so full coverage never asks about a missing model (#1396, owner decision
    2026-11-12). The factory's None is the template fallback; a build or warmup error keeps what was built, as
    before the move.

    Every router it builds is appended to ``built`` before warmup, and the caller unloads it once curation ends
    (#1657), so the curation model is not still resident while the sim loads its own. It waits for the warmed router
    like foundry does; one that is not ready in time is not handed to the runners (template fallback)."""

    from maxim.exceptions import RUN_REFUSALS

    def build() -> Any | None:
        router = None
        try:
            router = _cli_local_router(profile, fallback_user="curation")
            if router is None:
                return None
            built.append(router)
            router.warmup()
            if not router.wait_ready(timeout=_LOCAL_ROUTER_READY_TIMEOUT_S):
                print("  WARNING: LLM failed to load — curation will use template fallback.")
                return None
        except RUN_REFUSALS:
            raise  # an offline refusal is not a template fallback (#1315 item 10b)
        except Exception as _llm_err:
            logging.getLogger("maxim").debug("LLM init for curation failed: %s", _llm_err)
        return router

    return build


def _auto_curate_before_sim(args: Any, _sim_entity_ref: str | None) -> None:
    """E3: pre-sim auto-curation (``--auto-curate``). Moved out of ``_main_impl`` (rule T) by #1396, which routes its
    ``--llm`` router through :func:`_cli_local_router`, so a missing model is asked about before warmup, and builds
    it only once ``auto_curate`` finds a gap (:func:`_curate_router_factory`)."""
    from maxim.exceptions import RUN_REFUSALS

    _auto_curate = bool(getattr(args, "auto_curate", False))
    _no_curate = bool(getattr(args, "no_curate", False))
    if _auto_curate and not _no_curate and _sim_entity_ref:
        _curate_threshold = int(getattr(args, "curate_threshold", 5) or 5)
        # Infer genre from entity_ref or --foundry-genre flag
        _curate_genre = getattr(args, "foundry_genre", "fantasy") or "fantasy"

        try:
            from maxim.embodiment.component_registry import ComponentRegistry
            from maxim.simulation.foundry import auto_curate

            _curate_registry = ComponentRegistry()

            # Build ComponentIndex for dedup (optional — degrades gracefully)
            _curate_index = None
            try:
                from maxim.embodiment.component_index import ComponentIndex

                _curate_index = ComponentIndex(_curate_registry)
            except Exception as _idx_err:
                logging.getLogger("maxim").debug("ComponentIndex unavailable for dedup: %s", _idx_err)

            # The --llm router is built (and a missing model asked about) only once a coverage gap is found.
            _curate_profile = str(getattr(args, "language_model", "") or "").strip()

            print(f"Auto-curating {_curate_genre} components (threshold={_curate_threshold})...")
            _curate_built: list[Any] = []
            try:
                _curate_report = auto_curate(
                    genre=_curate_genre,
                    threshold=_curate_threshold,
                    registry=_curate_registry,
                    component_index=_curate_index,
                    llm_router_factory=(
                        _curate_router_factory(_curate_profile, _curate_built) if _curate_profile else None
                    ),
                )
            finally:
                for _router in _curate_built:  # this function owns the curation router (#1657)
                    _router.unload()
            if _curate_report.total_promoted > 0:
                print(
                    f"  Curated: {_curate_report.total_promoted} promoted, "
                    f"{_curate_report.total_skipped_dedup} dedup-skipped"
                )
            elif _curate_report.categories_below_threshold == 0:
                print("  Coverage OK — no curation needed")
            else:
                print(f"  Generated {_curate_report.total_generated} candidates, none promoted (below score threshold)")
        except RUN_REFUSALS:
            raise  # the run refuses, exit 2 (cli.main), not "Auto-curation failed" (#1315 item 10b)
        except Exception as _cur_err:
            logging.getLogger("maxim").warning("Auto-curation failed: %s", _cur_err)
            print(f"  WARNING: Auto-curation failed ({_cur_err})", file=sys.stderr)
    elif _auto_curate and not _no_curate and not _sim_entity_ref:
        print(
            "  NOTE: --auto-curate requires --embodiment to determine genre context; skipping curation.",
            file=sys.stderr,
        )


def _handle_foundry(args: Any, _foundry_theme: str) -> int:
    """``maxim --foundry <theme>``: the Asset Foundry run (moved verbatim out of ``_main_impl``, #1315 step 0a)."""
    from maxim.simulation.foundry import FoundryRunner

    # Build a lightweight LLM router for generation when --llm is set.
    # The foundry dispatches before the full agent stack, so it creates
    # its own router from the profile name (same pattern as ExecAgent).
    from maxim.exceptions import RUN_REFUSALS

    _foundry_llm = None
    _foundry_profile = str(getattr(args, "language_model", "") or "").strip()
    if _foundry_profile:
        try:
            _foundry_llm = _cli_local_router(_foundry_profile, fallback_user="foundry")
            if _foundry_llm is not None:
                _foundry_llm.warmup()
                print(f"  Waiting for LLM ({_foundry_profile}) to load...")
                if not _foundry_llm.wait_ready(timeout=_LOCAL_ROUTER_READY_TIMEOUT_S):
                    print("  WARNING: LLM failed to load — foundry will use template fallback.")
                    _foundry_llm.unload()  # was a hasattr("shutdown") call LLMRouter never answered (#1657)
                    _foundry_llm = None
                else:
                    print(f"  LLM ready: {_foundry_profile}")
        except RUN_REFUSALS:
            raise  # the foundry refuses, exit 2 (cli.main), never a template run that reports success (#1315 item 10b)
        except Exception as e:
            print(f"  WARNING: LLM init failed ({e}) — using template fallback.")

    runner = FoundryRunner(
        theme=_foundry_theme,
        genre=getattr(args, "foundry_genre", "fantasy"),
        category=getattr(args, "foundry_category", None),
        llm_router=_foundry_llm,
        dry_run=bool(getattr(args, "foundry_dry_run", False)),
    )
    result = runner.run(count=int(getattr(args, "foundry_count", 10) or 10))

    print(f"\nFoundry complete: {result.output_dir}")
    print(f"Generated: {result.generated} | Validated: {result.validated} | Tested: {result.tested}")
    print(f"Promoted: {len(result.promoted)} | Review: {len(result.review)} | Rejected: {len(result.rejected)}")
    if result.promoted:
        print("\nPromoted components:")
        for s in result.promoted:
            print(f"  {s.candidate_name} ({s.total_score:.2f})")

    return 0


# The CLI agent's id: its AgentConfig's and the loop seam's identity= (#1227), one source.
_CLI_AGENT_ID = "cli_agent"


def _cli_agent_config(*, mem_dir: str | None, is_sim_mode: bool, embodiment_ref: str | None) -> Any:
    """The CLI agent's ``AgentConfig`` (moved out of ``_main_impl``, #1315 item 3), carrying its tool policy:
    ``runtime/tool_policy.py::cli_tool_policy``, the operator's own agent, gated at dispatch by the run mode and
    the autonomy level."""
    from maxim.runtime.agent_factory import AgentConfig
    from maxim.runtime.tool_policy import cli_tool_policy

    return AgentConfig(
        agent_id=_CLI_AGENT_ID,
        role="pc",
        persistence_dir=mem_dir,
        with_bio_stack=True,
        with_executor=True,
        with_pain_bridge=not is_sim_mode,
        with_fear_gate=not is_sim_mode,
        embodiment_ref=embodiment_ref,
        policy=cli_tool_policy(),
    )


# The positional subcommands that run no simulation. `roy run` runs sims in-process, and a subcommand not listed here
# stays unknown, so a stop exits 4: a new one is strict until someone declares it (#1344).
_NON_SIM_SUBCOMMANDS = frozenset(
    {
        "serve",
        "tunnel",
        "doctor",
        "device",
        "connect",
        "discover",
        "embody",
        "bench",
        "model",
        "config",
        "peer",
        "oasis",
        "hive",
        "substrate",
        "llm",
    }
)


def _declare_subcommand_mode(raw_argv: Sequence[str]) -> None:
    """Tell the CLI's signal handling (#1344) what a positional subcommand is, before it dispatches."""
    from maxim import cli_signals

    if not raw_argv:
        return
    if list(raw_argv[:2]) == ["roy", "run"]:
        cli_signals.entered_sim_mode()
    elif raw_argv[0] in _NON_SIM_SUBCOMMANDS or raw_argv[0] == "roy":
        cli_signals.entered_non_sim_mode()


def _declare_run_mode(args: Any) -> None:
    """Tell the CLI's signal handling (#1344) whether this run is a simulation, once the flags are parsed.

    A sim (``--sim`` in any shape: goal, scenario, curriculum, interactive; ``--dm``; ``--research``; ``--benchmark``;
    ``--foundry``) exits 4 on a stop, a typed abort. Every other flag run is a non-sim mode: a NEW sim flag must be
    added here, or its stop exits 0. The bare menu is non-sim until ``_run_menu_sim`` starts a sim. Before this runs
    the mode is unknown, and a SIGTERM then exits 4 (the strict default).
    """
    from maxim import cli_signals

    sim = (
        getattr(args, "sim", None) is not None
        or bool(getattr(args, "dm", None))
        or bool(getattr(args, "research", False))
        or bool(getattr(args, "foundry", None))  # its gauntlet's AUTs run active: the strict reading (#1344 delta)
        or getattr(args, "benchmark", None) is not None
    )
    if sim:
        cli_signals.entered_sim_mode()
    else:
        cli_signals.entered_non_sim_mode()


def _reuse_bio_pain_bus_for_sim(args: Any, *, pain_bus: Any, hippocampus: Any, nac: Any) -> None:
    """A ``--sim`` run reuses the bio-stack's PainBus and hippocampus (moved verbatim out of ``_main_impl``, #1264
    rule T): ``args._sim_pain_bus`` / ``args._sim_hippo`` are what the run and its report read. Logs on the
    ``maxim`` logger, as ``_main_impl``'s own ``logger`` does."""
    _sim_pain_bus = pain_bus
    logging.getLogger("maxim").info(
        "Sim reusing bio-stack PainBus (hippocampus=%s, nac=%s)",
        hippocampus is not None,
        nac is not None,
    )

    args._sim_pain_bus = _sim_pain_bus
    args._sim_hippo = hippocampus


def _cleanup_sim_sandbox(args: Any) -> None:
    """Clean up simulation sandbox (but preserve the log): a --sim scenario's teardown (moved verbatim out of
    ``_main_impl``, rule T for #1185, paying for its ``response_policy`` argument)."""
    sim_tmpdir = getattr(args, "_sim_tmpdir", None)
    if sim_tmpdir is not None:
        import shutil

        original_cwd = getattr(args, "_sim_original_cwd", "/")
        os.chdir(original_cwd)
        try:
            shutil.rmtree(str(sim_tmpdir))
            print(f"  Sandbox cleaned up: {sim_tmpdir}")
        except Exception as e:
            print(f"  Warning: failed to clean sandbox: {e}")


def _run_cli_interactive_sim(args: Any, *, agent: Any, llm_worker: Any, entity_ref: Any) -> NoReturn:
    """``--sim interactive``: the full generative sim with interactive mode on, then exit with its result's code.

    The sim builds its own agents, so the CLI's ``agent`` and ``llm_worker`` are stopped on the way out: the worker,
    and the agent's plan writers that its ``__init__`` started (#1263). Moved out of ``_main_impl`` (rule T)."""
    from maxim.simulation.orchestrator import start_simulation_mode

    sim_debug = bool(getattr(args, "debug", False) or getattr(args, "sim_debug", False))
    try:
        result = start_simulation_mode(
            goal="open interactive session — respond to user input naturally",
            max_turns=200,
            response_timeout=120.0,
            debug=sim_debug,
            entity_ref=entity_ref,
            llm_profile=_cli_llm_profile(args),
        )
        sys.exit(_simulation_result_exit_code(result))
    finally:
        try:
            if llm_worker:
                llm_worker.stop()
        finally:
            agent.stop_plan_threads()  # even when the worker's stop raised


def _run_cli_agentic_loop(
    args: Any,
    *,
    agent: Any,
    environment: Any,
    state: Any,
    memory: Any,
    decision_engine: Any,
    executor: Any,
    autonomy_controller: Any,
    llm_worker: Any,
    hippocampus: Any,
    memory_hub: Any,
    pain_bus: Any,
    nac: Any,
    bio: Any,
    evaluators: Any,
    max_steps: int,
    run_id: str,
    embodiment_ref: Any,
) -> int:
    """The CLI agent's loop, through ``bootstrap.run_loop_stack`` (#1840), then a ``--sim`` scenario's verdict; returns
    the exit code. Moved out of ``_main_impl`` (rule T), which builds every component; this states the full stack, the
    CLI's component set unchanged (``docs/plans/loop_stack_builder.md``). It stops ``llm_worker`` and the agent's plan
    writers (#1263) when the loop ends.

    ``bio`` is the agent's ``BioStack`` (``with_bio_stack=True`` always builds one, and a failed build raises): the
    PFC deliberation pair (ThoughtGate + BioEnrichmentPipeline) is read from it here, directly, so a renamed field
    raises instead of becoming a silent ``None``, and it is the stack ``run_loop_stack`` checks every component
    against (#1858)."""
    from maxim.runtime.bootstrap import run_loop_stack

    # Check for simulation mode — wire percept_source and action_sink
    sim_source = getattr(args, "_sim_source", None)
    sim_sink = getattr(args, "_sim_sink", None)

    # In sim mode, reuse the bio-stack's PainBus for headless
    # pain routing.  Pre-F2 this built a SECOND PainBus on
    # the same hippocampus/nac — review fix (Arch #1) caught
    # the double-subscription.  The bio-stack already has
    # hippocampus + nac subscribers wired.
    if sim_source is not None:
        _reuse_bio_pain_bus_for_sim(args, pain_bus=pain_bus, hippocampus=hippocampus, nac=nac)

    try:
        run_loop_stack(
            identity=_CLI_AGENT_ID,  # #1227: the CLI agent's id, bound on this (the main) thread
            agent=agent,
            environment=environment,
            state=state,
            memory=memory,
            decision_engine=decision_engine,
            executor=executor,
            autonomy_controller=autonomy_controller,
            llm_worker=llm_worker,
            hippocampus=hippocampus,
            memory_hub=memory_hub,
            pain_bus=pain_bus,  # the stack's own: a --sim run reuses it (args._sim_pain_bus is this same bus)
            # PFC deliberation: ThoughtGate + BioEnrichmentPipeline from BioStack
            bio_enrichment_pipeline=bio.bio_enrichment_pipeline,
            thought_gate=bio.thought_gate,
            default_network=None,  # the CLI agent has no reactive behaviours
            imagination_trigger=None,
            evaluators=evaluators,
            protocol_registry=None,
            sim_adapter=None,
            aut_mode="llm-primary",
            substrate_telemetry=None,
            substrate_policy=None,
            substrate_action_gate=None,
            percept_source=sim_source,
            action_sink=sim_sink,
            response_policy=None,  # a scripted scenario has no response policy: it answers no prompt
            state_home=getattr(args, "_sim_tmpdir", None),  # a --sim run's state goes with its sandbox
            consolidation=None,  # the loop's default session-end
            # _cli_agentic_llm_worker sets the coach and embodiment on the worker exactly when --embodiment is given
            # (and the run is not a --sim): both stated here from the same embodiment_ref. Without it the statement is
            # "no coach", a real check; with it the coach object is the one that helper built, so only that case reads
            # it back from the worker.
            acting_coach=llm_worker.acting_coach if llm_worker is not None and embodiment_ref is not None else None,
            is_embodied=llm_worker is not None and embodiment_ref is not None,
            bio=bio,
            omitted={
                "default_network": "the CLI agent is headless: no reactive behaviours are built (#1844)",
                "imagination_trigger": "the CLI agent builds no imagination designer (#1844)",
            },
            optional={},
            max_steps=max_steps,
            run_id=run_id,
            stop_event=threading.Event(),  # registered for the run: its proposal wait sees a stop (#1344)
        )
    finally:
        try:
            if llm_worker:
                llm_worker.stop()
        finally:
            # The agent's plan writers start in its __init__ and nothing else ends them (#1263), even a raising stop.
            agent.stop_plan_threads()

    # If simulation mode, validate expectations and report
    if sim_source is not None and sim_sink is not None:
        passed = _report_scenario_validation(
            args, sim_source, sim_sink, nac=nac, memory_hub=memory_hub, executor=executor
        )

        # Save sim log and disable logging
        from maxim.simulation.sim_logger import disable_sim_logging

        saved_log = disable_sim_logging()
        if saved_log:
            print(f"  Simulation log saved: {saved_log}")

        _cleanup_sim_sandbox(args)  # Clean up simulation sandbox (but preserve the log)

        return 0 if passed else 1

    return 0


def _handle_generate_simulation(args: Any, gen_description: str) -> NoReturn:
    """``--generate-simulation``: one scenario through a router this command builds, its calls bound to
    ``CallRole.AGENT`` (outside a sim; B0b G7, never a private backend that bypasses the router). Exits."""
    from pathlib import Path

    from maxim.runtime.lane_backends import build_primary_router
    from maxim.simulation.simulation_generator import generate_scenario
    from maxim.utils.call_identity import CallRole

    output_path = getattr(args, "output", None)
    output = Path(output_path) if output_path else None
    llm_profile = str(getattr(args, "language_model", "") or "").strip() or None

    try:
        router, _manager = build_primary_router(profile=llm_profile)
        if router is None:
            raise RuntimeError(f"no LLM router could be built for profile {llm_profile!r}")
        yaml_str = generate_scenario(gen_description, llm=router, role=CallRole.AGENT, output_path=output)
        if output is None:
            print(yaml_str)
    except Exception as e:
        print(f"Error generating scenario: {e}")
        sys.exit(1)
    sys.exit(0)


def _run_top_level_benchmark(args: Any, _benchmark_arg: str) -> NoReturn:
    """``maxim --benchmark <tier>``: the multi-model benchmark run (moved verbatim out of ``_main_impl``, #932, the
    touch rule, carrying the move of ``_validate_sim_only_flags`` ahead of the early dispatches)."""
    from maxim.simulation.benchmark import BenchmarkRunner

    models_raw = getattr(args, "models", None)
    if not models_raw:
        print("  Error: --models is required for --benchmark")
        print("  Example: maxim --benchmark tier1 --models mistral-7b,qwen2.5-14b")
        sys.exit(1)

    models = [m.strip() for m in models_raw.split(",") if m.strip()]
    campaign = getattr(args, "campaign", None)
    if not campaign:
        # Default campaign suite based on tier
        _tier_campaigns = {
            "tier1": "scenarios/benchmarks/cognitive_suite.yaml",
            "tier2": "scenarios/benchmarks/biosystem_suite.yaml",
            "tier3": "scenarios/benchmarks/embodiment_suite.yaml",
            "all": "scenarios/benchmarks/cognitive_suite.yaml",
        }
        campaign = _tier_campaigns.get(_benchmark_arg, _tier_campaigns["all"])

    runner = BenchmarkRunner(
        models=models,
        suite_path=campaign,
        runs=getattr(args, "runs", 1) or 1,
        output_dir=getattr(args, "benchmark_output", None),
        baseline_path=getattr(args, "baseline", None),
        mode="benchmark",  # literal, like dm/research — the _resolve_mode default is dead post-normalize
        max_turns=50,
        response_timeout=60.0,
        debug=bool(getattr(args, "debug", "")),
    )

    report = runner.run()
    print(report.summary_table())

    report_dir = runner.save_report(report)
    print(f"\n  Report saved: {report_dir}\n")

    if getattr(args, "write_paper", False):
        _write_benchmark_paper(runner, report, report_dir)

    sys.exit(report.exit_code())  # 2 refused (V26), 0 all passed, 1 otherwise


def _main_impl(argv: Sequence[str] | None = None) -> int:
    """Original ``main`` body.  Wrapped by :func:`main` for typed-error surfacing."""
    # Detect Blackwell GPU and apply GStreamer guards BEFORE any CUDA-touching
    # imports.  This was previously at module-import time; moved here so that
    # ``import maxim`` has no subprocess side effects.
    from maxim.utils.gpu_detect import ensure_blackwell_guards

    ensure_blackwell_guards()

    from maxim.utils.last_run import (
        should_save,
        save_last_run,
        load_last_run,
        load_all_runs,
        clear_last_run,
        format_all_runs,
    )

    raw_argv = list(argv) if argv is not None else sys.argv[1:]

    # Plan 1 R1 dual-format logging: honor MAXIM_LOG_FILE for every entry
    # path, not just the main sim loop. Subcommands (doctor, peer, tunnel)
    # short-circuit below before the sim loop calls configure_logging, so
    # we need an early call here to attach the StructuredFormatter JSONL
    # handler. Verbosity 0 (WARNING) is a safe default — the sim loop
    # still calls configure_logging(force=True) later with its own
    # verbosity, and the JSONL handler is deduped by absolute path.
    configure_logging(verbosity=0)

    # Plan 2 R2a: explicit role detection. Must run AFTER configure_logging
    # (so role_detected hits the JSONL handler if MAXIM_LOG_FILE is set) and
    # BEFORE subcommand dispatch (so `maxim doctor` / `maxim peer X` both
    # emit the event instead of only the sim loop). See
    # docs/plans/archive/llm_path_typed_errors.md R2a + feedback_subcommand_logging_gap.md.
    _detect_role_or_warn(raw_argv)

    # C7a of config_unification.md: solo + cloud-key auto-detect.
    # Runs AFTER detect_and_apply_role so MAXIM_ROLE is exported and
    # the auto-detect can gate on role == solo. Implicitly enables the
    # cloud-LLM gates when a cloud API key is present but no local
    # model is configured, so bare ``ANTHROPIC_API_KEY=sk-... maxim``
    # "just works." Each implicit-set logs INFO so the auto-config
    # is visible.
    #
    # Post-implementation Architecture #3 fold: narrow the exception
    # catch from bare ``Exception`` to ``ImportError`` only. The
    # function itself does only idempotent env-var ``setdefault``
    # writes — no operational reason for it to raise. A bare-Exception
    # swallow would silently hide a real bug (e.g., a regression in
    # the env-var setdefault path) under the operator's "maxim doesn't
    # find an LLM" symptom. ``ImportError`` is the one legitimate
    # failure mode (the cli_utils import path could be broken in a
    # stripped-down install).
    try:
        from maxim.cli_utils import configure_cloud_solo_auto_detect
    except ImportError as _autodetect_err:
        logging.getLogger(__name__).debug(
            "C7a auto-detect skipped: cli_utils import failed (%s)",
            _autodetect_err,
        )
    else:
        configure_cloud_solo_auto_detect(logging.getLogger(__name__))

    # Stage A observability: print loud warning if trace flags are active so
    # users don't leave them on accidentally (log volume + request-id exposure).
    from maxim.models.language.mesh_trace import print_startup_warning_if_enabled

    print_startup_warning_if_enabled()

    # Subcommand dispatch — intercepts positional subcommands before argparse.
    _declare_subcommand_mode(raw_argv)
    _tool_rc = _dispatch_tool_cli(raw_argv)
    if _tool_rc is not None:
        return _tool_rc
    _hivemind_rc = _dispatch_hivemind_cli(raw_argv)
    if _hivemind_rc is not None:
        return _hivemind_rc
    if raw_argv and raw_argv[0] == "config":
        # `maxim config get/set/list/path/edit` — instance-level operator
        # config per config_unification.md C2. The verbs write to
        # ~/.config/maxim/config.json via the canonical writer module.
        from maxim.runtime.config_cli import run_config_subcommand

        return run_config_subcommand(raw_argv[1:])

    if raw_argv and raw_argv[0] == "peer":
        # `peer connect/show/forget` go to the peer config module;
        # `peer test` is a diagnostic that lives with `doctor`.
        peer_action = raw_argv[1] if len(raw_argv) > 1 else ""
        if peer_action in (
            "connect",
            "show",
            "key",
            "forget",
            "update",
            "restart",
            "llm",
            "version",
            "logs",
            "install",
            "deps",
            "list-nodes",
            "list-drained",
            "init-mesh",
            "add-node",
            "remove-node",
            "--node",
        ):
            from maxim.peer import run_peer_connect_subcommand

            return run_peer_connect_subcommand(raw_argv[1:])
        from maxim.doctor import run_peer_subcommand

        return run_peer_subcommand(raw_argv[1:])

    # Handle --last, --show-last, --clear-last before full parse
    _refuse_sim_with_saved_run_flag(raw_argv)
    if "--show-last" in raw_argv:
        print(format_all_runs())
        return 0
    if "--clear-last" in raw_argv:
        if clear_last_run():
            print("  Saved runs cleared.")
        else:
            print("  No saved runs to clear.")
        return 0
    if "--last" in raw_argv:
        # Parse just --last N
        idx_pos = raw_argv.index("--last")
        n = 1
        if idx_pos + 1 < len(raw_argv):
            try:
                n = int(raw_argv[idx_pos + 1])
            except ValueError:
                pass
        last = load_last_run(n)
        if last is None:
            runs = load_all_runs()
            if not runs:
                print("  No saved runs. Run a simulation first.")
            else:
                print(f"  No run at index {n}. Available:")
                print(format_all_runs())
            return 1
        print(f"  Re-running: {last['command']}")
        raw_argv = last["args"]

    args, _launch_exit = _parsed_launch(raw_argv)
    if _launch_exit is not None:
        return _launch_exit

    # ── Early leader proxy bootstrap (before _normalize_args; see _early_leader_boot) ──
    _boot_rc = _early_leader_boot()
    if _boot_rc is not None:
        return _boot_rc

    # ── Normalize args (after proxy boot — can trigger heavy CUDA imports) ──
    _normalize_args(args)
    _script_turns = _sim_script_turns(args)  # --sim-script: refused (exit 1) before anything starts
    _validate_sim_only_flags(args)  # before every dispatch, so no early one drops a sim-only flag (#932)

    # Save this invocation if it's meaningful
    if should_save(raw_argv):
        save_last_run(raw_argv)

    _early_rc = _dispatch_early_commands(args, raw_argv)
    if _early_rc is not None:
        return _early_rc

    sim_path = getattr(args, "sim", None)

    # Simulation mode if requested — runs full agentic pipeline with fake percepts
    if sim_path is not None:
        from pathlib import Path

        from maxim.simulation.scenario_source import ScenarioSource
        from maxim.simulation.sinks import RecordingSink

        # ── Safety net: detect stale sim processes from previous runs ──
        # Graceful shutdown (Ctrl+C → orchestrator cleanup → LLM cancellation)
        # handles the common case, but kill -9, crashes, and detached shells
        # can still leave zombie maxim processes that keep hitting the LLM
        # backend and burning cloud credits. Scan for them before starting
        # anything new. Warn always; reap only when user opts in explicitly
        # (--reap-orphans flag or MAXIM_REAP_ORPHANS=1).
        try:
            from maxim.runtime.orphan_reaper import (
                find_orphans,
                reap_orphans,
                warn_about_orphans,
            )

            _orphans = find_orphans()
            if _orphans:
                warn_about_orphans(_orphans)
                _reap_requested = bool(getattr(args, "reap_orphans", False)) or os.environ.get(
                    "MAXIM_REAP_ORPHANS", ""
                ).strip() not in ("", "0", "false", "no")
                if _reap_requested:
                    _killed = reap_orphans(_orphans)
                    print(f"  Reaped {_killed} stale sim process(es).\n", file=sys.stderr)
        except Exception as _e:
            logging.getLogger("maxim").debug("Orphan reaper check failed: %s", _e)

        # Parse --debug subsystem selection
        _debug_raw = getattr(args, "debug", None)
        _debug_all = _debug_raw == "all"
        # Human-readable aliases for bio-system debug subsystems
        _DEBUG_ALIASES = {
            "memory": "hippo",
            "recall": "hippo",
            "causal": "nac",
            "reward": "nac",
            "semantic": "atl",
            "concepts": "atl",
            "temporal": "scn",
            "clock": "scn",
        }
        _debug_subs = set()
        if _debug_raw and _debug_raw != "all":
            raw_subs = {s.strip().lower() for s in _debug_raw.split(",")}
            _debug_subs = {_DEBUG_ALIASES.get(s, s) for s in raw_subs}
        if _debug_all or "hippo" in _debug_subs:
            os.environ["MAXIM_HIPPO_TRACE"] = "1"
        if _debug_all or "nac" in _debug_subs:
            os.environ["MAXIM_NAC_TRACE"] = "1"
        if _debug_all or "atl" in _debug_subs:
            os.environ["MAXIM_ATL_TRACE"] = "1"

        # -- Detect sim mode from --sim value ---------------------------------
        _sim_val = str(sim_path).strip()

        # New unified detection:
        # - "agent", "research", "benchmark" → legacy aliases
        # - ends with .yaml/.yml → YAML campaign/scenario
        # - "interactive" or empty → REPL
        # - anything else → goal string for generative campaign
        # (legacy aliases: --sim agent/research/benchmark still work, but the preferred forms are --sim "goal" /
        # --research / --benchmark)
        _sim_kind = _sim_value_kind(_sim_val)
        _is_yaml = _sim_kind == "yaml"
        _is_legacy_agent = _sim_kind == "agent"
        _is_legacy_research = _sim_kind == "research"
        _is_interactive = _sim_kind == "interactive"
        _is_goal_string = _sim_kind == "goal"

        # If --research flag is set with a goal string, use research mode
        _wants_research = getattr(args, "research", False)
        # If --goal is set explicitly, it overrides the --sim value as goal
        _explicit_goal = getattr(args, "sim_goal", None)

        # ── Apply sim display config EARLY so every subcommand sees it ───
        # Previously set_display_tier was only called inside the scenario-file
        # branch further down, so freeform-goal / research / benchmark / DM
        # paths all ran with the default CLEAN tier — bio/debug display modes
        # were silently no-ops for every path except explicit YAML scenarios.
        # This is upstream of enable_sim_logging because sim_logger reads the
        # tier global when each event fires, not when logging is enabled.
        try:
            from maxim.simulation.sim_logger import (
                set_display_tier as _set_display_tier_early,
                set_interactive_mode as _set_interactive_mode_early,
                set_show_channels as _set_show_channels_early,
            )

            _display_arg_early = getattr(args, "display", "bio")
            _set_display_tier_early(_display_arg_early)
            if _display_arg_early == "debug":
                _set_show_channels_early("all")
            # Auto-interactive detection: when the user did not pass
            # --interactive on the command line, default to ON for DM
            # campaigns (where the user makes choices) and OFF for
            # generative sims (where the orchestrator drives input).
            _set_interactive_mode_early(
                _resolve_interactive_mode(
                    args,
                    is_dm=bool(getattr(args, "dm", False))
                    or (_is_yaml and _is_dm_campaign_yaml(Path(_sim_val).resolve())),
                    is_tty=sys.stdout.isatty(),
                )
            )
            _show_channels_early = getattr(args, "show_channels", None)
            if _show_channels_early:
                _set_show_channels_early(_show_channels_early)
        except Exception as _e:
            logging.getLogger("maxim").warning("Failed to apply sim display config: %s", _e)

        # ── MaximDisplay — rich panel UI when interactive mode is on ──
        # Must happen BEFORE any sim path branches, since generative
        # campaigns, DM campaigns, and agent sims all read from the
        # active display via sim_logger routing.
        _maxim_display = None
        try:
            from maxim.interactive.display import create_display
            from maxim.simulation.sim_logger import (
                get_interactive_mode,
                set_active_display,
            )

            if get_interactive_mode().value == "on":
                _maxim_display = create_display("auto")
                if _maxim_display is not None:
                    _maxim_display.start()
                    set_active_display(_maxim_display)
                    logging.getLogger("maxim").info("MaximDisplay started (interactive mode)")
        except Exception as _disp_exc:
            logging.getLogger("maxim").warning("MaximDisplay unavailable: %s", _disp_exc)

        # ── E0: extract entity_ref for sim embodiment ──────────────────
        # No _is_sim_mode gate — all sim paths (generative, DM, agent,
        # interactive) support entity_ref. The enclosing `if sim_path`
        # block already gates non-sim paths. Pre-merge review cross-
        # confirmed that the _is_sim_mode gate silently dropped
        # --embodiment for the primary (generative/DM) use cases.
        _sim_entity_ref = getattr(args, "embodiment", None)

        # Resolve embodiment depth (level 2 default, level 3 with --deep-embodiment)
        try:
            from maxim.embodiment.resolution import get_embodiment_depth

            get_embodiment_depth(args)
        except Exception:
            pass

        # Default to base_humanoid embodiment for sim mode (0.7+).
        # The agent gets physical affordances (move, look, pick_up, use, speak, rest)
        # which unlocks the full 0.7 chain: Acting Coach, imagination, scene-scoped tools.
        # Pass --no-embodiment to disable (pre-0.7 behavior).
        _no_embodiment = bool(getattr(args, "no_embodiment", False))
        if _sim_entity_ref is None and not _no_embodiment:
            _sim_entity_ref = "bodies/base_humanoid"
            logging.getLogger("maxim").info(
                "Sim embodiment defaulting to bodies/base_humanoid (pass --no-embodiment to disable)"
            )

        # ── E3: Pre-sim auto-curation ─────────────────────────────────
        _auto_curate_before_sim(args, _sim_entity_ref)

        # ── Generative campaign mode (new default for goal strings) ──
        if _is_goal_string and not _is_legacy_agent:
            goal = _explicit_goal or _sim_val
            _aut_mode_val = getattr(args, "aut_mode", "llm-primary")
            # --research with --aut-mode substrate-primary means
            # "per-tick substrate telemetry on", not "spin up the
            # multi-agent paper-writing harness". Phase 0 of
            # docs/plans/grounded_language_acquisition.md.
            if _wants_research and _aut_mode_val != "substrate-primary":
                _run_research_from_cli(args, goal, debug_raw=_debug_raw)  # Generative + research report; exits
            else:
                _run_goal_sim(
                    args,
                    goal,
                    debug_raw=_debug_raw,
                    aut_mode=_aut_mode_val,
                    research_telemetry=bool(_wants_research),
                    entity_ref=_sim_entity_ref,
                    pre_campaign_turns=_script_turns,
                )

        # ── Legacy: agent mode (deprecated alias) ──
        _sim_agent = _is_legacy_agent
        if _sim_agent:
            from maxim.simulation.orchestrator import start_simulation_mode

            goal = getattr(args, "sim_goal", None) or "test the agent's capabilities"
            mode = _resolve_mode(args)
            debug = bool(_debug_raw)
            resume_sim = getattr(args, "resume_sim", None)

            result = start_simulation_mode(
                goal=goal,
                mode=mode,
                debug=debug,
                resume_session=resume_sim,
                continuous=bool(getattr(args, "continuous", False)),
                no_sim_env=bool(getattr(args, "no_sim_env", False)),
                sandbox_backend=getattr(args, "sandbox_backend", "auto"),
                sandbox_image=getattr(args, "sandbox_image", "python:3.12-slim"),
                sandbox_network=getattr(args, "sandbox_network", "none"),
                aut_model=getattr(args, "aut_model", None),
                aut_mode=getattr(args, "aut_mode", "llm-primary"),
                **_sim_turn_caps(args),
                entity_ref=_sim_entity_ref,
                llm_profile=_cli_llm_profile(args),
            )
            sys.exit(_simulation_result_exit_code(result))

        # Check for benchmark mode (multi-model comparison)
        _sim_benchmark = str(sim_path).strip().lower() == "benchmark"
        if _sim_benchmark:
            from maxim.simulation.benchmark import BenchmarkRunner

            models_raw = getattr(args, "models", None)
            if not models_raw:
                print("  Error: --models is required for --sim benchmark")
                print("  Example: maxim --sim benchmark --models mistral-7b,qwen2.5-14b --campaign suite.yaml")
                sys.exit(1)

            models = [m.strip() for m in models_raw.split(",") if m.strip()]
            campaign = getattr(args, "campaign", None)
            if not campaign:
                print("  Error: --campaign is required for --sim benchmark")
                print(
                    "  Example: maxim --sim benchmark --models mistral-7b --campaign scenarios/benchmarks/cognitive_suite.yaml"
                )
                sys.exit(1)

            runner = BenchmarkRunner(
                models=models,
                suite_path=campaign,
                runs=getattr(args, "runs", 1) or 1,
                output_dir=getattr(args, "benchmark_output", None),
                baseline_path=getattr(args, "baseline", None),
                mode="benchmark",  # literal, like dm/research — the _resolve_mode default is dead post-normalize
                max_turns=50,
                response_timeout=60.0,
                debug=bool(_debug_raw),
            )

            report = runner.run()
            print(report.summary_table())

            # Save report
            report_dir = runner.save_report(report)
            print(f"\n  Report saved: {report_dir}\n")

            # Optional: generate comparative paper
            if getattr(args, "write_paper", False):
                _write_benchmark_paper(runner, report, report_dir)

            # Exit with 0 if all models passed, 1 if any failed
            sys.exit(report.exit_code())

        # Check for research mode (legacy alias — deprecated, use --research flag)
        _sim_research = _is_legacy_research
        if _sim_research:
            goal = getattr(args, "sim_goal", None) or "investigate the research question"
            _run_research_from_cli(args, goal, debug_raw=_debug_raw)  # exits

        # ── Auto-detect Roy curriculum YAMLs ──
        # A curriculum YAML has a top-level ``stages:`` list and chains
        # multiple sims together with substrate persistence. See
        # ``simulation/curriculum_runner.py``. Detected BEFORE the DM
        # path so curriculum + DM never collide on the same file.
        if _is_yaml:
            _yaml_path = Path(sim_path).resolve()
            if _yaml_path.exists():
                try:
                    import yaml as _yaml

                    with open(_yaml_path) as _yf:
                        _curr_raw = _yaml.safe_load(_yf)
                except Exception:
                    _curr_raw = None
                if (
                    isinstance(_curr_raw, dict)
                    and isinstance(_curr_raw.get("stages"), list)
                    and "campaign" not in _curr_raw  # disambiguate from DM
                ):
                    from maxim.simulation.curriculum_runner import run_curriculum

                    curriculum_result = run_curriculum(_yaml_path)
                    sys.exit(0 if curriculum_result.aborted_at is None else 1)

        # ── Auto-detect DM campaigns from YAML ──
        # If --sim points to a YAML with 'campaign:' + 'encounters:' keys, it's a DM campaign.
        # (--dm with a goal string runs in _run_goal_sim, above.)
        if _is_yaml:
            _maybe_run_dm_campaign(Path(sim_path).resolve(), args, debug=bool(_debug_raw), entity_ref=_sim_entity_ref)

        # Check for interactive mode
        if _is_interactive:
            scenario_files = []  # No files — interactive REPL handles everything
        else:
            sim_path = Path(sim_path).resolve()  # Resolve to absolute before CWD change
            if sim_path.is_dir():
                scenario_files = sorted(sim_path.glob("*.yaml")) + sorted(sim_path.glob("*.yml"))
            else:
                scenario_files = [sim_path]

        if not scenario_files and not _is_interactive:
            print(f"No scenario files found at {sim_path}")
            sys.exit(1)

        # Force agentic mode with supervised autonomy for simulation
        args.mode = "agentic"
        if not getattr(args, "autonomy", None) or args.autonomy == "planning":
            args.autonomy = "supervised"  # Let agent attempt actions; FearAgent + policy gate
        # Use a reasonable step limit so scenarios don't run forever
        if not getattr(args, "epochs", None):
            args.epochs = 200

        # Create a temporary sandbox directory within the workspace
        # All filesystem operations are confined here, destroyed after the run
        if not _is_interactive:
            # Single/batch scenario mode: set up sandbox and load scenario
            import tempfile

            sim_workspace = Path(getattr(args, "home_dir", "data")) / "sim_sandbox"
            sim_workspace.mkdir(parents=True, exist_ok=True)
            sim_tmpdir = Path(
                tempfile.mkdtemp(
                    prefix=f"sim_{time.strftime('%Y%m%d_%H%M%S')}_",
                    dir=str(sim_workspace),
                )
            )
            args._sim_original_cwd = os.getcwd()
            import atexit

            atexit.register(lambda cwd=args._sim_original_cwd: os.chdir(cwd))
            os.chdir(str(sim_tmpdir))
            _sim_debug = bool(getattr(args, "debug", False) or getattr(args, "sim_debug", False))
            if _sim_debug:
                print(f"  Simulation sandbox: {sim_tmpdir}")

            # (all_results / any_failed removed — unused; batch scenario
            # result aggregation is handled by ScenarioRunner directly)

            from maxim.simulation.sim_logger import enable_sim_logging

            sim_log_path = str(sim_workspace / f"sim_log_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
            enable_sim_logging(log_path=sim_log_path, debug=_sim_debug)

            # Display tier / interactive / show-channels are applied earlier
            # in the sim block so all sim subcommands share the same config.

            for scenario_file in scenario_files:
                if _sim_debug:
                    print(f"\nRunning scenario: {scenario_file.name}")
                    print(f"  Loading full agentic pipeline (autonomy={args.autonomy})...")

                source = ScenarioSource(scenario_file)
                sink = RecordingSink()

                args._sim_source = source
                args._sim_sink = sink
                args._sim_tmpdir = sim_tmpdir
                break  # Process one scenario, let the main loop handle it

        # Fall through to the main loop with mode="agentic"
        # The agentic block will detect args._sim_source and wire it in

    # Architecture audit if requested
    if _early_command_given(args, "audit_architecture"):
        from maxim.utils.audit import (
            BASELINE_PATH,
            BaselineFormatError,
            audit_architecture,
            compare_to_baseline,
            format_diff,
            load_baseline,
        )

        violations = audit_architecture()
        try:
            baseline = load_baseline()
        except FileNotFoundError:
            # No reviewed baseline shipped alongside this build: fall back to
            # the raw report (every finding is red) rather than pretending the
            # debt was reviewed.
            print(f"No architecture baseline at {BASELINE_PATH}; reporting every finding.")
            for v in violations:
                print(f"  {v.file}:{v.line} — {v.rule} (imports {v.imported_module}; scope={v.scope})")
            sys.exit(1 if violations else 0)
        except BaselineFormatError as exc:
            print(f"Architecture baseline is malformed: {exc}")
            sys.exit(1)
        diff = compare_to_baseline(violations, baseline)
        print(format_diff(diff))
        sys.exit(0 if diff.ok else 1)

    # If no meaningful action was specified, show quick-start guidance
    _route = _quick_start_route(args, raw_argv, sim_path=sim_path)
    if _route == "menu":
        return _bare_maxim_menu()
    if _route == "server":
        args.mode = "server"

    build_home(args.home_dir)
    mode = str(getattr(args, "mode", "active")).strip().lower()
    exit_code = 0  # what a supervisor reads (#1468): a crash 1, a Ctrl+C 130; typed errors go to main() (2)
    while True:
        run_id = time.strftime("%Y-%m-%d_%H%M%S")
        log_path = os.path.join(args.home_dir, "logs", f"reachy_log_{run_id}.log")

        configure_logging(args.verbosity, log_file=log_path, force=True)
        logger = logging.getLogger("maxim")

        maxim = None
        try:
            epochs_value = _normalize_epoch_value(getattr(args, "epochs", 0))
            epochs_label = "unlimited" if epochs_value <= 0 else str(epochs_value)
            logger.info(
                "Starting Maxim (robot=%s, home_dir=%s, timeout=%.1fs, epochs=%s, mode=%s, log=%s)",
                _robot_name_for_log(args),
                args.home_dir,
                float(args.timeout),
                epochs_label,
                mode,
                log_path,
            )

            # Check and log GPU status
            _check_gpu_status(logger)

            if mode == "agentic":
                if not _gpu_available():
                    _configure_cpu_fallback_model(logger, args.home_dir)

                from maxim.agents.autonomy import AutonomyLevel
                from maxim.environment import ReachyEnv
                from maxim.runtime import (
                    build_decision_engine,
                    build_evaluators,
                    build_memory,
                    build_state,
                    build_tool_registry,
                )
                from maxim.utils.structured_logging import configure_agentic_verbosity

                # Agentic console output is ON by default (unless --no-agentic-console).
                # Verbosity follows the global --log-level (alias --verbosity).
                agentic_verbosity = int(getattr(args, "verbosity", 1))
                agentic_console = not bool(getattr(args, "no_agentic_console", False))
                configure_agentic_verbosity(
                    verbosity=agentic_verbosity,
                    console_output=agentic_console,
                )
                logger.info(
                    "Agentic verbosity: %d (console=%s)",
                    agentic_verbosity,
                    agentic_console,
                )

                # Determine memory persistence path
                memory_path = getattr(args, "memory_path", None)
                if memory_path is None:
                    memory_path = os.path.join(args.home_dir, "memory", "memories.json")

                agentic_agent = _cli_agentic_agent(args, memory_path)

                # Set up ResponseOutput for LLM responses; spoken replies through local speakers, or a refusal (#1437)
                from pathlib import Path
                from maxim.utils.response_output import ResponseOutput, build_speech_output

                sandbox_path = Path(args.home_dir) / "sandbox"
                tts_engine, speaker_fn = build_speech_output(
                    requested=bool(getattr(args, "tts", False)),
                    model_name=getattr(args, "tts_model", None),
                    sink=None,
                    log=logger,
                )

                response_output = ResponseOutput(
                    sandbox_path=sandbox_path,
                    logger=logger,
                    tts_engine=tts_engine,
                    speaker_fn=speaker_fn,
                )

                # The launch cap on internet access (default: on unless --no-internet); the registry
                # builds the live policy getter from it (#822, #832).
                internet_enabled = not bool(getattr(args, "no_internet", False))

                gateway = _build_cli_comms(args, agentic_agent)  # --comms flag or MAXIM_COMMS_ENABLED env

                # ── Tool registry (CLI-specific: depends on response_output,
                # internet_policy, gateway, prompt_handler) ──
                _is_sim_mode = getattr(args, "sim", None) is not None

                _operational_mode = _registry_operational_mode(args, _is_sim_mode)
                _prompt_handler = _cli_prompt_handler()

                registry = build_tool_registry(
                    response_output=response_output,
                    internet_launch_enabled=internet_enabled,
                    gateway=gateway,
                    operational_mode=_operational_mode,
                    prompt_handler=_prompt_handler,
                    approval_exempt=False,  # the CLI's agent (a scenario sim's source is not stamped clean): #1944 D4b
                )

                # ── F2: Full agent construction via AgentFactory ──
                # Replaces ~100 lines of hand-rolled bio-stack + executor
                # + FearGatedExecutor construction. The factory composes
                # build_bio_stack + build_executor + fear gating into a
                # single create_full_agent call (Z1 per-instance Executor).
                from maxim.runtime.agent_factory import AgentFactory

                _mem_dir = str(Path(memory_path).parent) if memory_path else None
                _embodiment_ref = getattr(args, "embodiment", None) if not _is_sim_mode else None
                _component_registry = None
                if _embodiment_ref:
                    from maxim.embodiment.component_registry import ComponentRegistry

                    _component_registry = ComponentRegistry()

                _agent_config = _cli_agent_config(
                    mem_dir=_mem_dir, is_sim_mode=_is_sim_mode, embodiment_ref=_embodiment_ref
                )
                _factory = AgentFactory(
                    component_registry=_component_registry,
                    base_data_dir=_mem_dir,
                )

                from maxim.exceptions import ComponentNotFoundError

                try:
                    _cli_instance = _factory.create_full_agent(
                        _agent_config,
                        tool_registry=registry,
                    )
                except ComponentNotFoundError as _cnf:
                    print(f"error: --embodiment: {_cnf}", file=sys.stderr)
                    sys.exit(2)
                except ValueError as _ve:
                    print(f"error: --embodiment: {_ve}", file=sys.stderr)
                    sys.exit(2)

                # Extract components for the agent loop
                _cli_bio = _cli_instance.bio_stack
                _cli_memory_hub = _cli_instance.memory_hub
                _cli_hippocampus = _cli_instance.hippocampus
                _cli_nac = _cli_instance.nac
                _cli_pain_bus = _cli_instance.pain_bus
                _cli_embodiment = _cli_instance.embodiment
                executor = _cli_instance.executor
                _apply_operational_grant(executor, getattr(args, "operational_mode", None))

                if _cli_memory_hub is not None:
                    agentic_agent.wire_memory_hub(_cli_memory_hub)
                    logger.info("AgentFactory: bio-stack + executor wired (F2 migration)")

                if _cli_embodiment is not None:
                    logger.info(
                        "Embodiment loaded: %s (root entity=%r)",
                        _embodiment_ref,
                        _cli_embodiment.root.name,
                    )

                decision_engine = build_decision_engine()
                env = ReachyEnv(data_dir=args.home_dir)
                # In simulation mode, don't limit state steps (grace period handles termination)
                _state_max = 0 if getattr(args, "sim", None) is not None else epochs_value
                state = build_state(max_steps=_state_max)
                memory = build_memory()
                evaluators = build_evaluators()

                # Set up autonomy controller
                autonomy_level_str = str(getattr(args, "autonomy", "planning")).lower()
                initial_level = AutonomyLevel(autonomy_level_str)

                # Build allowed tools set based on internet policy (uses internet_enabled from above)
                allowed_tools = {
                    "read_file",
                    "write_file",  # Requires confirmation (see requires_confirmation below)
                    "focus_interests",
                    "track_target",
                    "maxim_command",
                    "mode_switch",
                    "speak",
                    "respond",
                    "list_directory",  # Allow directory listing
                    "glob",  # Pattern-based file search
                    "bash",  # Shell command execution (requires MAXIM_ALLOW_BASH=1)
                }

                # Add internet tools if enabled
                if internet_enabled:
                    allowed_tools.add("internet_search")
                    allowed_tools.add("http_fetch")

                # Add comms tools if gateway is available
                if gateway is not None:
                    allowed_tools.add("send_message")
                    allowed_tools.add("call_user")

                autonomy_controller = _cli_autonomy_controller(initial_level, allowed_tools, registry)  # #1729

                # Set timed autonomy if specified
                autonomy_duration = getattr(args, "autonomy_duration", None)
                if autonomy_duration and initial_level == AutonomyLevel.AUTONOMOUS:
                    autonomy_controller.set_level(
                        AutonomyLevel.AUTONOMOUS,
                        f"CLI: timed autonomy for {autonomy_duration}s",
                        duration_seconds=autonomy_duration,
                    )

                llm_worker = _cli_agentic_llm_worker(
                    agentic_agent, args, logger, embodiment_ref=_embodiment_ref, component_registry=_component_registry
                )

                # The EFFECTIVE state at launch (the cap AND the persisted toggle/policy), not the cap
                # alone (#832). A launch snapshot: the live per-turn read is #965 (agent_loop slices).
                from maxim.utils.internet_access import effective_internet_enabled

                state.data["internet_access"] = effective_internet_enabled(internet_enabled)
                state.data["autonomy_level"] = initial_level.value

                logger.info(
                    "Starting MaximAgent (memory_path=%s, embeddings=%s, reset=%s, autonomy=%s, internet=%s, comms=%s)",
                    memory_path,
                    bool(getattr(args, "enable_embeddings", False)),
                    bool(getattr(args, "reset", False)),
                    initial_level.value,
                    internet_enabled,
                    gateway is not None,
                )

                # Check for interactive simulation REPL — redirect to the
                # full generative sim with interactive mode ON.  This gives
                # the user raw terminal input, MaximDisplay, slash commands,
                # and /new goal continuations — the same stack as --sim "goal".
                if (
                    getattr(args, "sim", None) is not None
                    and str(getattr(args, "sim", "")).strip().lower() == "interactive"
                ):
                    _run_cli_interactive_sim(
                        args, agent=agentic_agent, llm_worker=llm_worker, entity_ref=_sim_entity_ref
                    )

                # The loop, through the one sanctioned caller (bootstrap.run_loop_stack, #1840), then a --sim
                # scenario's verdict: moved out of _main_impl (rule T).
                return _run_cli_agentic_loop(
                    args,
                    agent=agentic_agent,
                    environment=env,
                    state=state,
                    memory=memory,
                    decision_engine=decision_engine,
                    executor=executor,
                    autonomy_controller=autonomy_controller,
                    llm_worker=llm_worker,
                    hippocampus=_cli_hippocampus,
                    memory_hub=_cli_memory_hub,
                    pain_bus=_cli_pain_bus,
                    nac=_cli_nac,
                    bio=_cli_bio,
                    evaluators=evaluators,
                    max_steps=epochs_value,
                    run_id=run_id,
                    embodiment_ref=_embodiment_ref,
                )

            # ── Server mode: LLM server + proxy, no agent loop ──────────
            if mode == "server":
                return _run_server_mode(logger)

            maxim = _build_robot_runtime(args, mode=mode, epochs=epochs_value)

            if mode == "sleep":
                logger.info("Maxim sleeping (audio-only).")
                # Mark as already sleeping so no movement occurs on startup
                maxim.sleeping = True
                maxim.sleep(home_dir=args.home_dir, run_id=run_id)
            else:
                logger.info("✅ Maxim lives!")
                maxim.live(home_dir=args.home_dir, run_id=run_id)

        except KeyboardInterrupt:
            logger.warning("Interrupted by user (Ctrl+C).")
            exit_code = 130  # one code for one operator action, as main()'s handler gives (#1468)
            break
        except Exception as e:
            exit_code = _run_stopped_on(e, logger, verbosity=getattr(args, "verbosity", 0))
            break
        finally:
            _end_robot_run(maxim)

        next_mode = _after_run_mode_request(args, maxim, mode)
        if next_mode is None:
            break
        mode = next_mode

    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """The ``maxim`` entry point: the CLI's own SIGINT/SIGTERM handling around :func:`_main_guarded` (#1344).

    ``cli_signals.installed()`` covers every subcommand (owner decision 2026-11-02) and restores the caller's handlers
    after. A signal ends the process. The exit code is mapped inside it (``cli_signals.exit_code``): a sim exits 4 on a
    stop, whatever the body returned, raised as a ``sys.exit`` or refused with ``StopStillPending`` (it refused to start
    under this process's own stop); a non-sim mode keeps a real failure and otherwise exits 0.
    """
    from maxim.exceptions import ConfigurationError
    from maxim.runtime.config_loader import engage_offline_if_configured

    try:
        engage_offline_if_configured()  # first: before any subprocess or socket (#1315 item 10, §6 "Startup order")
    except ConfigurationError as e:  # an unreadable config.json may mean offline: refuse to start (V20)
        print(f"✗ {e}\n  Fix or remove the file, then retry.", file=sys.stderr)
        return 2
    from maxim import cli_signals
    from maxim.exceptions import StopStillPending
    from maxim.utils.cancellation import stop_noted

    try:
        with cli_signals.installed():
            try:
                code = _main_guarded(argv)
            except StopStillPending:
                if not stop_noted():
                    raise
                code = 0  # refused only because this process is stopping: a yield, not a failure of its own
            except SystemExit as stop:
                if not stop_noted():
                    raise
                code = stop.code if isinstance(stop.code, int) else (0 if stop.code is None else 1)
            return cli_signals.exit_code(code)
    except KeyboardInterrupt:  # landed outside the guarded body: while installing or uninstalling
        return cli_signals.EXIT_INTERRUPTED


def _cli_run_is_unattended() -> bool:
    """A CLI sim with interactive mode OFF: no human at a prompt (#1866 PR 1a). ON (a TTY, ``--interactive``, the
    menu) is attended, as is AUTO, which only a non-sim command leaves unresolved."""
    from maxim.simulation.sim_logger import InteractiveMode, get_interactive_mode

    return get_interactive_mode() is InteractiveMode.OFF


def _main_guarded(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint with top-level :class:`BackendError` surfacing.

    The router's typed exception hierarchy (``BackendOverloaded``,
    ``BackendAuthFailed``, ``BackendModelMissing``, ``BackendDown``, ...)
    each carries a class-level ``fix_hint`` describing how to remediate.
    Without this wrapper, BackendErrors that escape an inner ``try``
    surface as bare Python tracebacks — the actionable fix string was
    invisible to the user.

    On ``BackendError``: render via ``user_warn`` (display panel + JSONL
    + stderr) and exit 2; ``ConfigDirUnreadable`` (an unreadable config
    dir, #1403) the same way, with the traceback at DEBUG.  ``KeyboardInterrupt`` exits cleanly with 130
    (Ctrl-C convention) so the live display can flush.  Any other
    exception re-raises — we don't want to swallow bugs.
    """
    from maxim.exceptions import SECURITY_REFUSALS
    from maxim.models.download import download_decline_scope
    from maxim.simulation.sim_teardown import unattended_run

    try:
        # A sim run with interactive mode OFF (a harness's `maxim --sim --interactive false` under a subprocess
        # timeout, which SIGKILLs) has no human to stop a wedged AUT: its tail's join gets the unattended ceiling
        # (#1866 PR 1a). Read when each run's tail starts, after _main_impl resolved the mode.
        with download_decline_scope(armed=False), unattended_run(only_if=_cli_run_is_unattended):
            return _main_impl(argv)
    except KeyboardInterrupt:
        return 130
    except SECURITY_REFUSALS as refusal:
        # A security refusal (or an offline one, #1315 item 10a) is the operator's to act on: say why and exit 2, as server mode and the early leader
        # boot do (#1468 review, owner decision 2026-10-26).
        _fix = getattr(refusal, "fix_hint", None)
        print(f"\n  ✗ Refusing to run: {refusal}\n" + (f"    → {_fix}\n" if _fix else ""), file=sys.stderr)
        logging.getLogger("maxim").error("maxim refused: %s", refusal)
        return 2
    except Exception as e:
        from maxim.exceptions import (
            CONFIG_REFUSALS,
            CampaignUnloadable,
            CliOptionsRefused,
            ConfigDirUnreadable,
            LLMServerPortBusy,
        )

        if isinstance(e, CliOptionsRefused):  # options the selected run would drop, refused before it starts (#1680)
            from maxim.utils.logging import user_warn

            user_warn(f"{type(e).__name__}: {e}\n    → {e.fix_hint}", source="cli", event="cli_options_refused")
            return 2
        if isinstance(e, CampaignUnloadable):  # --research --campaign that cannot be scripted turns (#1621)
            from maxim.utils.logging import user_warn

            logging.getLogger(__name__).debug("research campaign unloadable", exc_info=True)
            user_warn(f"{e}\n    → {e.fix_hint}", source="research", event="campaign_unloadable")
            return 2
        if isinstance(e, CONFIG_REFUSALS):  # profiles.yml (#1315 step 0a) or llm.json routing (#1601), refused at start
            from maxim.utils.logging import user_warn

            logging.getLogger(__name__).debug("model config invalid", exc_info=True)
            fix = getattr(e, "fix_hint", "Run `maxim doctor` to check it.")  # every class defines both; untyped tuple
            event = getattr(e, "event", "model_config_invalid")
            user_warn(f"{type(e).__name__}: {e}\n    → {fix}", source="config", event=event)
            return 2
        if isinstance(e, LLMServerPortBusy):  # a port held by a server this process must not kill (#1344 PR 3a)
            from maxim.utils.logging import user_warn

            logging.getLogger(__name__).debug("LLM server port busy", exc_info=True)
            user_warn(f"{e}\n    → {e.fix_hint}", source="llm-server", event="llm_server_port_busy")
            return 2
        if isinstance(e, ConfigDirUnreadable):
            # Checked before importing models.language: an unreadable config dir fails that import too (#1403).
            from maxim.utils.logging import user_warn

            logging.getLogger(__name__).debug("unreadable config dir", exc_info=True)
            user_warn(f"{type(e).__name__}: {e}", source="config", event="config_dir_unreadable")
            return 2
        from maxim.utils.response_output import SpeechOutputUnavailable

        if isinstance(e, SpeechOutputUnavailable):  # --tts that cannot play, CLI or robot (#1437)
            from maxim.utils.logging import user_warn

            # The message already ends with its fix hint (SpeechOutputUnavailable.__init__).
            user_warn(f"{type(e).__name__}: {e}", source="tts", event="speech_output_unavailable")
            return 2
        try:
            from maxim.models.language.types import BackendError
        except Exception:
            raise e  # the original error, with the failed import as its context

        if isinstance(e, BackendError):
            from maxim.utils.logging import user_warn

            # `BackendError.fix_hint` is class-level static text per the
            # CLAUDE.md invariant — every subclass declares one.  Direct
            # attribute access (not getattr default) so a forgotten
            # subclass-level fix_hint surfaces as a loud AttributeError
            # instead of silently using a generic fallback string.
            user_warn(
                e.problem,  # str(e) already ends with the fix hint, which fix= prints on its own line (#1228)
                fix=e.fix_hint,
                source="backend",
                event="backend_error_uncaught",
                data={
                    "exc_type": type(e).__name__,
                    "status": getattr(e, "status", None),
                },
            )
            return 2
        raise


life = main


if __name__ == "__main__":
    raise SystemExit(main())
