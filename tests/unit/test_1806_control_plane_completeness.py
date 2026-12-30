"""D20 (#1806 PR 1d): every path Maxim builds under its data home is DENIED to the agent's file tools or is listed as
NOT CONTROL PLANE with a reason.

A new data-home file fails here until it is classified, so a trust anchor cannot be added without someone deciding
whether an agent may rewrite it (D14: an agent's file tools never write Maxim's own control-plane files). The sites
come from ``_data_home_sites.py`` (literal ``resolve_user_state``/``data_home() / ...`` joins, D23's local-variable
form, wrappers such as ``robots_yaml_data_home()``, and the embodied run's ``home_dir``); its docstring states the
residuals. Owner decisions: D20 (2026-12-04), D22 and D23 (2026-12-05).
"""

from __future__ import annotations

from pathlib import Path
from typing import get_args

import pytest

from maxim.runtime.role import Role
from maxim.tools import base

from ._data_home_sites import COMPUTED, data_home_sites

SRC = Path(__file__).resolve().parents[2] / "src" / "maxim"
ROLE = "{}"  # a role-scoped name's replacement field, expanded over runtime.role.Role

# Denied (tools/base.py::_CONTROL_PLANE_DATA_FILES), with a role field where the name is role-scoped.
DENIED: dict[str, str] = {
    "robots.yaml": "the robot registry: which robot (and pinned identity) a run may move",
    "robots.yaml.bak": "the registry's one-time backup (write_robots_config); restoring it is the same act",
    "util/device_state.json": "each pinned identity's last verified address, a connect candidate",
    "util/internet_access.json": "the operator's internet on/off (#1345)",
    "util/internet_policy.json": "the operator's frozen network rules (#832)",
    "util/hive_release_sequence.json": "the Oasis signer's anti-rollback counter",
    "util/cost_state.json": "the cloud spend the budget cap is enforced from on restart",
    "config/llm.json": "spend caps, cloud_enabled and each provider's base_url",
    "util/active_llm_model.txt": "D22: which LLM the next start loads (pre-role legacy name, migrated on start)",
    "util/active_llm_model.{}.txt": "D22: which LLM the next start loads, per role",
    "util/drained_nodes.{}.txt": "D22: which peers serve this node's calls, per role",
    "util/key_responses.json": "#1825: which Maxim call each keypress makes",
    "util/phrase_responses.json": "#1825: which Maxim call each heard phrase makes",
    "util/whisper.json": "#1825: what the microphone transcribes, and how",
    "util/advisory_cache.json": "#1295: the advisory list doctor and a run's start judge this install against",
}

# Deny-list entries no scanned site builds today, and why that is not drift.
DENIED_NOT_YET_BUILT: dict[str, str] = {}  # robots.yaml.bak's writer landed in #1806 PR 2-i

# Not control plane. Keyed by pattern, or by "<file>::<function>::<pattern>" when the pattern is computed.
NOT_CONTROL_PLANE: dict[str, str] = {
    "maxim/simulation/sim_aut_build.py::_restore_aut_from_session::<computed>/<computed>": (
        "a /new carry's prior session directory under sim_reports/ (read; #932)"
    ),
    "maxim/simulation/sim_aut_build.py::_restore_aut_from_session::<computed>/<computed>/aut_{}.json": (
        "a /new carry's AUT store files in its prior session (read; #932)"
    ),
    # directories: their control-plane files (if any) are denied by name above
    "config": "directory; config/llm.json inside it is denied by name",
    "util": "directory; its control-plane files are denied by name",
    "models": (
        "downloaded model weights. Residual, stated: overwriting the configured weights file would choose the model "
        "(D22's reason), but a file tool writes text and cannot practically produce a GGUF"
    ),
    "benchmarks": "benchmark outputs",
    "planning": "planning artefacts the agent itself writes",
    "provenance": "provenance traces (diagnostic output)",
    "sessions": "session records (output)",
    "sim_reports": "simulation reports (output)",
    "prompts": (
        "the last fallback for prompt templates (after the bundled data, the repo and the working directory): "
        "steers wording, not a capability, budget, network rule, routing or robot identity"
    ),
    "util/chat_templates/{}.json": (
        "#2071: a model file's own chat template with the system text moved into the user message. Like prompts, it "
        "steers wording. Rewritten from the model file just before each server start, so an edit does not last; "
        "residual, stated: an edit in the moment between that write and the server reading it"
    ),
    "campaigns": "console campaign definitions (operator content, served by the console)",
    "oasis": "Oasis working files; bundles are verified by signature, never trusted by location",
    "shared/outputs": "agent outputs, written by the agent by design",
    "roy": "Roy experiment logs (output)",
    "sim_sandbox": "the simulation's sandbox directory",
    "sandbox": "the embodied run's sandbox directory, written by the agent by design",
    "training": "embodied training data (output)",
    "matplotlib": "the matplotlib cache",
    "memory": "the agent's own memory directory (learned state, not a trust anchor)",
    "memory/hippocampus.json": "the agent's own memory (learned state)",
    "memory/memories.json": "the agent's own memory (learned state)",
    "memory/nac.json": "the agent's own reward state (learned state)",
    "models/motor_cortex.keras": "a learned motor model checkpoint (learned state; motion stays clamped downstream)",
    "components": "component registry entries (agent-authored components by design)",
    "component_index.npy": "a rebuildable embedding index",
    "last_runs.json": "a recent-runs list for the CLI menu (display only)",
    "internet/web_cache.json": "a web fetch cache (content, never policy)",
    "console/health.jsonl": "the console's health log (output)",
    # per-run outputs of the embodied run
    "logs/reachy_log_{}.log": "a per-run log",
    "videos/reachy_video_{}.mp4": "a per-run recording",
    "audio/reachy_audio_{}.wav": "a per-run recording",
    "transcript/reachy_transcript_{}.jsonl": "a per-run transcript",
    "cli/cli_input_{}.jsonl": "a per-run CLI input log",
    "vision/vision_events_{}.jsonl": "a per-run vision event log",
    "sim_sandbox/sim_agent_{}.jsonl": "a per-run simulation agent log",
    # learned and cached state under util/
    "util/adaptive_thresholds.json": "learned Default Network thresholds (learned state)",
    "util/energy.json": "the agent's energy model (learned state)",
    "util/escalation_learning.json": "learned escalation weights (learned state)",
    "util/fear_learning.json": "learned fear weights (learned state; reflexes stay clamped downstream)",
    "util/focus_learner.json": "learned focus weights (learned state)",
    "util/learned_bounds.json": "learned spatial bounds (learned state; the motion clamp is static, not learned)",
    "util/semantic_embeddings.npz": "a rebuildable embedding cache",
    "util/lane_decisions.jsonl": "the provenance decision log (output)",
    "util/last_probe_status.json": "D22: URL-keyed TTL health data, re-probed on expiry (kept writable)",
    "util/download.lock": "a download lock file",
    "util/download-tts-{}.lock": "a download lock file",
    "util/tier_pinned_at_upgrade": (
        "a one-shot migration marker; writing it only skips a profile pin whose absence is the documented default"
    ),
    # outside the data home: <passwd home>/.maxim/run/llm_server (utils/paths.py::llm_spawn_record_dir)
    "run/llm_server": (
        "LLM spawn records. Advisory: `maxim llm reap` kills only after an operator at a TTY types the exact pid, "
        "and only when the live process's start time and server module still match the record (llm_spawn_record.py)"
    ),
    # computed paths, keyed by file and function
    "maxim/runtime/agent_factory.py::AgentFactory.__init__::<computed>": "an agent's own run directory",
    "maxim/load.py::agent::<computed>/<computed>": "a saved agent or session directory (read for maxim.load)",
    "maxim/api.py::recall::<computed>/<computed>": "a saved agent or session directory (read for recall)",
    "maxim/utils/paths.py::agent_data::agents/<computed>": "an agent's home directory",
    "maxim/utils/paths.py::loop_state_dir::runtime_state/<computed>": "a loop run's state snapshot directory (#1264)",
    "maxim/utils/paths.py::resolve_user_state::<computed>": "the generic resolver; each caller's path is a site",
    "maxim/utils/paths.py::resolve_run_dir::<computed>/<computed>": "the lookup of a saved run directory (read)",
    "maxim/simulation/foundry.py::_get_foundry_dir::foundry/<computed>": "a foundry run directory",
    "maxim/simulation/foundry.py::_promote_to_user_components::components/<computed>": "a built component directory",
    "maxim/simulation/foundry.py::_promote_to_user_components::components/<computed>/{}.yaml": (
        "a built component file"
    ),
    "maxim/simulation/roy_runner.py::run_roy_iteration::roy/<computed>": "a Roy run directory (output)",
    "maxim/embodied_runtime/media_loop.py::MediaLoopMixin.live::audio/chunks/<computed>": "per-run audio chunks",
    "maxim/utils/data_management.py::build_home::<computed>": "creates the embodied run's output directories",
}


def _key(site) -> str:
    """A literal pattern stands for itself; a computed one is keyed by file AND function (review 1d-i A2), so a new
    computed join elsewhere in the same file is a new key and must be classified."""
    return f"{site.file}::{site.func}::{site.pattern}" if COMPUTED in site.pattern else site.pattern


def _expand(pattern: str) -> set[tuple[str, ...]]:
    names = [pattern.replace(ROLE, role) for role in get_args(Role)] if ROLE in pattern else [pattern]
    return {tuple(name.split("/")) for name in names}


@pytest.fixture(scope="module")
def sites():
    return data_home_sites(SRC)


def test_every_data_home_path_is_classified(sites) -> None:
    unclassified = sorted(
        {
            f"{s.pattern}  ({s.file}:{s.line})"
            for s in sites
            if _key(s) not in DENIED and _key(s) not in NOT_CONTROL_PLANE
        }
    )
    assert not unclassified, (
        "New data-home path(s): add each to tools/base.py::_CONTROL_PLANE_DATA_FILES and DENIED here if an agent "
        "rewriting it would change a capability, budget, network rule, routing or robot identity; else list it in "
        "NOT_CONTROL_PLANE with the reason:\n  " + "\n  ".join(unclassified)
    )


def test_no_path_is_classified_both_ways() -> None:
    assert not set(DENIED) & set(NOT_CONTROL_PLANE)


def test_the_deny_list_is_exactly_the_denied_table() -> None:
    expected = set().union(*(_expand(p) for p in DENIED))
    assert set(base._CONTROL_PLANE_DATA_FILES) == expected


def test_every_classification_still_names_a_built_path(sites) -> None:
    built = {_key(s) for s in sites}
    stale = sorted((set(DENIED) | set(NOT_CONTROL_PLANE)) - built - set(DENIED_NOT_YET_BUILT))
    assert not stale, f"classified but no longer built (remove, or the scanner lost a site): {stale}"


def test_every_reason_is_stated() -> None:
    assert all(reason.strip() for reason in (*DENIED.values(), *NOT_CONTROL_PLANE.values()))


def test_the_role_list_matches_runtime_role() -> None:
    assert base._ROLES == get_args(Role)


@pytest.mark.parametrize(
    "rel",
    ["util/active_llm_model.txt", "util/active_llm_model.peer.txt", "util/drained_nodes.leader.txt"],
)
def test_d22_files_are_refused_to_the_file_tools(tmp_path, monkeypatch, rel: str) -> None:
    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    target = tmp_path / rel
    assert base.control_plane_write_refusal(str(target)) is not None


def test_a_learned_state_file_stays_writable(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    assert base.control_plane_write_refusal(str(tmp_path / "util" / "fear_learning.json")) is None


# ─── the scanner itself (D23 and the wrappers): a deletion probe for each rule ───


def _scan(tmp_path, source: str) -> set[str]:
    pkg = tmp_path / "maxim"
    pkg.mkdir()
    (pkg / "m.py").write_text(source)
    return {s.pattern for s in data_home_sites(pkg)}


def test_scanner_follows_a_local_bound_to_the_data_home(tmp_path) -> None:
    src = "def f():\n    root = data_home()\n    util = root / 'util'\n    return util / 'x.json'\n"
    assert "util/x.json" in _scan(tmp_path, src)


def test_scanner_follows_a_wrapper_and_a_module_constant(tmp_path) -> None:
    src = (
        "NAME = 'thing.yaml'\n"
        "def home():\n    try:\n        h = data_home()\n    except OSError:\n        raise\n    return h\n"
        "def g():\n    return home() / NAME\n"
    )
    assert "thing.yaml" in _scan(tmp_path, src)


def test_scanner_reads_home_dir_and_os_path_join(tmp_path) -> None:
    src = "import os\nclass C:\n    def f(self):\n        return os.path.join(self.home_dir, 'logs', f'r_{1}.log')\n"
    assert "logs/r_{}.log" in _scan(tmp_path, src)


def test_scanner_reads_resolve_user_state_with_an_fstring(tmp_path) -> None:
    src = "def f(role):\n    return resolve_user_state(f'util/x.{role}.txt')\n"
    assert "util/x.{}.txt" in _scan(tmp_path, src)


def test_scanner_follows_an_annotated_binding_and_joinpath(tmp_path) -> None:
    src = "def f():\n    root: Path = data_home()\n    return root.joinpath('util', 'y.json')\n"
    assert "util/y.json" in _scan(tmp_path, src)


def test_scanner_reads_a_home_dot_maxim_root(tmp_path) -> None:
    src = "def f(pw_dir):\n    return Path(pw_dir) / '.maxim' / 'run' / 'srv'\n"
    assert "run/srv" in _scan(tmp_path, src)


def test_a_computed_site_is_keyed_by_its_function(tmp_path) -> None:
    pkg = tmp_path / "maxim"
    pkg.mkdir()
    (pkg / "m.py").write_text("def a(x):\n    return data_home() / x\ndef b(y):\n    return data_home() / y\n")
    from ._data_home_sites import data_home_sites as scan

    from .test_1806_control_plane_completeness import _key as key

    assert {key(s) for s in scan(pkg)} == {"maxim/m.py::a::<computed>", "maxim/m.py::b::<computed>"}


def test_same_named_methods_in_two_classes_are_two_keys(tmp_path) -> None:
    pkg = tmp_path / "maxim"
    pkg.mkdir()
    src = "class A:\n    def __init__(self, x):\n        data_home() / x\nclass B:\n    def __init__(self, y):\n        data_home() / y\n"
    (pkg / "m.py").write_text(src)
    from ._data_home_sites import data_home_sites as scan

    assert {_key(s) for s in scan(pkg)} == {"maxim/m.py::A.__init__::<computed>", "maxim/m.py::B.__init__::<computed>"}
