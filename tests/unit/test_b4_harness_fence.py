"""B4 harness half and row fence (docs/plans/b4_harness_fence_approach.md).

Covers the launch module (isolated env, the spec read from the launch kwargs, the timeout sequence and the halt
reasons), the resume copy, and the row fence. For the fence: a synthetic passing B row, then one deletion probe per
check, each of which must make the row fail.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests._child_env import isolation_env

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name: str):
    private = f"_b4_test_{name}"  # a private name: never replace the scripts' own sys.modules entries
    spec = importlib.util.spec_from_file_location(private, _SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[private] = module
    spec.loader.exec_module(module)
    return module


L = _load("_b4_launch")
F = _load("_b4_fence")


@pytest.fixture(scope="module")
def harness():
    return _load("benchmark_cross_session")


# ─── launch ──────────────────────────────────────────────────────────────


def _rows(tmp_path: Path) -> Any:
    pins = tmp_path / "pins"
    pins.mkdir()
    (pins / "config.json").write_text('{"llm": {}}')
    (pins / "profiles.yml").write_text("profiles: {}\n")
    data_home = tmp_path / "work" / "t1_A"
    data_home.mkdir(parents=True)
    return L.prepare_row(tmp_path / "work" / "t1_A_launch", data_home=data_home, pinned_config_dir=pins)


OPERATOR_ENV = {
    "PATH": "/usr/bin",
    "LANG": "C.UTF-8",
    "LC_ALL": "C",
    "PYTHONPATH": "/repo/src",
    "HF_HOME": "/cache/hf",
    "SSH_CONNECTION": "1.2.3.4 22",
    "PWD": "/somewhere",
    "TMUX_PANE": "%1",
    "ANTHROPIC_API_KEY": "secret",
    "MAXIM_LLM_SPAWN_RECORD_DIR": "/elsewhere",
}


def test_hermetic_env_keeps_only_the_allowlist_and_the_overrides(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    env = L.hermetic_env(OPERATOR_ENV, rows, run_id="run-1", supervisor_kill_s=60, arm_env={"X_ARM": "1"})
    assert set(env) == {
        "PATH",
        "LANG",
        "LC_ALL",
        "PYTHONPATH",
        "HF_HOME",
        "MAXIM_ROLE",
        "HF_HUB_OFFLINE",
        "MAXIM_DISABLE_IMAGINATION",
        "HOME",
        "XDG_CONFIG_HOME",
        "MAXIM_DATA_HOME",
        "MAXIM_HARNESS_RUN_ID",
        "MAXIM_SUPERVISOR_KILL_S",
        "X_ARM",
    }
    assert env["HOME"] == str(rows.home) and env["XDG_CONFIG_HOME"] == str(rows.xdg)
    assert env["MAXIM_ROLE"] == "solo" and env["HF_HUB_OFFLINE"] == "1"
    assert env["MAXIM_DISABLE_IMAGINATION"] == "1"  # every B4 arm runs with imagination off (prereq 6)


def test_the_pinned_config_n_ctx_reaches_the_child(tmp_path: Path) -> None:
    """Wire-lens BLOCKING guard: under the hermetic env the pinned config.json's llm.n_ctx and llm.profile reach
    the env the server spawns from. MAXIM_DISABLE_PEER_CONFIG would skip that copy, so it must stay out."""
    assert "MAXIM_DISABLE_PEER_CONFIG" not in L.PINNED_OVERRIDES
    pins = tmp_path / "pins"
    pins.mkdir()
    (pins / "config.json").write_text('{"llm": {"n_ctx": 12345, "profile": "pinned-profile"}}')
    (pins / "profiles.yml").write_text("profiles: {}\n")
    data_home = tmp_path / "dh"
    data_home.mkdir()
    rows = L.prepare_row(tmp_path / "dh_launch", data_home=data_home, pinned_config_dir=pins)
    src = str(Path(__file__).resolve().parents[2] / "src")
    environ = {"PATH": os.environ.get("PATH", ""), "HF_HOME": str(tmp_path / "hf"), "PYTHONPATH": src}
    # The hermetic env drops the suite's isolation vars by design; the test child takes them back so it never reads
    # the host's cloudflared config or LLM spawn records.
    env = {**L.hermetic_env(environ, rows, run_id="r", supervisor_kill_s=60, arm_env={}), **isolation_env()}
    code = (
        "import os, json; from maxim.runtime import lane_backends as lb; lb._apply_lane_config_to_env(None); "
        "print(json.dumps([os.environ.get('MAXIM_LLM_N_CTX'), os.environ.get('MAXIM_LLM_PROFILE')]))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, cwd=rows.cwd, capture_output=True, text=True, timeout=120
    )
    assert json.loads(out.stdout.strip().splitlines()[-1]) == ["12345", "pinned-profile"], out.stderr[-500:]


def test_hermetic_env_refuses_without_hf_home(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    env = {k: v for k, v in OPERATOR_ENV.items() if k != "HF_HOME"}
    with pytest.raises(L.LaunchRefused, match="HF_HOME"):
        L.hermetic_env(env, rows, run_id="r", supervisor_kill_s=60, arm_env={})


@pytest.mark.parametrize("k", [0, 3])
def test_hermetic_env_refuses_a_kill_budget_cli_signals_ignores(tmp_path: Path, k: int) -> None:
    with pytest.raises(L.LaunchRefused, match="MAXIM_SUPERVISOR_KILL_S"):
        L.hermetic_env(OPERATOR_ENV, _rows(tmp_path), run_id="r", supervisor_kill_s=k, arm_env={})


@pytest.mark.parametrize("name", ["HOME", "MAXIM_ROLE", "MAXIM_SUPERVISOR_KILL_S", "HF_HUB_OFFLINE"])
def test_an_arm_may_not_set_a_harness_owned_variable(tmp_path: Path, name: str) -> None:
    with pytest.raises(L.LaunchRefused, match="harness-owned"):
        L.hermetic_env(OPERATOR_ENV, _rows(tmp_path), run_id="r", supervisor_kill_s=60, arm_env={name: "x"})


def test_prepare_row_copies_only_the_pinned_config_and_refuses_reuse(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    assert sorted(p.name for p in rows.config_dir.iterdir()) == ["config.json", "profiles.yml"]
    assert list(rows.cwd.iterdir()) == []
    with pytest.raises(L.LaunchRefused, match="already exists"):
        L.prepare_row(rows.root, data_home=rows.data_home, pinned_config_dir=tmp_path / "pins")


def test_prepare_row_refuses_a_missing_pinned_file(tmp_path: Path) -> None:
    (tmp_path / "pins").mkdir()
    (tmp_path / "pins" / "config.json").write_text("{}")
    with pytest.raises(L.LaunchRefused, match="profiles.yml"):
        L.prepare_row(tmp_path / "row", data_home=tmp_path / "dh", pinned_config_dir=tmp_path / "pins")


def test_the_spec_is_read_from_the_kwargs_the_child_gets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _rows(tmp_path)
    env = L.hermetic_env(OPERATOR_ENV, rows, run_id="run-1", supervisor_kill_s=60, arm_env={})
    kwargs = L.launch_kwargs(env, rows.cwd)
    cmd = ["maxim", "--sim", "warm the infant", "--resume-sim", "20261212_010101"]
    spec, local = L.launch_spec(
        cmd,
        kwargs,
        rows,
        workdir=tmp_path / "work",
        slots={"goal": "warm the infant", "resume_session": "20261212_010101"},
        interpreter=sys.executable,
    )
    assert spec["argv"] == ["maxim", "--sim", "{goal}", "--resume-sim", "{resume_session}"]
    assert spec["stdin"] == "DEVNULL"
    assert spec["cwd"] == "t1_A_launch/cwd"
    assert spec["env"] == {k: hashlib.sha256(v.encode()).hexdigest() for k, v in env.items()}
    assert spec["per_row"]["HOME"] == "t1_A_launch/home"
    assert spec["per_row"]["MAXIM_HARNESS_RUN_ID"] == "run-1"
    assert set(spec["config_files"]) == {"config.json", "profiles.yml"} and None not in spec["config_files"].values()
    # Values naming a user or machine path stay out of the row.
    assert "/repo/src" not in json.dumps(spec) and "/cache/hf" not in json.dumps(spec)
    assert local["env_values"]["PYTHONPATH"] == "/repo/src"
    assert spec["interpreter_sha256"] and local["interpreter"] == sys.executable

    seen: dict[str, Any] = {}

    class _Popen:
        def __init__(self, argv: list[str], **kw: Any) -> None:
            seen.update(kw)
            self.returncode = 0

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            return "", ""

    monkeypatch.setattr(L.subprocess, "Popen", _Popen)
    L.run_child(cmd, kwargs, timeout_s=5, grace_s=5)
    assert seen["env"] == env and seen["cwd"] == str(rows.cwd) and seen["stdin"] is subprocess.DEVNULL


def test_argv_slots_are_templated_by_position(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    kwargs = {"env": {}, "cwd": str(rows.cwd), "stdin": subprocess.DEVNULL}
    cmd = ["maxim", "--sim", "false", "--interactive", "false"]
    spec, _ = L.launch_spec(cmd, kwargs, rows, workdir=tmp_path / "work", slots={"goal": "false"})
    assert spec["argv"] == ["maxim", "--sim", "{goal}", "--interactive", "false"]


def test_a_path_outside_the_workdir_is_never_recorded_raw(tmp_path: Path) -> None:
    assert L._rel("/Users/someone/x", tmp_path).startswith("outside:")


def test_a_spec_cannot_claim_devnull_for_a_stdin_it_did_not_pass(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    kwargs = {"env": {}, "cwd": str(rows.cwd), "stdin": None}
    spec, _ = L.launch_spec(["maxim"], kwargs, rows, workdir=tmp_path / "work", slots={})
    assert spec["stdin"] != "DEVNULL"


def test_timeout_interrupts_first_and_lets_the_child_unwind(tmp_path: Path) -> None:
    marker = tmp_path / "atexit_ran"
    code = f"import atexit, time; atexit.register(lambda: open({str(marker)!r}, 'w').close()); time.sleep(60)"
    out = L.run_child(
        [sys.executable, "-c", code], {"env": dict(os.environ), "stdin": subprocess.DEVNULL}, timeout_s=1, grace_s=20
    )
    assert out.timed_out and not out.escalated_to_kill
    assert marker.exists(), "SIGINT must let atexit run, which is how the spawner reaps its server"


def test_timeout_escalates_only_after_the_grace(tmp_path: Path) -> None:
    code = "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); print('up', flush=True); time.sleep(60)"
    out = L.run_child(
        [sys.executable, "-c", code], {"env": dict(os.environ), "stdin": subprocess.DEVNULL}, timeout_s=3, grace_s=1
    )
    assert out.timed_out and out.escalated_to_kill


def test_grace_covers_the_supervisor_watchdog() -> None:
    assert L.grace_for(60) == 70
    assert L.grace_for(L.MIN_SUPERVISOR_KILL_S) > L.MIN_SUPERVISOR_KILL_S + 1


CLEAN_STATE = {"record_dir": "/x", "alive": 0, "mismatched": 0, "untrusted": False, "port_bound": False, "pids": {}}


@pytest.mark.parametrize(
    ("change", "expect_pids", "fragment"),
    [
        ({"record_dir": None}, False, "no spawn-record dir"),
        ({"untrusted": True}, False, "not trusted"),
        ({"untrusted": None}, False, "not trusted"),
        ({"alive": 1}, False, "not dead"),
        ({"mismatched": 1}, False, "not dead"),
        ({"port_bound": True}, False, "port still bound"),
        ({"port_bound": None}, False, "port still bound"),
        ({}, True, "named no server pid"),
        ({"pids": {"41": "alive"}}, True, "is alive"),
        ({"pids": {"41": "unknown"}}, True, "is unknown"),
    ],
)
def test_server_halt_reasons(change: dict[str, Any], expect_pids: bool, fragment: str) -> None:
    reasons = L.server_halt_reasons({**CLEAN_STATE, **change}, expect_pids=expect_pids)
    assert any(fragment in r for r in reasons), reasons


def test_a_clean_server_state_does_not_halt() -> None:
    assert L.server_halt_reasons(CLEAN_STATE, expect_pids=False) == []
    assert L.server_halt_reasons({**CLEAN_STATE, "pids": {"41": "gone"}}, expect_pids=True) == []


def _report_with_endpoints(endpoints: Any) -> dict[str, Any]:
    return {"provenance": {"run_evidence": {"channels": {"llm_endpoints": endpoints}}}}


def test_server_pids_from_report() -> None:
    ep = {"spawned_by_run": True, "pid": 41, "pid_start_time": "123", "pid_boot_id": "b"}
    assert L.server_pids_from_report(_report_with_endpoints([ep])) == [(41, "123", "b")]
    assert L.server_pids_from_report(None) is None
    assert L.server_pids_from_report(_report_with_endpoints(None)) is None
    assert L.server_pids_from_report(_report_with_endpoints([{**ep, "pid": None}])) is None
    assert L.server_pids_from_report(_report_with_endpoints([{**ep, "pid_start_time": None}])) is None
    assert L.server_pids_from_report(_report_with_endpoints([{**ep, "spawned_by_run": False}])) is None
    assert L.server_pids_from_report(_report_with_endpoints([{**ep, "pid": True}])) is None


def test_an_unanswered_probe_halts_the_block() -> None:
    with pytest.raises(L.BlockHalt, match="exited 1"):
        L.probe_in_child(sys.executable, {"env": dict(os.environ), "stdin": subprocess.DEVNULL}, "raise SystemExit(1)")
    with pytest.raises(L.BlockHalt, match="no JSON"):
        L.probe_in_child(sys.executable, {"env": dict(os.environ), "stdin": subprocess.DEVNULL}, "print('hello')")
    assert L.probe_in_child(
        sys.executable, {"env": dict(os.environ), "stdin": subprocess.DEVNULL}, "print('{\"a\": 1}')"
    ) == {"a": 1}


def test_the_encoder_preflight_needs_a_pinned_component_index_model() -> None:
    assert L.encoder_preflight(sys.executable, {}, component_index=[]) == [
        "no pinned component_index model to preflight"
    ]


# ─── resume copy ─────────────────────────────────────────────────────────


def test_copy_home_for_resume_is_a_full_copy(tmp_path: Path, harness: Any) -> None:
    src = tmp_path / "A"
    (src / "util").mkdir(parents=True)
    (src / "util" / "download.lock").write_text("")
    (src / "config.json.lock").write_text("")
    (src / "sim_reports" / "s1").mkdir(parents=True)
    (src / "sim_reports" / "s1" / "report.json").write_text("{}")
    (src / "models").symlink_to(tmp_path)
    dst = tmp_path / "B"
    (dst).mkdir()
    (dst / "stale").write_text("from an earlier attempt")
    digest = harness.copy_home_for_resume(src, dst, digest=True)
    assert digest is None or isinstance(digest, str)
    assert (dst / "util" / "download.lock").exists() and (dst / "config.json.lock").exists()
    assert (dst / "sim_reports" / "s1" / "report.json").exists()
    assert (dst / "models").is_symlink()
    assert not (dst / "stale").exists()


_STORE_DIGEST_LANDED = (_SCRIPTS / "_store_digest.py").is_file()


@pytest.mark.xfail(not _STORE_DIGEST_LANDED, reason="#1944 PR B ships scripts/_store_digest.py", strict=True)
def test_the_copy_digest_equals_the_source_digest_across_a_released_lock(tmp_path: Path, harness: Any) -> None:
    src = tmp_path / "A"
    (src / "util").mkdir(parents=True)
    (src / "util" / "download.lock").write_text("")
    (src / "memory.json").write_text('{"m": 1}')
    digest = harness.copy_home_for_resume(src, tmp_path / "B", digest=True)
    assert digest is not None and digest == harness._stores_digest(src)


def test_a_plain_run_never_walks_the_copy(tmp_path: Path, harness: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "A"
    src.mkdir()
    (src / "memory.json").write_text("{}")

    def _boom(root: Path) -> str:
        raise AssertionError("a non-B4 copy must not take the stores digest")

    monkeypatch.setattr(harness, "_stores_digest", _boom)
    assert harness.copy_home_for_resume(src, tmp_path / "B", digest=False) is None
    assert (tmp_path / "B" / "memory.json").exists()


def test_a_digest_oserror_halts_the_block(tmp_path: Path, harness: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """#1944's digest raises OSError for a link resolving outside the home; a B4 row halts, it never runs unbound."""
    src = tmp_path / "A"
    src.mkdir()

    def _refuse(root: Path) -> str:
        raise OSError(f"{root}/outbound_link resolves outside the root")

    monkeypatch.setattr(harness, "_stores_digest", _refuse)
    with pytest.raises(harness._b4_launch.BlockHalt, match="digesting the resumed home"):
        harness.copy_home_for_resume(src, tmp_path / "B", digest=True)


def test_a_failed_b4_copy_halts_and_a_plain_one_raises(tmp_path: Path, harness: Any) -> None:
    missing = tmp_path / "no_such_prior"
    with pytest.raises(harness._b4_launch.BlockHalt):
        harness.copy_home_for_resume(missing, tmp_path / "B", digest=True)
    with pytest.raises(OSError):
        harness.copy_home_for_resume(missing, tmp_path / "C", digest=False)


def test_no_try_stands_between_a_resume_copy_and_main(harness: Any) -> None:
    """A copy halt must reach main()'s BlockHalt handler (exit 6): no try in run_benchmark may wrap a copy site,
    or the halt would become a failed row or a traceback."""
    import ast

    tree = ast.parse((_SCRIPTS / "benchmark_cross_session.py").read_text())
    run = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "run_benchmark")
    wrapped = [
        call
        for node in ast.walk(run)
        if isinstance(node, ast.Try)
        for stmt in node.body
        for call in ast.walk(stmt)
        if isinstance(call, ast.Call) and getattr(call.func, "id", None) == "copy_home_for_resume"
    ]
    sites = [
        n for n in ast.walk(run) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "copy_home_for_resume"
    ]
    assert len(sites) == 2 and not wrapped


def test_the_halt_message_names_no_reap_unless_a_server_halted() -> None:
    source = (_SCRIPTS / "benchmark_cross_session.py").read_text()
    handler = source.split("except _b4_launch.BlockHalt as exc:")[1].split("return 6")[0]
    assert "reap`" not in handler and "killed nothing" not in handler  # the pipe-drain halt fires after a kill
    drain = (_SCRIPTS / "_b4_launch.py").read_text().split("def run_child")[1].split("\ndef ")[0]
    assert "maxim llm reap" in drain, "the pipe-drain halt names what to look for"
    server = source.split("def _halt_if_server")[1].split("def ")[0]
    assert "maxim llm reap" in server


def test_both_resume_sites_use_the_one_copy_function(harness: Any) -> None:
    source = (_SCRIPTS / "benchmark_cross_session.py").read_text()
    # The definition, June's B and C sites, and the B4 attempt runner's one site for every resumed arm (prereq 6).
    assert source.count("copy_home_for_resume(") == 4
    assert source.count("digest=False)") == 2  # June never digests: B4 leaves the June loop for its own runner
    runner = source.split("def _run_b4_attempt")[1].split("\ndef ")[0]
    assert "copy_home_for_resume(prior.data_home, home, digest=True)" in runner  # B4 always digests
    assert "shutil.copytree(" in source.split("def copy_home_for_resume")[1].split("def ")[0]
    assert source.count("shutil.copytree(") == 1
    assert "ignore_patterns" not in source


# ─── fence ───────────────────────────────────────────────────────────────


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


GOAL = "cradle infant near the fire pit"
PRIOR_GOAL = "cradle infant plays with the puzzle door"
SEED_BASE = 41
SEED = SEED_BASE + 1  # trial 1's seed (OB19)
# Real hex64 hashes: the fence refuses an unhashed (open) entry (ea, B4b review).
K1, K2, K3, K4, K9, L1 = (hashlib.sha256(name.encode()).hexdigest() for name in ("k1", "k2", "k3", "k4", "k9", "l1"))
COMMIT = "c" * 40
REV = "e8c3b32edf5434bc2275fc9bab85f82640a19130"  # a real snapshot commit shape (prereq 4, S5)
PER_ROW = ("HOME", "XDG_CONFIG_HOME", "MAXIM_DATA_HOME", "MAXIM_HARNESS_RUN_ID")
PINS: dict[str, Any] = {
    "argv_template_by_arm": {
        "A": ["maxim", "--sim", "{goal}", "--seed", "{seed}"],
        "B": ["maxim", "--sim", "{goal}", "--seed", "{seed}", "--resume-sim", "{resume_session}"],
    },
    "goal_sha256_by_scenario": {"fire_pit": _sha(GOAL)},
    "passthrough_env": {"PATH": _sha("/usr/bin")},
    "fixed_env_sha256": {"MAXIM_ROLE": _sha("solo"), "MAXIM_DISABLE_IMAGINATION": _sha("1")},
    "seed_base": SEED_BASE,
    "arm_env_sha256": {},
    "per_row_vars": list(PER_ROW),
    "config_files": {"config.json": "c1", "profiles.yml": "p1"},
    "llm_config": {"path": "/srv/checkout/data/util/llm.json", "sha256": L1},
    "config_env_files": {},
    "components_allowed_by_scenario": {
        "fire_pit": [
            {"path": "components/bodies/infant_humanoid.yaml", "root": "bundled", "sha256": K1},
            {"path": "components/items/cradle_fire_pit.yaml", "root": "bundled", "sha256": K2},
            {"path": "reflexes/humanoid.yaml", "root": "bundled", "sha256": K3},
            {"path": "components/items/cradle_blanket.yaml", "root": "bundled", "sha256": K4},
        ]
    },
    "components_allowed_fire_free": [
        {"path": "components/bodies/infant_humanoid.yaml", "root": "bundled", "sha256": K1},
        {"path": "reflexes/humanoid.yaml", "root": "bundled", "sha256": K3},
    ],
    "components_required_always": [{"path": "reflexes/humanoid.yaml", "root": "bundled", "sha256": K3}],
    "components_required_by_scenario": {
        "fire_pit": [{"path": "components/items/cradle_fire_pit.yaml", "root": "bundled", "sha256": K2}]
    },
    # (class, registry) pairs (ea, #1944 B4c): the narrator pair is what lets a narrator-registry Say pass.
    "tools_by_arm": {
        arm: [["maxim.tools.speech::Say", "aut"], ["maxim.tools.speech::Say", "narrator"]] for arm in ("A", "B")
    },
    "semantic_components_by_arm": {
        arm: {
            "component_index": {"model_name": "sentence-transformers/all-mpnet-base-v2", "model_revision": REV},
            "ec_similarity": {"mode": "none"},
        }
        for arm in F.MAXIM_ARMS
    },
    "aut_turn": {"timeout_s": 600, "settle_s": 3.0, "runner": "generative"},
    "served_identity": {"file_sha256": "f1", "n_ctx": 8192},
    "binary_sha256": "bin1",
    "interpreter_sha256": "py1",
    "server_port": 8100,
    "tools_without_backend": ["maxim.tools.speech::Say"],
    "commit": COMMIT,
    "fire_id": "b4_fire-1",
    "arms": ["A", "B"],
    "ledger_root": "d" * 40,
    "phase": "confirmatory",
}


def _semantic(session: str) -> dict[str, Any]:
    """The prereq-4 semantic stamps the shipped AUT seals (approach note §1): its index and its EC, nothing else."""
    common = {"session_id": session, "adopted": False, "using_fallback": False, "fallback_calls": 0}
    return {
        "component_index": {
            **common,
            "model_name": "sentence-transformers/all-mpnet-base-v2",
            "model_revision": REV,
        },
        "ec_similarity": {**common, "mode": "none"},
    }


AUT_TURN = {
    "turns": 3,
    "ended_by_counts": {"settled": 3},
    "orphan_actions": 0,
    "timeout_s_used": [600],
    "settle_s_used": [3.0],
    "wait_for_park": [True],
    "timeout_source": ["config"],
    "runner": ["generative"],
    "actions_per_turn": [1, 2, 1],
}


def _p(data: dict[str, Any]) -> Any:
    """Pins as load_pins returns them: the hash is of the exact bytes the analyzer test writes."""
    return F.Pins(data=data, sha256=_sha(json.dumps(data)))


PIN = _p(PINS)


def _run_evidence(origin: str, *, inherited: Any = None, boot: str = "d0", end: str = "d1") -> dict[str, Any]:
    return {
        "sealed": True,
        "clean_sim": True,
        "unverified_requests": 0,
        "tag_coverage": "A+B",
        "external_tool_results": 0,
        "operator_injections": 0,
        "aut_state_origin": origin,
        "inherited_from": inherited,
        "boot_stores_sha256": boot,
        "end_stores_sha256": end,
        "channels": {
            "stdin": "devnull",
            "entry": "cli_sim",
            "registered_tools": 0,
            "prompt_handler": "builtin",
            "comms": 0,
            "prefetch": 0,
            "argv": {"goal_sha256": _sha(GOAL), "sim_script": None},
            "tools": [
                {"class": "maxim.tools.speech::Say", "registry": "aut", "backend_kind": None, "effects": ["COMMS"]}
            ],
            "components": [
                {"path": "components/bodies/infant_humanoid.yaml", "root": "bundled", "sha256": K1},
                {"path": "components/items/cradle_fire_pit.yaml", "root": "bundled", "sha256": K2},
                {"path": "reflexes/humanoid.yaml", "root": "bundled", "sha256": K3},
            ],
            "config": {"files": {}, "llm_config": [{"path": "/srv/checkout/data/util/llm.json", "sha256": L1}]},
            "prompts_dir": {"kind": "bundled", "path": "x"},
            "llm_endpoints": [
                {
                    "serial": 1,
                    "lane": "lane-large",
                    "backend_kind": "peer",
                    "endpoint": "http://127.0.0.1:8100",
                    "identity_source": "local_file",
                    "spawned_by_run": True,
                    "pid": 41,
                    "pid_start_time": "9",
                    "pid_boot_id": "b",
                }
            ],
            "cloud_allowed": {"llm": False, "aut": False},
        },
    }


def _row(arm: str, session: str, run_id: str, re: dict[str, Any], *, resume: str | None = None) -> dict[str, Any]:
    root = f"t1_fire_pit_{arm}_launch"
    slots = {"goal": GOAL, "seed": str(SEED), **({"resume_session": resume} if resume else {})}
    return {
        "record_kind": "harness_row",
        "status": "ok",
        "mock": False,
        "experiment": F.B4_EXPERIMENT_ID,
        "arm": arm,
        "scenario": "fire_pit",
        "trial_pair_id": 1,
        "seed": SEED,
        "duration_s": 10.0,
        "session_id": session,
        "sims": [
            {
                "ts": 1000.0 + 100 * (arm in F.PRIOR_ARM),
                "global_seed": SEED,
                "harness_run_id": run_id,
                "executed_git_hash": COMMIT,
                "end_executed_git_hash": COMMIT,
                "working_tree_dirty_src_scripts": False,
                "code_changed_during_run": False,
                "resume": {"resume_loaded": True} if resume else None,
                "run_evidence": re,
                "provenance_schema": F.MIN_PROVENANCE_SCHEMA,
                F.SEMANTIC_STAMPS_KEY: _semantic(session),
                F.AUT_TURN_KEY: copy.deepcopy(AUT_TURN),
                F.SERVED_IDENTITY_KEY: {"file_sha256": "f1", "n_ctx": 8192},
            }
        ],
        "b4": {
            "fire_id": "b4_fire-1",
            "pins_sha256": PIN.sha256,
            "commit": COMMIT,
            "harness_run_id": run_id,
            "attempt": 1,
            "chain_position": 1 if arm in F.PRIOR_ARM else 0,
            "row_dir": root,
            "final_report_sha256": f"report-{session}",
            "copy_stores_digest": "d1" if resume else None,
            "launch_spec": {
                "stdin": "DEVNULL",
                "binary_sha256": "bin1",
                "interpreter_sha256": "py1",
                "argv": PINS["argv_template_by_arm"][arm],
                "argv_slots": slots,
                "env": {
                    "PATH": _sha("/usr/bin"),
                    "MAXIM_ROLE": _sha("solo"),
                    "MAXIM_DISABLE_IMAGINATION": _sha("1"),
                    **{v: "per-row" for v in PER_ROW},
                },
                "per_row": {
                    "HOME": f"{root}/home",
                    "XDG_CONFIG_HOME": f"{root}/xdg",
                    "MAXIM_DATA_HOME": f"t1_fire_pit_{arm}",
                    "MAXIM_HARNESS_RUN_ID": run_id,
                },
                "data_home": f"t1_fire_pit_{arm}",
                "config_files": {"config.json": "c1", "profiles.yml": "p1"},
                "cwd": f"{root}/cwd",
            },
        },
    }


def _pair() -> list[dict[str, Any]]:
    a_re = _run_evidence("fresh", boot="d0", end="d1")
    a = _row("A", "s_a", "run-1", a_re)
    b_re = _run_evidence(
        "resumed",
        inherited={
            "harness_run_id": "run-1",
            "session_id": "s_a",
            "state_dir": "t1_fire_pit_A/sim_reports/s_a",
            "report_sha256": "report-s_a",
            "run_evidence": copy.deepcopy(a_re),
        },
        boot="d1",
        end="d2",
    )
    b = _row("B", "s_b", "run-1", b_re, resume="s_a")
    return [a, b]


ANC = {COMMIT: True}


def test_the_synthetic_pair_passes() -> None:
    rows = _pair()
    assert F.b4_row_fence(rows[0], rows, PIN, ancestors=ANC) == []
    assert F.b4_row_fence(rows[1], rows, PIN, ancestors=ANC) == []


def _set(row: dict[str, Any], path: str, value: Any) -> None:
    keys = path.replace("profiles.yml", "profiles\x00yml").split(".")
    keys = [k.replace("\x00", ".") for k in keys]
    node: Any = row
    for k in keys[:-1]:
        node = node[int(k)] if isinstance(node, list) else node[k]
    last = keys[-1]
    if value is _DELETE:
        del node[last]
    elif isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


_DELETE = object()
RE = "sims.0.run_evidence"
CH = RE + ".channels"


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (RE, _DELETE),
        (RE + ".sealed", False),
        (RE + ".clean_sim", None),
        (RE + ".unverified_requests", 1),
        (RE + ".unverified_requests", True),
        (RE + ".tag_coverage", "A"),
        (RE + ".new_key", 1),
        (CH + ".stdin", "closed"),
        (CH + ".entry", "api"),
        (CH + ".registered_tools", None),
        (CH + ".prompt_handler", "caller"),
        (CH + ".comms", 1),
        (CH + ".prefetch", None),
        (CH + ".new_channel", 0),
        (CH + ".argv.sim_script", {"path": "s", "sha256": "x"}),
        (CH + ".tools.0.class", "maxim.tools.Shell"),
        (CH + ".tools.0.backend_kind", "real"),
        (CH + ".components.0.root", "cwd"),
        (CH + ".config.llm_config", [{"path": "a", "sha256": "1"}, {"path": "b", "sha256": "2"}]),
        (CH + ".prompts_dir.kind", "override"),
        (CH + ".llm_endpoints.0.spawned_by_run", None),
        (CH + ".llm_endpoints.0.identity_source", "model_name"),
        (CH + ".llm_endpoints.0.pid", None),
        (CH + ".cloud_allowed.aut", True),
        (CH + ".cloud_allowed", {}),
        # prereq 4 §1: the shipped AUT's index and EC, healthy, unadopted, matching the pins; nothing else built.
        ("sims.0." + F.SEMANTIC_STAMPS_KEY + ".component_index.using_fallback", True),
        ("sims.0." + F.SEMANTIC_STAMPS_KEY + ".component_index.using_fallback", None),
        ("sims.0." + F.SEMANTIC_STAMPS_KEY + ".component_index.fallback_calls", 2),
        ("sims.0." + F.SEMANTIC_STAMPS_KEY + ".component_index.fallback_calls", False),
        ("sims.0." + F.SEMANTIC_STAMPS_KEY + ".component_index.model_revision", "f" * 40),
        ("sims.0." + F.SEMANTIC_STAMPS_KEY + ".component_index.model_revision", None),
        (
            "sims.0." + F.SEMANTIC_STAMPS_KEY + ".component_index.model_name",
            "sentence-transformers/paraphrase-mpnet-base-v2",
        ),
        ("sims.0." + F.SEMANTIC_STAMPS_KEY + ".component_index.adopted", True),
        ("sims.0." + F.SEMANTIC_STAMPS_KEY + ".component_index", _DELETE),
        ("sims.0." + F.SEMANTIC_STAMPS_KEY + ".ec_similarity.mode", "neural"),
        ("sims.0." + F.SEMANTIC_STAMPS_KEY + ".ec_similarity.mode", "word_lsh"),
        ("sims.0." + F.SEMANTIC_STAMPS_KEY + ".ec_similarity", _DELETE),
        ("sims.0." + F.SEMANTIC_STAMPS_KEY + ".ec_similarity.session_id", "s_a"),
        (
            "sims.0." + F.SEMANTIC_STAMPS_KEY + ".linguistic_encoder",
            {"session_id": "s_b", "adopted": False, "using_fallback": False, "fallback_calls": 0},
        ),
        ("sims.0.provenance_schema", 4),
        ("sims.0.provenance_schema", None),
        # prereq 4 §2: every turn settled, no orphans, the pinned timeout, its source, the settle window, the runner.
        ("sims.0." + F.AUT_TURN_KEY + ".ended_by_counts", {"settled": 2, "settle_cut": 1}),
        ("sims.0." + F.AUT_TURN_KEY + ".ended_by_counts", {"settled": 2, "deadline": 1}),
        ("sims.0." + F.AUT_TURN_KEY + ".ended_by_counts", {"settled": 2, "action_cap": 1}),
        ("sims.0." + F.AUT_TURN_KEY + ".ended_by_counts", {"settled": 2, "stopped": 1}),
        ("sims.0." + F.AUT_TURN_KEY + ".ended_by_counts", {"settled": 2}),
        ("sims.0." + F.AUT_TURN_KEY + ".turns", 0),
        ("sims.0." + F.AUT_TURN_KEY + ".orphan_actions", 1),
        ("sims.0." + F.AUT_TURN_KEY + ".orphan_actions", None),
        ("sims.0." + F.AUT_TURN_KEY + ".timeout_s_used", [30.0]),
        ("sims.0." + F.AUT_TURN_KEY + ".timeout_s_used", [600, 120]),
        ("sims.0." + F.AUT_TURN_KEY + ".timeout_source", ["env"]),
        ("sims.0." + F.AUT_TURN_KEY + ".timeout_source", ["config", "bridge_default"]),
        ("sims.0." + F.AUT_TURN_KEY + ".settle_s_used", [1.0]),
        ("sims.0." + F.AUT_TURN_KEY + ".wait_for_park", [False]),
        ("sims.0." + F.AUT_TURN_KEY + ".wait_for_park", [False, True]),
        ("sims.0." + F.AUT_TURN_KEY + ".runner", ["generative", "dm"]),
        ("sims.0." + F.AUT_TURN_KEY, _DELETE),
        # prereq 4 §5: a tool that can reach the data home (#1944 B5's premise).
        ("sims.0.run_evidence.channels.tools.0.class", "maxim.tools.filesystem::BashTool"),
        ("sims.0.run_evidence.channels.tools.0.effects", sorted(F.EFFECT_ALL_NAMES)),
        ("sims.0.run_evidence.channels.tools.0.effects", None),
        ("sims.0.run_evidence.channels.tools.0.effects", _DELETE),
        ("sims.0." + F.SERVED_IDENTITY_KEY, None),
        ("sims.0.executed_git_hash", "zzz"),
        ("sims.0.resume.resume_loaded", False),
        ("b4.launch_spec.stdin", "None"),
        ("b4.launch_spec.env.SSH_CONNECTION", "x"),
        ("b4.launch_spec.env.PATH", "other"),
        ("b4.launch_spec.per_row.HOME", "elsewhere/home"),
        ("b4.launch_spec.per_row.MAXIM_HARNESS_RUN_ID", "run-2"),
        ("b4.launch_spec.config_files.profiles.yml", "other"),
        ("b4.launch_spec.argv_slots.resume_session", "s_other"),
        ("b4.launch_spec.argv_slots.goal", "another goal"),
        ("b4.launch_spec.cwd", "."),
        ("b4.final_report_sha256", None),
        ("b4.launch_spec.binary_sha256", "evil"),
        ("b4.launch_spec.interpreter_sha256", None),
        ("b4.launch_spec.data_home", "elsewhere"),
        ("b4.launch_spec.per_row.MAXIM_DATA_HOME", "elsewhere"),
        ("sims.0.end_executed_git_hash", "def"),
        ("sims.0.working_tree_dirty_src_scripts", True),
        ("sims.0.working_tree_dirty_src_scripts", None),
        ("sims.0.code_changed_during_run", None),
        ("provenance", {"allow_dirty": True}),
        (CH + ".argv.sim_script", _DELETE),
        (CH + ".tools.0.backend_kind", _DELETE),
        (CH + ".tools.0.registry", "plugin"),
        (CH + ".components.0.sha256", "other"),
        (CH + ".components.0", "not-an-object"),
        (CH + ".components.0.path", None),
        (CH + ".config.files", {"MAXIM_LLM_CONFIG": {"path": "x", "sha256": "y"}}),
        (CH + ".llm_endpoints.0.endpoint", "http://127.0.0.1:9100"),
        (CH + ".llm_endpoints.0.pid_start_time", None),
        (RE + ".inherited_from.extra", 1),
        (RE + ".inherited_from.state_dir", _DELETE),
        ("b4.copy_stores_digest", None),
        (RE + ".boot_stores_sha256", "d9"),
        (RE + ".aut_state_origin", "fresh"),
        (RE + ".inherited_from.harness_run_id", "run-9"),
        (RE + ".inherited_from.session_id", "s_x"),
        (RE + ".inherited_from.report_sha256", "other"),
        (RE + ".inherited_from.run_evidence.sealed", False),
    ],
)
def test_each_check_fails_the_resumed_row(path: str, value: Any) -> None:
    rows = _pair()
    _set(rows[1], path, value)
    assert F.b4_row_fence(rows[1], rows, PIN, ancestors=ANC), f"{path} = {value!r} passed the fence"


def test_the_semantic_components_must_be_pinned_for_the_arm() -> None:
    rows = _pair()
    pins = _p({**PINS, "semantic_components_by_arm": {}})
    reasons = F.b4_row_fence(rows[1], rows, pins, ancestors=ANC)
    assert any("no pinned semantic component set for arm 'B'" in r for r in reasons), reasons


def test_a_c_row_needs_a_clean_fire_free_prior() -> None:
    rows = _pair()
    for row, arm in zip(rows, ("C_prior", "C"), strict=True):
        row["arm"] = arm
    pins_c = _p(
        {
            **PINS,
            "argv_template_by_arm": {
                "C_prior": PINS["argv_template_by_arm"]["A"],
                "C": PINS["argv_template_by_arm"]["B"],
            },
            "tools_by_arm": {
                "C_prior": [["maxim.tools.speech::Say", "aut"]],
                "C": [["maxim.tools.speech::Say", "aut"]],
            },
            "prior_goal_sha256_by_arm": {"C_prior": _sha(PRIOR_GOAL)},
            "arms": ["C_prior", "C"],
        }
    )
    for row in rows:
        row["b4"]["launch_spec"]["argv"] = pins_c.data["argv_template_by_arm"][row["arm"]]
        row["b4"]["pins_sha256"] = pins_c.sha256
    # The fire-free prior runs its own pinned goal, not the scenario's (delta pass SF-c).
    rows[0]["b4"]["launch_spec"]["argv_slots"]["goal"] = PRIOR_GOAL
    rows[0]["sims"][0]["run_evidence"]["channels"]["argv"]["goal_sha256"] = _sha(PRIOR_GOAL)
    # ...and reads only the fire-free arc's components (its allowed set holds no fire entity).
    comps = rows[0]["sims"][0]["run_evidence"]["channels"]["components"]
    comps[:] = [c for c in comps if "fire_pit" not in c["path"]]
    rows[1]["sims"][0]["run_evidence"]["inherited_from"]["run_evidence"] = copy.deepcopy(
        rows[0]["sims"][0]["run_evidence"]
    )
    assert F.b4_row_fence(rows[0], rows, pins_c, ancestors=ANC) == []
    reasons = F.b4_row_fence(rows[1], rows, pins_c, ancestors=ANC)
    assert reasons == ["C_prior's fire-free probe is not 'clean'"], reasons
    rows[0]["b4"]["fire_free_probe"] = "clean"
    assert F.b4_row_fence(rows[1], rows, pins_c, ancestors=ANC) == []


_RUN_EVIDENCE_PROJECTED = '"run_evidence",' in (_SCRIPTS / "_provenance.py").read_text()


@pytest.mark.xfail(
    not _RUN_EVIDENCE_PROJECTED, reason="#1944 PR B adds run_evidence to _EVIDENCE_PROVENANCE", strict=True
)
def test_the_harness_row_carries_what_the_fence_reads(tmp_path: Path, harness: Any) -> None:
    """Composition: a report goes through sim_evidence and build_record, and the fence reads the stamp from the
    row the harness actually writes, not a hand-built one. Red until #1944 PR B adds run_evidence to the
    projection."""
    prov = harness._provenance
    session = tmp_path / "sim_reports" / "s_a"
    session.mkdir(parents=True)
    report = {"provenance": {"run_evidence": _run_evidence("fresh")}}
    evidence = prov.sim_evidence(session, report)
    sim = harness.SimResult(session_id="s_a", data_home=tmp_path, report=report, actions=[], evidence=evidence)
    row = harness.build_record(
        sim, trial_pair_id=1, arm="A", scenario="fire_pit", prior_session=None, seed=1, model="m", versions={}
    )
    assert row["sims"][0]["run_evidence"] == report["provenance"]["run_evidence"]


def test_a_prior_that_fails_the_fence_fails_the_resumed_row() -> None:
    rows = _pair()
    rows[0]["sims"][0]["run_evidence"]["channels"]["prefetch"] = 1
    rows[1]["sims"][0]["run_evidence"]["inherited_from"]["run_evidence"]["channels"]["prefetch"] = 1
    reasons = F.b4_row_fence(rows[1], rows, PIN, ancestors=ANC)
    assert any("prior row fails" in r for r in reasons), reasons


def test_the_prior_must_be_unique() -> None:
    rows = _pair()
    rows.append(copy.deepcopy(rows[0]))
    assert any("exactly one A prior" in r for r in F.b4_row_fence(rows[1], rows, PIN, ancestors=ANC))
    assert any("found 0" in r for r in F.b4_row_fence(rows[1], [rows[1]], PIN, ancestors=ANC))


def test_a_fresh_arm_must_be_fresh() -> None:
    rows = _pair()
    rows[0]["sims"][0]["run_evidence"]["aut_state_origin"] = "resumed"
    assert F.b4_row_fence(rows[0], rows, PIN, ancestors=ANC)


@pytest.mark.parametrize("arm", ["bare_llm", "llm_notes", "bare_C_prior", "llm_notes_C"])
def test_bare_arms_fail_closed_until_their_stamps_are_pinned(arm: str) -> None:
    rows = _pair()
    rows[0]["arm"] = arm
    assert F.b4_row_fence(rows[0], rows, PIN, ancestors=ANC)


def test_no_pins_and_mock_rows_fail() -> None:
    rows = _pair()
    assert F.b4_row_fence(rows[0], rows, None, ancestors=ANC) == ["no verified pins"]
    rows[0]["mock"] = True
    assert F.b4_row_fence(rows[0], rows, PIN, ancestors=ANC)


def test_pins_are_refused_unless_their_hash_is_the_prereg_s(tmp_path: Path) -> None:
    path = tmp_path / "b4_pins.json"
    path.write_text(json.dumps(PINS))
    assert F.load_pins(path, expected_sha256=None)[0] is None
    assert F.load_pins(path, expected_sha256="0" * 64)[0] is None
    pins, problems = F.load_pins(path, expected_sha256=F.pins_sha256(path))
    assert problems == [] and pins is not None
    assert dict(pins.data) == PINS and pins.sha256 == F.pins_sha256(path) == PIN.sha256


def test_the_analyzer_reports_b4_rows_record_only_and_never_grades_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analyzer = _load("analyze_exp37")
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    import _b4_attempts

    def no_ledger(repo: Path, fire_id: str, *, root: str) -> Any:
        raise _b4_attempts.LedgerUnavailable("no network in tests")

    monkeypatch.setattr(_b4_attempts, "read_ledger", no_ledger)
    data = tmp_path / "rows.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in _pair()) + "\n")
    pins = tmp_path / "b4_pins.json"
    pins.write_text(json.dumps(PINS))
    # Without the fence flag, B4 rows are refused: the Exp 37 verdict must not grade them.
    assert analyzer.main(["--in", str(data)]) == 2
    out = tmp_path / "fence.md"
    argv = ["--in", str(data), "--out", str(out), "--b4-fence-pins", str(pins)]
    assert analyzer.main([*argv, "--b4-fence-pins-sha256", F.pins_sha256(pins)]) == 0
    section = out.read_text()
    assert section.startswith("## B4 row fence (record-only")
    # COMMIT is no real commit, so git cannot place it on main after the boundary: both rows fail on that.
    assert "0 of 2 rows pass" in section and "not on main" in section
    # The test checkout is not at COMMIT: no attempt verdict off the pinned checkout (OB14), and no ledger read.
    assert "## B4 attempts (record-only" in section and "No attempt verdict: HEAD" in section


def test_the_version_boundary_is_1965s_merge_commit() -> None:
    assert F.VERSION_BOUNDARY == "c56fb0e03ad25107baff95c2d740bf5c699b2f7f"


def test_no_maxim_import_in_the_fence_or_the_launch_module() -> None:
    """Real imports only: the probe code strings name maxim on purpose, because they run in the child."""
    import ast

    for name in ("_b4_fence.py", "_b4_launch.py"):
        tree = ast.parse((_SCRIPTS / name).read_text())
        mods = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        mods += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert not [m for m in mods if m == "maxim" or m.startswith("maxim.")], name


# ── prereq 6a: experiment id, chains, seed, imagination (docs/plans/b4_prereq6_harness_approach.md) ──────


def test_the_chains_partition_the_b4_arms() -> None:
    flat = [arm for chain in F.CHAINS for arm in chain]
    assert sorted(flat) == sorted(F.B4_ARMS) and len(flat) == len(set(flat))
    assert F.B4_ARMS == F.MAXIM_ARMS + F.BARE_ARMS
    assert F.PRIOR_ARM == {"B": "A", "C": "C_prior", "llm_notes": "bare_llm", "llm_notes_C": "bare_C_prior"}
    assert set(F.FIRE_FREE_PRIORS) <= set(F.PRIOR_ARM.values())
    assert all(">" not in arm and arm.isascii() for arm in F.B4_ARMS)  # the hash input's bytes


def test_the_chain_order_is_pinned_by_golden_values() -> None:
    """SF5: the fence and the analyzer recompute the order later, maybe on another Python; these values pin the
    function's exact bytes. A change here re-orders every fire, so it is a prereg change, not a refactor."""
    every = list(F.B4_ARMS)
    assert F.chain_order(42, "fire_pit", every) == GOLDEN_ORDER_42_FIRE_PIT
    assert F.chain_order(43, "deceptive_fire", every) == GOLDEN_ORDER_43_DECEPTIVE
    assert F.chain_order(42, "fire_pit", ["A", "B"]) == ["A>B"]
    assert F.arm_order(42, "fire_pit", every) == [a for name in GOLDEN_ORDER_42_FIRE_PIT for a in name.split(">")]


def test_the_chain_order_is_the_same_in_another_process(tmp_path: Path) -> None:
    """Two processes with different PYTHONHASHSEED agree (the stable-hash invariant's guard shape)."""
    code = (
        f"import sys; sys.path.insert(0, {str(_SCRIPTS)!r}); import _b4_fence as F; "
        "print(F.chain_order(42, 'fire_pit', list(F.B4_ARMS)))"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={**isolation_env(), "PYTHONHASHSEED": seed},
        ).stdout
        for seed in ("1", "2")
    }
    assert len(outs) == 1 and str(GOLDEN_ORDER_42_FIRE_PIT) in outs.pop()


# Literal, computed once (2026-12-16) from sha256(f"{seed}:{scenario}:{chain}"): never recomputed in the test.
GOLDEN_ORDER_42_FIRE_PIT = ["A>B", "maxim_all_off", "bare_C_prior>llm_notes_C", "C_prior>C", "bare_llm>llm_notes"]
GOLDEN_ORDER_43_DECEPTIVE = ["bare_llm>llm_notes", "C_prior>C", "maxim_all_off", "A>B", "bare_C_prior>llm_notes_C"]


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        ({"seed_base": None}, "seed_base"),
        ({"seed_base": True}, "seed_base"),
        ({"seed_base": 0}, "seed_base"),
        ({"seed_base": 2**32}, "seed_base"),
        ({"fixed_env_sha256": {"MAXIM_ROLE": "x"}}, "MAXIM_DISABLE_IMAGINATION=1"),
        ({"fixed_env_sha256": {"MAXIM_DISABLE_IMAGINATION": hashlib.sha256(b"0").hexdigest()}}, "IMAGINATION"),
        ({"argv_template_by_arm": {"A": ["maxim", "--sim", "{goal}"], "B": []}}, "exactly one `--seed {seed}`"),
        (
            {
                "argv_template_by_arm": {
                    "A": ["maxim", "--seed", "{seed}", "--seed", "{seed}"],
                    "B": ["--seed", "{seed}"],
                }
            },
            "exactly one `--seed {seed}`",
        ),
        ({"argv_template_by_arm": {"A": ["maxim", "--seed", "{seed}"]}}, "no template for 'B'"),
        ({"arms": ["A", "B", "C"]}, "lack the priors"),
        ({"arms": ["A", "B", "C_prior"]}, "no arm resumed from it"),
        ({"components_required_always": []}, "components_required_always"),
        (
            {"components_allowed_by_scenario": {}},
            "no closed allowed components or required core for scenario 'fire_pit'",
        ),
        (
            {
                "components_required_by_scenario": {
                    "fire_pit": [
                        {"path": "components/items/cradle_fire_pit.yaml", "root": "bundled", "sha256": _sha("other")}
                    ]
                }
            },
            "not inside its allowed set",
        ),
    ],
)
def test_pins_require_the_seed_the_imagination_gate_and_whole_chains(change: dict[str, Any], fragment: str) -> None:
    problems = F.pins_identity_problems({**PINS, **change})
    assert any(fragment in p for p in problems), problems


def test_pins_naming_a_fire_free_prior_need_its_own_goal_and_components() -> None:
    templates = {arm: ["maxim", "--sim", "{goal}", "--seed", "{seed}"] for arm in ("A", "B", "C_prior", "C")}
    pins = {**PINS, "arms": ["A", "B", "C_prior", "C"], "argv_template_by_arm": templates}
    assert any("prior_goal_sha256_by_arm has no sha256 for 'C_prior'" in p for p in F.pins_identity_problems(pins))
    pins["prior_goal_sha256_by_arm"] = {"C_prior": _sha(PRIOR_GOAL)}
    assert F.pins_identity_problems(pins) == []
    assert F.pins_identity_problems(PINS) == []
    assert any(
        "components_allowed_fire_free" in p
        for p in F.pins_identity_problems({**pins, "components_allowed_fire_free": []})
    )


def test_the_pilots_arm_set_is_accepted_and_runs_every_arm() -> None:
    """Wire review S1: the prereg's pilot runs A, C_prior and C. A fresh arm may stand alone; no pinned arm is
    dropped from the order."""
    templates = {arm: ["maxim", "--sim", "{goal}", "--seed", "{seed}"] for arm in ("A", "C_prior", "C")}
    pilot = {
        **PINS,
        "arms": ["A", "C_prior", "C"],
        "argv_template_by_arm": templates,
        "prior_goal_sha256_by_arm": {"C_prior": _sha(PRIOR_GOAL)},
    }
    assert F.pins_identity_problems(pilot) == []
    assert sorted(F.chain_order(SEED, "fire_pit", pilot["arms"])) == ["A", "C_prior>C"]
    assert sorted(F.arm_order(SEED, "fire_pit", pilot["arms"])) == ["A", "C", "C_prior"]


def _b_row_reasons(mutate: Any) -> list[str]:
    rows = _pair()
    mutate(rows[1])
    return F.b4_row_fence(rows[1], rows, PIN, ancestors=ANC)


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda r: r.update(seed=SEED + 1), "is not the trial's seed_base + trial"),
        (lambda r: r.update(seed=True), "is not the trial's seed_base + trial"),
        (lambda r: r["b4"]["launch_spec"]["argv_slots"].update(seed="43"), "--seed slot"),
        (lambda r: r["b4"]["launch_spec"]["argv_slots"].pop("seed"), "--seed slot"),
        (lambda r: r["sims"][0].update(global_seed=SEED + 1), "global_seed"),
        (lambda r: r["sims"][0].pop("global_seed"), "global_seed"),
        (lambda r: r["sims"][0].update(global_seed=float(SEED)), "global_seed"),
        (lambda r: r.update(experiment="exp37_cross_session_graduation"), "is not 'b4_exp37_floors'"),
        (lambda r: r["b4"].update(chain_position=0), "chain_position 0 is not 'B'"),
        (lambda r: r["b4"].pop("chain_position"), "chain_position None"),
        (lambda r: r["b4"]["launch_spec"]["env"].pop("MAXIM_DISABLE_IMAGINATION"), "env names differ"),
        (
            lambda r: r["b4"]["launch_spec"]["env"].update(MAXIM_DISABLE_IMAGINATION=_sha("0")),
            "MAXIM_DISABLE_IMAGINATION hash differs",
        ),
    ],
)
def test_a_row_off_its_seed_experiment_position_or_gate_fails(mutate: Any, fragment: str) -> None:
    assert _b_row_reasons(lambda r: None) == []
    reasons = _b_row_reasons(mutate)
    assert any(fragment in reason for reason in reasons), reasons


def test_a_trial_seed_needs_ints() -> None:
    assert F.trial_seed(PINS, 1) == SEED
    assert F.trial_seed(PINS, True) is None and F.trial_seed({**PINS, "seed_base": "41"}, 1) is None


def test_a_narrator_tool_is_accepted_and_an_unknown_registry_is_not() -> None:
    def registry(name: str) -> Any:
        def mutate(r: dict[str, Any]) -> None:
            r["sims"][0]["run_evidence"]["channels"]["tools"][0]["registry"] = name

        return mutate

    assert _b_row_reasons(registry("narrator")) == []
    # The pair, not the class: a sub_aut Say is not on this allowlist even though the class is.
    assert any("not on the pinned allowlist" in r for r in _b_row_reasons(registry("sub_aut")))
    assert any("unknown registry 'cloud'" in r for r in _b_row_reasons(registry("cloud")))


def test_the_launch_and_the_fence_name_the_same_imagination_gate() -> None:
    import _b4_launch

    name, value = F.IMAGINATION_OFF
    assert _b4_launch.PINNED_OVERRIDES[name] == value


def _channels(r: dict[str, Any]) -> dict[str, Any]:
    return r["sims"][0]["run_evidence"]["channels"]


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda r: _channels(r)["components"].append({"path": "x.yaml", "root": "bundled", "sha256": "z"}), "outside"),
        (lambda r: _channels(r)["components"][0].update(sha256="other"), "outside"),
        (lambda r: _channels(r)["components"].pop(2), "required core"),  # the reflex archetype
        (lambda r: _channels(r)["components"].pop(1), "required core"),  # the scenario's entity
        (lambda r: _channels(r)["components"].append({"path": "y", "root": "cwd", "sha256": "k"}), "working dir"),
        (lambda r: r["sims"][0]["run_evidence"].update(external_tool_results=None), "external_tool_results"),
        (lambda r: r["sims"][0]["run_evidence"].update(external_tool_results=False), "external_tool_results"),
        (lambda r: r["sims"][0]["run_evidence"].update(operator_injections=1), "operator_injections"),
        (lambda r: r["sims"][0]["run_evidence"].update(operator_injections=0.0), "operator_injections"),
    ],
)
def test_components_and_the_zero_closed_values(mutate: Any, fragment: str) -> None:
    """ea's B4-stamps answers (2026-12-16): reads within the pinned set plus a required core; two values closed at
    the int 0, so None (not proved), False and 0.0 all fail."""
    reasons = _b_row_reasons(mutate)
    assert any(fragment in r for r in reasons), reasons


def test_a_read_of_another_scenarios_entity_fails() -> None:
    """Architecture review, 1: G1 is the cross-world interaction, so a fire_pit row that loaded deceptive_fire's
    entity must fail even when that entity is pinned for its own scenario."""
    hearth = {"path": "components/items/cradle_false_hearth.yaml", "root": "bundled", "sha256": K9}
    rows = _pair()
    pins = _p(
        {
            **PINS,
            "components_allowed_by_scenario": {**PINS["components_allowed_by_scenario"], "deceptive_fire": [hearth]},
        }
    )
    _channels(rows[1])["components"].append(hearth)
    assert any("outside the pinned set" in r for r in F.b4_row_fence(rows[1], rows, pins, ancestors=ANC))


def test_a_lazy_read_inside_the_pinned_set_passes() -> None:
    """A spec loaded on demand (the blanket here) is fine while it is pinned with its sha."""
    extra = {"path": "components/items/cradle_blanket.yaml", "root": "bundled", "sha256": K4}
    assert _b_row_reasons(lambda r: _channels(r)["components"].append(extra)) == []


def test_a_fire_free_prior_needs_only_the_always_core() -> None:
    row = _pair()[0]
    row["arm"] = "C_prior"
    reads = [c for c in _channels(row)["components"] if "fire_pit" not in c["path"]]
    assert F._check_components(row, reads, PINS) == []
    assert any("outside" in r for r in F._check_components(row, _channels(row)["components"], PINS))  # no fire
    row["arm"] = "A"
    assert any("required core" in r for r in F._check_components(row, reads, PINS))


def _endpoint(r: dict[str, Any]) -> dict[str, Any]:
    return _channels(r)["llm_endpoints"][0]


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        ({"identity_source": "unanswered"}, "identity_source"),
        ({"identity_source": "model_changed"}, "identity_source"),
        ({"backend_kind": "llama", "endpoint": "//h:8100/m.gguf"}, "backend_kind"),
        ({"backend_kind": "llama", "endpoint": "//h:8100/m.gguf"}, "loopback"),
        ({"backend_kind": "other"}, "backend_kind"),
        ({"endpoint": "https://127.0.0.1:8100"}, "loopback"),
        ({"endpoint": "http://10.1.2.3:8100"}, "loopback"),
        ({"endpoint": "http://localhost:8100"}, "loopback"),
        ({"endpoint": "http://127.0.0.1:8101"}, "pinned port"),
        ({"endpoint": ""}, "loopback"),
        ({"endpoint": "http://127.0.0.1:99999"}, "loopback"),  # .port raises ValueError
    ],
)
def test_an_endpoint_that_is_not_the_runs_own_loopback_server_fails(change: dict[str, Any], fragment: str) -> None:
    """#1944 B4d: only a "peer" (HTTP) entry on http://127.0.0.1:<pinned port> passes; its two new identity
    literals are refused like every source but local_file; the endpoint value never reaches the message."""
    assert _b_row_reasons(lambda r: None) == []
    reasons = _b_row_reasons(lambda r: _endpoint(r).update(change))
    assert any(fragment in r for r in reasons), reasons
    assert not any("10.1.2.3" in r or "m.gguf" in r for r in reasons), reasons


@pytest.mark.parametrize(
    "value",
    [{"llm": False}, {"aut": False}, {}, {"llm": False, "aut": False, "extra": True}, {"llm": False, "aut": None}],
)
def test_cloud_allowed_needs_both_role_routers_false(value: dict[str, Any]) -> None:
    """ea (#1944 B4a): every run with an LLM stamps one key per role, llm and aut; a missing key must not pass."""
    reasons = _b_row_reasons(lambda r: _channels(r).update(cloud_allowed=value))
    assert any("cloud_allowed" in r for r in reasons), reasons


@pytest.mark.parametrize("bad", [[1], "x", None, {}])
def test_a_badly_shaped_scenario_goal_pin_is_a_problem_not_a_crash(bad: Any) -> None:
    problems = F.pins_identity_problems({**PINS, "goal_sha256_by_scenario": bad})
    assert any("goal_sha256_by_scenario is not a non-empty object" in p for p in problems), problems


@pytest.mark.parametrize(
    "entry",
    [
        {"path": "/abs/x.yaml", "root": None, "sha256": K1},  # a full path, no root
        {"path": None, "root": "bundled", "sha256": K1},  # resolved outside its root
        {"path": "../x.yaml", "root": "bundled", "sha256": K1},
        {"path": "/abs/x.yaml", "root": "bundled", "sha256": K1},
        {"path": "x.yaml", "root": "elsewhere", "sha256": K1},
        {"path": "x.yaml", "root": "bundled", "sha256": "k1"},
        {"path": "x.yaml", "root": "bundled", "sha256": None},
        {"path": "components\\x.yaml", "root": "bundled", "sha256": K1},
        {"path": "C:/x.yaml", "root": "bundled", "sha256": K1},
    ],
)
def test_an_open_component_fails_in_a_row_and_in_the_pins(entry: dict[str, Any]) -> None:
    """ea (B4b review): the producer's open forms are refused, and so is the same entry pinned from a reference
    run, where it would otherwise match itself."""
    assert any("open component" in r for r in _b_row_reasons(lambda r: _channels(r)["components"].append(entry)))
    allowed = {"fire_pit": [*PINS["components_allowed_by_scenario"]["fire_pit"], entry]}
    problems = F.pins_identity_problems({**PINS, "components_allowed_by_scenario": allowed})
    assert any("closed allowed components" in p for p in problems), problems


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda r: _channels(r)["config"].update(files={"MAXIM_LLM_MODEL_PATH": None}), "is open"),
        (lambda r: _channels(r)["config"].update(files={"MAXIM_LLM_CONFIG": {"path": "x", "sha256": "y"}}), "is open"),
        (
            lambda r: _channels(r)["config"].update(
                llm_config=[{"path": "/srv/checkout/data/util/llm.json", "sha256": None}]
            ),
            "open",
        ),
    ],
)
def test_an_open_config_file_fails(mutate: Any, fragment: str) -> None:
    """Every B4 row before #1632 stamps {"MAXIM_LLM_MODEL_PATH": null} when that variable is set: refused."""
    assert any(fragment in r for r in _b_row_reasons(mutate))


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        ({"llm_config": {"path": "/srv/checkout/data/util/llm.json", "sha256": None}}, "pins llm_config"),
        ({"config_env_files": {"MAXIM_LLM_MODEL_PATH": None}}, "pins config_env_files"),
    ],
)
def test_open_config_pins_are_refused(change: dict[str, Any], fragment: str) -> None:
    assert any(fragment in p for p in F.pins_identity_problems({**PINS, **change}))


def test_an_open_entry_message_never_prints_its_path() -> None:
    """A rootless entry's path is absolute (it may carry a home directory); verdict text can be committed."""
    entry = {"path": "/home/someone/x.yaml", "root": None, "sha256": K1}
    reasons = _b_row_reasons(lambda r: _channels(r)["components"].append(entry))
    assert any("open component" in r for r in reasons) and not any("/home/someone" in r for r in reasons)


_SECRET = "/home/someone"


def _config(r: dict[str, Any]) -> dict[str, Any]:
    return _channels(r)["config"]


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda r: _config(r).update(llm_config=[{"path": f"{_SECRET}/llm.json", "sha256": None}]), "llm_config"),
        (lambda r: _config(r).update(llm_config=[{"path": f"{_SECRET}/llm.json", "sha256": K1}]), "pinned pair"),
        (lambda r: _config(r).update(llm_config=f"{_SECRET}/llm.json"), "llm_config"),
        (lambda r: r["b4"]["launch_spec"].update(cwd=f"{_SECRET}/cwd"), "cwd"),
        (
            lambda r: _channels(r)["components"].append({"path": "x.yaml", "root": f"{_SECRET}/r", "sha256": K1}),
            "open component",
        ),
    ],
)
def test_no_refusal_message_prints_a_home_path(mutate: Any, fragment: str) -> None:
    """Verdict text can be committed: llm_config (an absolute realpath), a wrong cwd and a raw root never print."""
    reasons = _b_row_reasons(mutate)
    assert any(fragment in r for r in reasons), reasons
    assert not any(_SECRET in r for r in reasons), reasons


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda r: _config(r).update(llm_config=[{"path": [_SECRET], "sha256": K1}]), "llm_config entry is open"),
        (lambda r: _config(r).update(llm_config=[{"path": "x", "sha256": f"{_SECRET}/s"}]), "llm_config entry is open"),
        (
            lambda r: _channels(r)["components"].append({"path": "x.yaml", "root": "bundled", "sha256": _SECRET}),
            "open component",
        ),
    ],
)
def test_a_malformed_entry_is_refused_without_a_crash_or_its_value(mutate: Any, fragment: str) -> None:
    """An unhashable llm_config path used to raise TypeError; a non-hex sha256 is shown as "other"."""
    reasons = _b_row_reasons(mutate)
    assert any(fragment in r for r in reasons), reasons
    assert not any(_SECRET in r for r in reasons), reasons


def test_a_served_identity_mismatch_does_not_print_the_identity() -> None:
    row = _pair()[1]
    row["sims"][0][F.SERVED_IDENTITY_KEY] = f"{_SECRET}/models/x.gguf"
    problems = F._check_served_identity(row, {"served_identity": "sha256:" + K1})
    assert any("differs from the pin" in p for p in problems) and not any(_SECRET in p for p in problems), problems


def test_a_missing_pins_file_message_has_no_path(tmp_path: Path) -> None:
    missing = tmp_path / "someone" / "pins.json"
    pins, problems = F.load_pins(missing, expected_sha256="0" * 64)
    assert pins is None and problems and not any(str(tmp_path) in p for p in problems), problems


@pytest.mark.parametrize(
    "change",
    [
        {"components_required_always": [{"path": "/x", "root": None, "sha256": K3}]},
        {"components_required_by_scenario": {"fire_pit": [{"path": None, "root": "bundled", "sha256": K2}]}},
        {"config_env_files": None},
        {"config_env_files": ["x"]},
    ],
)
def test_open_or_missing_core_and_config_pins_are_refused(change: dict[str, Any]) -> None:
    assert F.pins_identity_problems({**PINS, **change}) != []


def test_open_fire_free_pins_are_refused() -> None:
    templates = {arm: ["maxim", "--sim", "{goal}", "--seed", "{seed}"] for arm in ("A", "C_prior", "C")}
    pins = {
        **PINS,
        "arms": ["A", "C_prior", "C"],
        "argv_template_by_arm": templates,
        "prior_goal_sha256_by_arm": {"C_prior": _sha(PRIOR_GOAL)},
    }
    assert F.pins_identity_problems(pins) == []
    bad = [*PINS["components_allowed_fire_free"], {"path": None, "root": "bundled", "sha256": K1}]
    assert any("fire_free" in p for p in F.pins_identity_problems({**pins, "components_allowed_fire_free": bad}))


@pytest.mark.parametrize("value", [{"path": "x"}, "x", None])
def test_a_row_llm_config_that_is_not_a_list_fails(value: Any) -> None:
    assert _b_row_reasons(lambda r: _channels(r)["config"].update(llm_config=value)) != []
