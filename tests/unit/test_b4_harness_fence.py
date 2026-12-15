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
        "HOME",
        "XDG_CONFIG_HOME",
        "MAXIM_DATA_HOME",
        "MAXIM_HARNESS_RUN_ID",
        "MAXIM_SUPERVISOR_KILL_S",
        "X_ARM",
    }
    assert env["HOME"] == str(rows.home) and env["XDG_CONFIG_HOME"] == str(rows.xdg)
    assert env["MAXIM_ROLE"] == "solo" and env["HF_HUB_OFFLINE"] == "1"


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


def test_the_encoder_preflight_needs_both_pinned_models() -> None:
    assert L.encoder_preflight(sys.executable, {}, encoder_models=[], similarity_models=["m"])
    assert L.encoder_preflight(sys.executable, {}, encoder_models=["m"], similarity_models=[])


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
    assert source.count("copy_home_for_resume(") == 3  # the definition and the B and C sites
    assert source.count("digest=b4 is not None)") == 2  # both sites digest exactly when the run is B4
    assert "shutil.copytree(" in source.split("def copy_home_for_resume")[1].split("def ")[0]
    assert source.count("shutil.copytree(") == 1
    assert "ignore_patterns" not in source


# ─── fence ───────────────────────────────────────────────────────────────


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


GOAL = "cradle infant near the fire pit"
COMMIT = "c" * 40
PER_ROW = ("HOME", "XDG_CONFIG_HOME", "MAXIM_DATA_HOME", "MAXIM_HARNESS_RUN_ID")
PINS: dict[str, Any] = {
    "argv_template_by_arm": {
        "A": ["maxim", "--sim", "{goal}"],
        "B": ["maxim", "--sim", "{goal}", "--resume-sim", "{resume_session}"],
    },
    "goal_sha256_by_scenario": {"fire_pit": _sha(GOAL)},
    "passthrough_env": {"PATH": _sha("/usr/bin")},
    "fixed_env_sha256": {"MAXIM_ROLE": _sha("solo")},
    "arm_env_sha256": {},
    "per_row_vars": list(PER_ROW),
    "config_files": {"config.json": "c1", "profiles.yml": "p1"},
    "llm_config": {"path": "data/util/llm.json", "sha256": "l1"},
    "config_env_files": {},
    "components": [{"path": "bodies/infant_humanoid.yaml", "root": "bundled", "sha256": "k1"}],
    "tools_by_arm": {"A": ["maxim.tools.Say"], "B": ["maxim.tools.Say"]},
    "semantic_models": {"encoder": "enc", "similarity": "sim"},
    "served_identity": {"file_sha256": "f1", "n_ctx": 8192},
    "binary_sha256": "bin1",
    "interpreter_sha256": "py1",
    "server_port": 8100,
    "tools_without_backend": ["maxim.tools.Say"],
    "commit": COMMIT,
    "fire_id": "b4_fire-1",
    "arms": ["A", "B"],
    "ledger_root": "d" * 40,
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
            "tools": [{"class": "maxim.tools.Say", "registry": "aut", "backend_kind": None}],
            "components": [{"path": "bodies/infant_humanoid.yaml", "root": "bundled", "sha256": "k1"}],
            "config": {"files": {}, "llm_config": [{"path": "data/util/llm.json", "sha256": "l1"}]},
            "prompts_dir": {"kind": "bundled", "path": "x"},
            "llm_endpoints": [
                {
                    "serial": 1,
                    "lane": "large",
                    "backend_kind": "local_server",
                    "endpoint": "http://127.0.0.1:8100",
                    "identity_source": "local_file",
                    "spawned_by_run": True,
                    "pid": 41,
                    "pid_start_time": "9",
                    "pid_boot_id": "b",
                }
            ],
            "cloud_allowed": {"aut": False, "narrator": False},
        },
    }


def _row(arm: str, session: str, run_id: str, re: dict[str, Any], *, resume: str | None = None) -> dict[str, Any]:
    root = f"t1_fire_pit_{arm}_launch"
    slots = {"goal": GOAL, **({"resume_session": resume} if resume else {})}
    return {
        "record_kind": "harness_row",
        "status": "ok",
        "mock": False,
        "arm": arm,
        "scenario": "fire_pit",
        "trial_pair_id": 1,
        "session_id": session,
        "sims": [
            {
                "harness_run_id": run_id,
                "executed_git_hash": COMMIT,
                "end_executed_git_hash": COMMIT,
                "working_tree_dirty_src_scripts": False,
                "code_changed_during_run": False,
                "resume": {"resume_loaded": True} if resume else None,
                "run_evidence": re,
                F.SEMANTIC_STAMPS_KEY: {
                    "encoder": {
                        "session_id": session,
                        "using_fallback": False,
                        "fallback_calls": 0,
                        "model_name": "enc",
                    },
                    "similarity": {
                        "session_id": session,
                        "using_fallback": False,
                        "fallback_calls": 0,
                        "model_name": "sim",
                    },
                },
                F.SERVED_IDENTITY_KEY: {"file_sha256": "f1", "n_ctx": 8192},
            }
        ],
        "b4": {
            "fire_id": "b4_fire-1",
            "pins_sha256": PIN.sha256,
            "commit": COMMIT,
            "harness_run_id": run_id,
            "attempt": 1,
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
        ("sims.0." + F.SEMANTIC_STAMPS_KEY + ".encoder.using_fallback", True),
        ("sims.0." + F.SEMANTIC_STAMPS_KEY + ".similarity.fallback_calls", 2),
        ("sims.0." + F.SEMANTIC_STAMPS_KEY + ".similarity", _DELETE),
        ("sims.0." + F.SEMANTIC_STAMPS_KEY + ".encoder.session_id", "s_a"),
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


def test_the_semantic_models_must_be_pinned() -> None:
    rows = _pair()
    pins = _p({**PINS, "semantic_models": {}})
    reasons = F.b4_row_fence(rows[1], rows, pins, ancestors=ANC)
    assert any("no pinned 'encoder'" in r for r in reasons), reasons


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
            "tools_by_arm": {"C_prior": ["maxim.tools.Say"], "C": ["maxim.tools.Say"]},
            "arms": ["C_prior", "C"],
        }
    )
    for row in rows:
        row["b4"]["launch_spec"]["argv"] = pins_c.data["argv_template_by_arm"][row["arm"]]
        row["b4"]["pins_sha256"] = pins_c.sha256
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
