"""Tests for scripts/coding_agent_p0_feasibility.py: the GPU-free parent side (preflight, outcomes, report)."""

from __future__ import annotations

import getpass
import importlib.util
import json
import socket
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tests._child_env import isolation_env

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "coding_agent_p0_feasibility.py"
_spec = importlib.util.spec_from_file_location("coding_agent_p0_feasibility", _SCRIPT)
assert _spec is not None and _spec.loader is not None
feas = importlib.util.module_from_spec(_spec)
sys.modules["coding_agent_p0_feasibility"] = feas  # dataclasses resolve their module through sys.modules
_spec.loader.exec_module(feas)

IDLE = feas.GpuSnapshot("NVIDIA GeForce RTX 5080", "580", 600, 16303)


def _args(*argv: str) -> Any:
    return feas.parse_args(["--backend", "cuda", *argv])


class TestPreflight:
    def test_parses_nvidia_smi_line(self) -> None:
        snap = feas.parse_gpu_query("NVIDIA GeForce RTX 5080, 580.12, 812, 16303\n")
        assert (snap.name, snap.driver, snap.used_mib, snap.total_mib) == (
            "NVIDIA GeForce RTX 5080",
            "580.12",
            812,
            16303,
        )

    @pytest.mark.parametrize("text", ["No devices were found", "RTX 5080, 580, [N/A], 16303"])
    def test_unreadable_output_is_a_typed_error(self, text: str) -> None:
        def runner(*_a: Any, **_k: Any) -> Any:
            return subprocess.CompletedProcess([], 0, stdout=text, stderr="")

        with pytest.raises(feas.GpuQueryError):
            feas.query_gpu(0, runner=runner)

    def test_busy_gpu_is_refused(self) -> None:
        # A model server holding ~10 GB is exactly the co-location the check must refuse.
        with pytest.raises(feas.GpuBusyError, match="Stop any model server.*--max-baseline-mib"):
            feas.preflight(feas.GpuSnapshot("RTX 5080", "580", 10240, 16303), max_baseline_mib=1500)

    def test_idle_gpu_passes(self) -> None:
        feas.preflight(IDLE, max_baseline_mib=1500)

    def test_main_returns_2_and_writes_nothing_when_busy(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setattr(feas, "query_gpu", lambda _i: feas.GpuSnapshot("RTX 5080", "580", 9000, 16303))
        assert feas.main(["--backend", "cuda", "--out", str(tmp_path)]) == 2
        assert list(tmp_path.iterdir()) == []

    def test_main_returns_3_when_gpu_unreadable(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        def broken(_i: int) -> Any:
            raise feas.GpuQueryError("nvidia-smi: not found")

        monkeypatch.setattr(feas, "query_gpu", broken)
        assert feas.main(["--backend", "cuda", "--out", str(tmp_path)]) == 3


class TestOutcomes:
    @pytest.mark.parametrize(
        ("stderr", "expected"),
        [
            ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate", "oom"),
            ("ValueError: No available memory for the cache blocks. Try increasing", "oom"),
            (
                "ValueError: The model's max seq len (8192) is larger than the maximum number of tokens that can be "
                "stored in KV cache (6000).",
                "oom",
            ),
            ("RuntimeError: CUDA error: no kernel image is available for execution on the device", "unsupported_arch"),
            ("ModuleNotFoundError: No module named 'unsloth'", "missing_dependency"),
            ("ValueError: something else", "error"),
        ],
    )
    def test_classify(self, stderr: str, expected: str) -> None:
        assert feas.classify_failure(stderr, timed_out=False) == expected

    def test_warnings_do_not_decide_the_outcome(self) -> None:
        stderr = (
            "UserWarning: No module named 'flash_attn'; falling back to sdpa\n"
            "hint: lower batch size if you run out of memory\n"
            "Traceback (most recent call last):\n"
            '  File "x.py", line 1, in <module>\n'
            "KeyError: 'prompt'\n"
        )
        assert feas.classify_failure(stderr, timed_out=False) == "error"

    def test_root_cause_in_an_earlier_exception_counts(self) -> None:
        stderr = (
            "torch.OutOfMemoryError: CUDA out of memory.\n"
            "RuntimeError: Engine core initialization failed. See root cause above.\n"
        )
        assert feas.classify_failure(stderr, timed_out=False) == "oom"

    def test_timeout_wins(self) -> None:
        assert feas.classify_failure("torch.OutOfMemoryError: CUDA out of memory", timed_out=True) == "timeout"

    def test_every_outcome_is_declared(self) -> None:
        produced = {o for o, _ in feas._FAILURE_PATTERNS} | {"ok", "timeout", "error", "gpu_busy"}
        assert produced == set(feas.OUTCOMES)

    def test_last_result_line_wins(self) -> None:
        out = 'noise\nFEASIBILITY_RESULT {"a": 1}\nmore\nFEASIBILITY_RESULT {"a": 2}\n'
        assert feas.parse_result_line(out) == {"a": 2}

    def test_nan_becomes_null(self) -> None:
        assert feas.parse_result_line('FEASIBILITY_RESULT {"loss": NaN, "x": [Infinity]}\n') == {
            "loss": None,
            "x": [None],
        }

    def test_no_result_line(self) -> None:
        assert feas.parse_result_line("only noise\n") is None


class TestRedaction:
    def test_identity_is_scrubbed(self) -> None:
        pairs = feas.redaction_pairs({"HF_HOME": "/srv/hf-cache"})
        raw = (
            f"{Path.home()}/x/y.py line 3\n{sys.prefix}/lib/site.py\n/srv/hf-cache/models--a\n"
            f"host {socket.gethostname()} user {getpass.getuser()} at 192.0.2.12 and fe80:0:0:0:1:2:3:4\n"
        )
        out = feas.redact(raw, pairs)
        for leaked in (str(Path.home()), sys.prefix, "/srv/hf-cache", socket.gethostname(), "192.0.2.12", "fe80:"):
            assert leaked not in out, leaked
        assert "<ip>" in out  # which path label wins depends on the layout; only absence matters

    @pytest.mark.parametrize(
        "addr", ["2001:db8:0:1::1234:5678", "2001:db8::abcd", "fe80::1%eth0", "[::1]", "fe80:0:0:0:1:2:3:4"]
    )
    def test_every_ipv6_form_is_scrubbed(self, addr: str) -> None:
        out = feas.redact(f"bound to {addr} ok", [])
        assert addr.strip("[]").split("%")[0] not in out and "<ip>" in out

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("connect to 2001:db8:0:2::5: refused", "connect to <ip>: refused"),
            ("Connected to 2001:db8:0:2::5.", "Connected to <ip>."),
            ("listening on [::1]:8000", "listening on <ip>:8000"),
        ],
    )
    def test_punctuation_after_an_address_is_kept(self, raw: str, expected: str) -> None:
        assert feas.redact(raw, []) == expected

    @pytest.mark.parametrize("frame", ["std::vector<int>", "c10::Error", "at::native::foo", "torch::autograd"])
    def test_cpp_names_survive(self, frame: str) -> None:
        assert feas.redact(frame, []) == frame

    def test_clock_times_survive(self) -> None:
        assert feas.redact("step at 12:30:45.123", []) == "step at 12:30:45.123"

    def test_token_and_every_cache_path_are_scrubbed(self) -> None:
        env = {"HF_TOKEN": "hf_abcdefSECRET", "HF_HUB_CACHE": "/data/hub", "VLLM_CACHE_ROOT": "/data/vllm"}
        out = feas.redact("hf_abcdefSECRET /data/hub/x /data/vllm/y", feas.redaction_pairs(env))
        assert "SECRET" not in out and "/data/hub" not in out and "/data/vllm" not in out

    def test_missing_user_name_does_not_crash(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def no_user() -> str:
            raise KeyError("uid 1234 has no passwd entry")

        monkeypatch.setattr(feas.getpass, "getuser", no_user)
        assert all(label != "<user>" for _, label in feas.redaction_pairs({}))


@dataclass
class _FakeProc:
    stdout: str
    stderr: str
    returncode: int
    hang: bool = False
    pid: int = 0

    def communicate(self, timeout: float | None = None) -> tuple[str, str]:
        if self.hang and timeout is not None:
            self.hang = False
            raise subprocess.TimeoutExpired("child", timeout)
        return self.stdout, self.stderr


class TestRunStage:
    def _run(self, proc: _FakeProc, peaks: list[int], *argv: str) -> tuple[Any, dict[str, Any], list[Any]]:
        it = iter(peaks)
        seen: dict[str, Any] = {}
        killed: list[Any] = []

        def popen(cmd: list[str], **kw: Any) -> _FakeProc:
            seen.update(kw, cmd=cmd)
            return proc

        rec = feas.run_stage(
            "sft",
            "m",
            _args(*argv),
            sample=lambda: next(it, peaks[-1]),
            popen=popen,
            baseline_mib=600,
            kill_group=killed.append,
        )
        return rec, seen, killed

    def test_ok_needs_result_and_zero_exit(self) -> None:
        rec, _, _ = self._run(_FakeProc('FEASIBILITY_RESULT {"x": 1}\n', "", 0), [700, 9100])
        assert rec.outcome == "ok" and rec.result == {"x": 1}
        assert rec.device_peak_mib is not None and rec.device_peak_mib >= 700
        assert rec.baseline_mib == 600 and rec.samples >= 1

    def test_child_is_pinned_to_the_measured_gpu_in_its_own_session(self) -> None:
        _, seen, _ = self._run(_FakeProc('FEASIBILITY_RESULT {"x": 1}\n', "", 0), [700], "--gpu", "1")
        assert seen["env"]["CUDA_VISIBLE_DEVICES"] == "1"
        assert seen["env"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
        assert seen["start_new_session"] is True
        assert seen["cmd"][seen["cmd"].index("--revision") + 1] == "main"

    def test_result_line_with_nonzero_exit_is_not_ok(self) -> None:
        rec, _, _ = self._run(
            _FakeProc('FEASIBILITY_RESULT {"x": 1}\n', "torch.OutOfMemoryError: CUDA out of memory", 1), [700]
        )
        assert rec.outcome == "oom"

    def test_oom_is_recorded_not_raised(self) -> None:
        rec, _, _ = self._run(_FakeProc("", "torch.OutOfMemoryError: CUDA out of memory", 1), [15800])
        assert rec.outcome == "oom" and "out of memory" in rec.stderr_tail

    def test_timeout_kills_the_group_and_keeps_a_printed_result(self) -> None:
        proc = _FakeProc('FEASIBILITY_RESULT {"x": 1}\n', "", -9, hang=True)
        rec, _, killed = self._run(proc, [700])
        assert rec.outcome == "timeout" and killed == [proc]
        assert rec.result == {"x": 1} and "teardown" in rec.note

    def test_malformed_result_line_is_an_error_not_a_crash(self) -> None:
        rec, _, _ = self._run(_FakeProc("FEASIBILITY_RESULT [1, 2]\n", "", 0), [700])
        assert rec.outcome == "error" and "malformed" in rec.note

    def test_clean_exit_still_kills_the_group(self) -> None:
        proc = _FakeProc('FEASIBILITY_RESULT {"x": 1}\n', "", 0)
        _, _, killed = self._run(proc, [700])
        assert killed == [proc]

    def test_identity_survives_an_oom(self) -> None:
        out = 'FEASIBILITY_IDENTITY {"revision": "abc123", "license": "apache-2.0"}\n'
        rec, _, _ = self._run(_FakeProc(out, "torch.OutOfMemoryError: CUDA out of memory", 1), [15800])
        assert rec.outcome == "oom" and rec.model_identity == {"revision": "abc123", "license": "apache-2.0"}
        assert rec.to_json()["model_identity"]["revision"] == "abc123"

    def test_caught_oom_in_an_ok_stage_is_noted(self) -> None:
        rec, _, _ = self._run(_FakeProc('FEASIBILITY_RESULT {"x": 1}\n', "torch.OutOfMemoryError: retrying", 0), [700])
        assert rec.outcome == "ok" and "out-of-memory" in rec.note


class TestKillGuard:
    @pytest.mark.parametrize("pid", [0, -1, None])
    def test_refuses_a_pid_that_is_not_a_child(self, pid: Any) -> None:
        with pytest.raises(ValueError):
            feas._kill_group(_FakeProc("", "", 0, pid=pid))


class TestBaseline:
    def test_waits_for_memory_to_be_freed(self) -> None:
        readings = iter([6000, 3000, 900])
        slept: list[float] = []
        assert feas.settled_baseline(lambda: next(readings), 1500, settle_s=60, sleep=slept.append) == 900
        assert len(slept) == 2

    def test_gives_up_after_the_window(self) -> None:
        assert feas.settled_baseline(lambda: 7000, 1500, settle_s=0, sleep=lambda _s: None) == 7000

    def test_retries_a_failed_reading(self) -> None:
        calls = iter([feas.GpuQueryError("busy"), 800])

        def sample() -> int:
            value = next(calls)
            if isinstance(value, Exception):
                raise value
            return value

        assert feas.settled_baseline(sample, 1500, settle_s=60, sleep=lambda _s: None) == 800


class _Tok:
    def __init__(self, out: Any) -> None:
        self.out = out

    def apply_chat_template(self, *_a: Any, **_k: Any) -> Any:
        return self.out


class TestPromptLength:
    @pytest.mark.parametrize(
        "out",
        [list(range(7000)), [list(range(7000))], {"input_ids": list(range(7000)), "attention_mask": [1] * 7000}],
    )
    def test_reads_the_token_count_whatever_the_return_type(self, out: Any) -> None:
        assert feas.chat_prompt_tokens(_Tok(out), "x") == 7000

    def test_a_collapsed_prompt_is_refused(self) -> None:
        # transformers v5 returned a BatchEncoding: len() of it is 2, and GRPO would have measured an 18-token prompt
        with pytest.raises(RuntimeError, match="length check"):
            feas.check_prompt_length(2, 7040, 8192, 1024)

    def test_a_close_prompt_passes(self) -> None:
        feas.check_prompt_length(7068, 7040, 8192, 1024)

    def test_a_prompt_that_crowds_out_the_completion_is_refused(self) -> None:
        with pytest.raises(RuntimeError, match="length check"):
            feas.check_prompt_length(7200, 7040, 8192, 1024)


class TestPlanAndReport:
    def test_per_model_stages_expand(self) -> None:
        assert feas.plan_runs(("env", "sft"), ("a", "b")) == [("env", None), ("sft", "a"), ("sft", "b")]

    def test_unknown_stage_refused(self) -> None:
        with pytest.raises(ValueError):
            feas.plan_runs(("train_forever",), ("a",))

    def test_completion_must_fit_context(self) -> None:
        with pytest.raises(SystemExit):
            feas.parse_args(["--ctx", "1024", "--completion-tokens", "1024"])

    def _main(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, record: Any, *argv: str) -> tuple[int, str]:
        monkeypatch.setattr(feas, "query_gpu", lambda _i: IDLE)
        monkeypatch.setattr(feas, "run_stage", record)
        code = feas.main(["--backend", "cuda", "--out", str(tmp_path), *argv])
        (path,) = list(tmp_path.glob("feasibility-*.json"))
        return code, path.read_text()

    def test_report_shape_and_no_host_identity(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        def record(stage: str, model: Any, args: Any, sample: Any, baseline_mib: Any = None) -> Any:
            return feas.StageRecord(stage, model, "oom", 1.0, 16000, baseline_mib, 4, 0, {}, "CUDA out of memory")

        code, text = self._main(monkeypatch, tmp_path, record, "--stages", "env", "sft", "--models", "m1")
        assert code == 0
        report = json.loads(text)
        assert report["_format_version"] == "1.0"
        assert report["kind"] == feas.REPORT_KIND
        assert [s["stage"] for s in report["stages"]] == ["env", "sft"]
        assert report["device"]["baseline_used_mib"] == 600
        assert report["device"]["index"] == 0 and "nvidia-smi" in report["device"]["memory_source"]
        assert report["settings"]["gen_ctx"] is None  # unused on cuda, so not recorded
        assert report["device_peak_includes_baseline"] is True
        assert set(report["packages"]) == set(feas.PACKAGES)
        assert len(report["script_sha256"]) == 64
        assert socket.gethostname() not in text
        assert str(Path.home()) not in text

    def test_unmeasured_outcome_fails_the_run(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        def record(stage: str, model: Any, args: Any, sample: Any, baseline_mib: Any = None) -> Any:
            return feas.StageRecord(stage, model, "unsupported_arch", 1.0, None)

        code, _ = self._main(monkeypatch, tmp_path, record, "--stages", "env")
        assert code == 1

    def test_memory_left_behind_skips_the_next_stage(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        readings = iter([IDLE, IDLE])
        left_behind = feas.GpuSnapshot("RTX 5080", "580", 7000, 16303)
        monkeypatch.setattr(feas, "query_gpu", lambda _i: next(readings, left_behind))
        ran: list[str] = []

        def record(stage: str, model: Any, args: Any, sample: Any, baseline_mib: Any = None) -> Any:
            ran.append(stage)
            return feas.StageRecord(stage, model, "ok", 1.0, 9000, baseline_mib)

        monkeypatch.setattr(feas, "run_stage", record)
        argv = [
            "--backend",
            "cuda",
            "--out",
            str(tmp_path),
            "--stages",
            "env",
            "sft",
            "--models",
            "m1",
            "--baseline-settle-s",
            "0",
        ]
        assert feas.main(argv) == 1
        report = json.loads(next(tmp_path.glob("feasibility-*.json")).read_text())
        assert ran == ["env"]
        assert [s["outcome"] for s in report["stages"]] == ["ok", "gpu_busy"]

    def test_filter_kwargs_reports_dropped(self) -> None:
        @dataclass
        class Cfg:
            a: int = 0

        kept, dropped = feas.filter_kwargs(Cfg, {"a": 1, "gone": 2})
        assert kept == {"a": 1} and dropped == ["gone"]


def test_loading_the_script_does_not_import_maxim(tmp_path: Path) -> None:
    """It runs in a separate venv: the helpers it needs are loaded by path, never through ``import maxim``."""
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('feas', {str(_SCRIPT)!r})\n"
        "m = importlib.util.module_from_spec(spec); sys.modules['feas'] = m; spec.loader.exec_module(m)\n"
        "print(sorted(k for k in sys.modules if k == 'maxim' or k.startswith('maxim.')))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), **isolation_env()},
    )
    assert proc.stdout.strip() == "[]"


# ----------------------------------------------------------------------------------------------------------------
# MLX backend (Apple silicon): parent-side parsing, preflight and limits; the child stages need mlx-lm and a Mac.
# ----------------------------------------------------------------------------------------------------------------

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                     5354.
Pages active:                                 364250.
Pages inactive:                               350438.
Pages wired down:                             172024.
Pages purgeable:                                1000.
"Translation faults":                    29715921915.
File-backed pages:                            209902.
Anonymous pages:                              451474.
Pages occupied by compressor:                 100000.
Pageouts:                                       5000.
Swapouts:                                       7000.
"""
VM_USED = (451474 - 1000 + 172024 + 100000) * 16384 // 2**20


def _vm(used: int, swapouts: int = 0) -> Any:
    return feas.VmStat(used, swapouts, 0)


class TestMacMemory:
    def test_used_is_activity_monitors_memory_used_not_the_file_cache(self) -> None:
        reading = feas.parse_vm_stat(VM_STAT)
        assert reading.used_mib == VM_USED
        assert (reading.swapouts, reading.pageouts) == (7000, 5000)

    def test_vm_stat_without_page_size_is_refused(self) -> None:
        with pytest.raises(ValueError):
            feas.parse_vm_stat("Pages active: 1.\n")

    def test_vm_stat_missing_a_counter_is_refused(self) -> None:
        with pytest.raises(ValueError, match="Anonymous pages"):
            feas.parse_vm_stat(VM_STAT.replace("Anonymous pages", "Anon pages"))

    def test_query_mac_reads_one_device(self) -> None:
        outputs = {
            ("sysctl", "-n", "hw.memsize"): "51539607552\n",
            ("sysctl", "-n", "machdep.cpu.brand_string"): "Apple M4 Pro\n",
            ("sysctl", "-n", "iogpu.wired_limit_mb"): "0\n",
            ("sw_vers", "-productVersion"): "26.1\n",
            ("vm_stat",): VM_STAT,
        }

        def runner(argv: list[str], **_k: Any) -> Any:
            return subprocess.CompletedProcess(argv, 0, stdout=outputs[tuple(argv)], stderr="")

        snap = feas.query_mac(runner=runner)
        assert (snap.name, snap.driver, snap.total_mib) == ("Apple M4 Pro", "macOS 26.1", 49152)
        assert (snap.used_mib, snap.wired_limit_mb) == (VM_USED, 0)

    def test_query_mac_failure_is_typed(self) -> None:
        def runner(argv: list[str], **_k: Any) -> Any:
            raise FileNotFoundError(argv[0])

        with pytest.raises(feas.GpuQueryError):
            feas.query_mac(runner=runner)
        with pytest.raises(feas.GpuQueryError):
            feas.mac_vm_stat(runner=runner)

    def test_the_sampler_reads_only_vm_stat_on_a_mac(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(feas, "mac_vm_stat", lambda: _vm(1234))
        monkeypatch.setattr(feas, "query_mac", lambda: pytest.fail("the static queries ran per sample"))
        assert feas.device_used_mib(feas.parse_args(["--backend", "mlx"])) == 1234


class TestModelServers:
    def test_finds_servers_and_skips_itself(self) -> None:
        ps = (
            "101 /opt/homebrew/bin/llama-server -m model.gguf\n"
            "102 python -m mlx_lm.server --model x\n"
            "103 /usr/bin/python3 -m llama_cpp.server --model y\n"
            "104 /Applications/Ollama.app/Contents/Resources/ollama serve\n"
            "105 /Applications/LM Studio.app/Contents/MacOS/LM Studio\n"
            "106 /venv/bin/vllm serve Qwen/Qwen3-8B\n"
            "107 /Applications/Safari.app/Contents/MacOS/Safari\n"
        )
        assert feas.running_model_servers(ps) == [
            "LM Studio",
            "llama-server",
            "llama_cpp.server",
            "mlx_lm.server",
            "ollama",
            "vllm",
        ]
        assert "llama-server" not in feas.running_model_servers(ps, own_pid=101)

    @pytest.mark.parametrize(
        "line",
        [
            "201 vim /Users/u/notes/ollama-setup.md",
            "202 tail -f /Users/u/.ollama/logs/server.log",
            "203 less llama-server.md",
            "204 grep -r mlx_lm.server docs/",
        ],
    )
    def test_a_name_inside_another_command_is_not_a_server(self, line: str) -> None:
        assert feas.running_model_servers(line) == []

    def test_mlx_run_refuses_while_a_server_runs(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setattr(feas, "query_mac", lambda: feas.GpuSnapshot("Apple M4 Pro", "macOS 26", 9000, 49152))
        monkeypatch.setattr(feas, "mac_model_servers", lambda: ["ollama"])
        assert feas.main(["--backend", "mlx", "--out", str(tmp_path)]) == 2
        assert list(tmp_path.iterdir()) == []


class TestMlxRun:
    def test_backend_defaults(self) -> None:
        args = feas.parse_args(["--backend", "mlx"])
        assert args.stages == ["mlx_env", "mlx_gen", "mlx_lora"]
        assert args.models == list(feas.DEFAULT_MODELS["mlx"])

    @pytest.mark.parametrize(
        ("platform", "machine", "backend"),
        [("darwin", "arm64", "mlx"), ("darwin", "x86_64", "cuda"), ("linux", "x86_64", "cuda")],
    )
    def test_default_backend_follows_the_platform(
        self, monkeypatch: pytest.MonkeyPatch, platform: str, machine: str, backend: str
    ) -> None:
        monkeypatch.setattr(feas.sys, "platform", platform)
        monkeypatch.setattr(feas.os, "uname", lambda: types.SimpleNamespace(machine=machine))
        assert feas.default_backend() == backend

    def test_cuda_stage_on_mlx_is_refused(self) -> None:
        with pytest.raises(SystemExit):
            feas.parse_args(["--backend", "mlx", "--stages", "sft"])

    def test_every_gen_ctx_must_fit_the_completion(self) -> None:
        with pytest.raises(SystemExit):
            feas.parse_args(["--backend", "mlx", "--gen-ctx", "8192", "1024"])

    def test_gen_ctx_is_not_checked_where_mlx_gen_does_not_run(self) -> None:
        feas.parse_args(["--backend", "cuda", "--ctx", "16384", "--completion-tokens", "8000"])
        feas.parse_args(["--backend", "mlx", "--stages", "mlx_lora", "--ctx", "16384", "--completion-tokens", "8000"])

    def test_mlx_child_gets_no_cuda_pinning(self) -> None:
        seen: dict[str, Any] = {}

        def popen(cmd: list[str], **kw: Any) -> _FakeProc:
            seen.update(kw, cmd=cmd)
            return _FakeProc('FEASIBILITY_RESULT {"x": 1}\n', "", 0)

        feas.run_stage(
            "mlx_gen", "m", feas.parse_args(["--backend", "mlx"]), lambda: 1, popen=popen, kill_group=lambda _p: None
        )
        assert "CUDA_VISIBLE_DEVICES" not in seen["env"] and seen["start_new_session"] is True
        cmd = seen["cmd"]
        assert cmd[cmd.index("--backend") + 1] == "mlx"
        assert cmd[cmd.index("--gen-ctx") + 1 : cmd.index("--gen-ctx") + 3] == ["8192", "32768"]

    def _killed(self, stdout: str, peak: int, backend: str, total: int | None) -> Any:
        return feas.run_stage(
            "mlx_lora" if backend == "mlx" else "sft",
            "m",
            feas.parse_args(["--backend", backend]),
            lambda: peak,
            popen=lambda *a, **k: _FakeProc(stdout, "", -9),
            kill_group=lambda _p: None,
            total_mib=total,
        )

    def test_a_kill_with_memory_full_is_oom(self) -> None:
        rec = self._killed("", 47000, "mlx", 49152)
        assert rec.outcome == "oom" and "SIGKILL" in rec.note

    def test_a_kill_without_memory_pressure_is_an_error(self) -> None:
        rec = self._killed("", 20000, "mlx", 49152)
        assert rec.outcome == "error" and "without the sampled memory showing pressure" in rec.note

    def test_a_kill_on_cuda_is_never_inferred_oom(self) -> None:
        # The card's memory says nothing about the host's OOM killer.
        assert self._killed("", 16000, "cuda", None).outcome == "error"

    def test_a_kill_after_a_partial_line_is_still_oom_and_keeps_the_steps(self) -> None:
        # mlx_gen printed its 8k rollout, then the system killed the 32k one with memory full.
        rec = self._killed('FEASIBILITY_PARTIAL {"runs": [{"ctx": 8192}]}\n', 47000, "mlx", 49152)
        assert rec.outcome == "oom" and rec.result == {"runs": [{"ctx": 8192}]}
        assert "partial result kept" in rec.note and "teardown" not in rec.note

    def test_a_timeout_after_a_partial_line_is_not_called_a_teardown_hang(self) -> None:
        proc = _FakeProc('FEASIBILITY_PARTIAL {"runs": [1]}\n', "", -9, hang=True)
        rec = feas.run_stage(
            "mlx_gen",
            "m",
            feas.parse_args(["--backend", "mlx"]),
            lambda: 1,
            popen=lambda *a, **k: proc,
            kill_group=lambda _p: None,
        )
        assert rec.outcome == "timeout" and rec.result == {"runs": [1]}
        assert "teardown" not in rec.note and "partial result kept" in rec.note

    def test_a_malformed_partial_line_is_ignored(self) -> None:
        assert feas.parse_partial_line("FEASIBILITY_PARTIAL {not json\n") is None

    def test_a_line_cut_by_the_kill_keeps_the_earlier_steps(self) -> None:
        out = 'FEASIBILITY_PARTIAL {"runs": [1]}\nFEASIBILITY_PARTIAL {"runs": [1, \n'
        assert feas.parse_partial_line(out) == {"runs": [1]}

    def test_exit_0_with_only_a_partial_line_is_an_error_that_says_so(self) -> None:
        rec = feas.run_stage(
            "mlx_gen",
            "m",
            feas.parse_args(["--backend", "mlx"]),
            lambda: 1,
            popen=lambda *a, **k: _FakeProc('FEASIBILITY_PARTIAL {"runs": [1]}\n', "", 0),
            kill_group=lambda _p: None,
        )
        assert rec.outcome == "error" and rec.result == {"runs": [1]}
        assert "exited 0 without a finished result" in rec.note

    def test_a_kill_after_the_result_keeps_it_as_ok(self) -> None:
        rec = self._killed('FEASIBILITY_RESULT {"x": 1}\n', 47000, "mlx", 49152)
        assert rec.outcome == "ok" and rec.result == {"x": 1} and "teardown" in rec.note

    def test_metal_allocation_failure_is_oom(self) -> None:
        stderr = "RuntimeError: [metal::malloc] Attempting to allocate 40000000000 bytes which is greater than the maximum allowed buffer size"
        assert feas.classify_failure(stderr, timed_out=False) == "oom"

    def test_metal_command_buffer_abort_is_oom(self) -> None:
        stderr = (
            "libc++abi: terminating due to uncaught exception of type std::runtime_error: [METAL] Command buffer "
            "execution failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)\n"
        )
        assert feas.classify_failure(stderr, timed_out=False) == "oom"

    def _mlx_main(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, used: list[int], record: Any, *argv: str
    ) -> tuple[int, dict]:
        readings = iter(used)
        monkeypatch.setattr(feas, "query_mac", lambda: feas.GpuSnapshot("Apple M4 Pro", "macOS 26", used[0], 49152, 0))
        monkeypatch.setattr(feas, "mac_vm_stat", lambda: _vm(next(readings, used[-1]), swapouts=len(used)))
        monkeypatch.setattr(feas, "mac_model_servers", lambda: [])
        monkeypatch.setattr(feas, "run_stage", record)
        code = feas.main(["--backend", "mlx", "--out", str(tmp_path), "--baseline-settle-s", "0", *argv])
        return code, json.loads(next(tmp_path.glob("feasibility-*.json")).read_text())

    def test_stage_limit_tracks_the_starting_baseline(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        # Mac at 14 GB in use of 48: a stage must start within 4 GB of that, well under the 24 GB half-memory cap.
        ran: list[str] = []

        def record(stage: str, model: Any, args: Any, sample: Any, baseline_mib: Any = None, **_k: Any) -> Any:
            ran.append(stage)
            return feas.StageRecord(stage, model, "ok", 1.0, 30000, baseline_mib)

        argv = ("--stages", "mlx_env", "mlx_gen", "--models", "m1")
        # readings: settle before mlx_env, swap before/after it, then 20000 MiB left behind before mlx_gen
        code, report = self._mlx_main(monkeypatch, tmp_path, [14000, 14000, 14000, 20000], record, *argv)
        assert code == 1
        assert ran == ["mlx_env"] and report["stages"][1]["outcome"] == "gpu_busy"
        assert report["backend"] == "mlx" and report["settings"]["max_baseline_mib"] == 24576
        assert "18096" in report["stages"][1]["note"]  # min(24576, 14000 + 4096)

    def test_report_names_the_mac_device_and_its_memory_source(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        def record(stage: str, model: Any, args: Any, sample: Any, baseline_mib: Any = None, **kw: Any) -> Any:
            assert kw["total_mib"] == 49152  # the SIGKILL rule gets the machine's size on unified memory
            return feas.StageRecord(stage, model, "ok", 1.0, 15000, baseline_mib, result={"device_name": "M4 Pro"})

        code, report = self._mlx_main(monkeypatch, tmp_path, [9000], record, "--stages", "mlx_env", "mlx_gen")
        assert code == 0
        device = report["device"]
        assert device["index"] is None and device["wired_limit_mb"] == 0
        assert device["child_device_names"] == ["M4 Pro"]
        assert "vm_stat" in device["memory_source"] and "mlx_peak_mib" in device["memory_source"]
        assert report["settings"]["gen_ctx"] == [8192, 32768]

    def test_a_stage_that_swapped_says_so(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        counters = iter([_vm(9000, 100), _vm(9000, 400)])
        monkeypatch.setattr(feas, "mac_vm_stat", lambda: next(counters))
        monkeypatch.setattr(
            feas, "run_stage", lambda *a, **k: feas.StageRecord("mlx_lora", "m", "ok", 1.0, 40000, 9000)
        )
        rec = feas.run_mlx_stage("mlx_lora", "m", feas.parse_args(["--backend", "mlx"]), lambda: 1, 9000, 49152)
        assert rec.swap_delta == {"swapouts": 300, "pageouts": 0}
        assert "machine swapped out 300 pages" in rec.note
        assert rec.to_json()["swap_delta"] == {"swapouts": 300, "pageouts": 0}

    def test_a_failed_swap_reading_keeps_the_stage(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def broken() -> Any:
            raise feas.GpuQueryError("vm_stat failed: gone")

        monkeypatch.setattr(feas, "mac_vm_stat", broken)
        monkeypatch.setattr(
            feas, "run_stage", lambda *a, **k: feas.StageRecord("mlx_lora", "m", "ok", 1.0, 40000, 9000, note="n")
        )
        rec = feas.run_mlx_stage("mlx_lora", "m", feas.parse_args(["--backend", "mlx"]), lambda: 1, 9000, 49152)
        assert rec.outcome == "ok" and rec.swap_delta is None
        assert rec.note == "n; swap counters not read: vm_stat failed: gone"


# The MLX child stages, run against a fake mlx / mlx_lm with the real library's shapes: its tokenizer wrapper is
# NOT callable (the Hugging Face tokenizer sits in ``_tokenizer``), and generation stops at an end-of-sequence id.
class _HfTok:
    def __call__(self, text: str, add_special_tokens: bool = True) -> dict:
        return {"input_ids": text.split()}

    def decode(self, ids: list[str]) -> str:
        return " ".join(ids)

    def apply_chat_template(self, messages: list[dict], tokenize: bool = True, **_k: Any) -> Any:
        words = ["<user>", *messages[0]["content"].split(), "<assistant>"]
        return words if tokenize else " ".join(words)


class _TokWrapper:
    def __init__(self) -> None:
        self._tokenizer = _HfTok()
        self.eos_token_ids = {0}


class _Arr:
    def astype(self, _dtype: Any) -> _Arr:
        return self

    def __matmul__(self, _other: Any) -> _Arr:
        return self


# Every key mlx-lm 0.32's train_model reads; the ones the stage does not set come from CONFIG_DEFAULTS.
_TRAIN_MODEL_READS = (
    "model",  # read by the run header train_model prints
    "data",
    "seed",
    "num_layers",
    "fine_tune_type",
    "lora_parameters",
    "resume_adapter_file",
    "adapter_path",
    "batch_size",
    "iters",
    "val_batches",
    "steps_per_report",
    "steps_per_eval",
    "save_every",
    "max_seq_length",
    "grad_checkpoint",
    "grad_accumulation_steps",
    "lr_schedule",
    "learning_rate",
    "optimizer",
    "optimizer_config",
)
_LORA_DEFAULTS = {
    "seed": 0,
    "optimizer": "adam",
    "optimizer_config": {"adam": {}},
    "resume_adapter_file": None,
    "grad_accumulation_steps": 1,
    "lr_schedule": None,
}


@pytest.fixture
def fake_mlx(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    state: dict[str, Any] = {"fail_over_tokens": None, "trained": None}

    mx = types.ModuleType("mlx.core")
    mx.bfloat16 = "bf16"  # type: ignore[attr-defined]
    mx.random = types.SimpleNamespace(normal=lambda _shape: _Arr())  # type: ignore[attr-defined]
    mx.eval = lambda *_a: None  # type: ignore[attr-defined]
    mx.device_info = lambda: {  # type: ignore[attr-defined]
        "device_name": "Apple M4 Pro",
        "architecture": "applegpu_g16s",
        "memory_size": 48 * 2**30,
        "max_recommended_working_set_size": 36 * 2**30,
    }
    mx.reset_peak_memory = lambda: None  # type: ignore[attr-defined]
    mx.get_peak_memory = lambda: 6 * 2**30  # type: ignore[attr-defined]
    mx.clear_cache = lambda: None  # type: ignore[attr-defined]
    mlx = types.ModuleType("mlx")
    mlx.core = mx  # type: ignore[attr-defined]

    def stream_generate(_model: Any, tokenizer: Any, prompt: str, max_tokens: int, sampler: Any) -> Any:
        n_prompt = len(prompt.split())
        if state["fail_over_tokens"] is not None and n_prompt > state["fail_over_tokens"]:
            raise RuntimeError("[metal::malloc] Attempting to allocate too much")
        for i in range(1, max_tokens + 1):
            yield types.SimpleNamespace(
                prompt_tokens=n_prompt, prompt_tps=1000.0, generation_tokens=i, generation_tps=50.0
            )
            if i == 3 and tokenizer.eos_token_ids:
                return  # the model emitted an end-of-sequence token

    class TrainingCallback:
        def on_train_loss_report(self, train_info: dict) -> None:
            pass

    def load_dataset(ns: Any, _tok: Any) -> tuple[list, list, list]:
        rows = [json.loads(ln) for ln in (Path(ns.data) / "train.jsonl").read_text().splitlines()]
        return rows, rows[:2], []

    def train_model(ns: Any, model: Any, train: list, _valid: list, cb: Any) -> None:
        missing = [k for k in _TRAIN_MODEL_READS if not hasattr(ns, k)]
        assert not missing, f"train_model would fail on {missing}"
        state["trained"] = {"ns": ns, "rows": len(train), "text": train[0]["text"]}
        for it in range(1, ns.iters + 1):
            cb.on_train_loss_report(
                {"iteration": it, "train_loss": 1.0, "tokens_per_second": 100.0 * it, "peak_memory": 9.5}
            )

    modules = {
        "mlx": mlx,
        "mlx.core": mx,
        "mlx_lm": types.SimpleNamespace(
            load=lambda _p: (types.SimpleNamespace(layers=[0, 1, 2]), _TokWrapper()),
            stream_generate=stream_generate,
        ),
        "mlx_lm.sample_utils": types.SimpleNamespace(make_sampler=lambda temp: ("sampler", temp)),
        "mlx_lm.lora": types.SimpleNamespace(CONFIG_DEFAULTS=_LORA_DEFAULTS, train_model=train_model),
        "mlx_lm.tuner": types.ModuleType("mlx_lm.tuner"),
        "mlx_lm.tuner.callbacks": types.SimpleNamespace(TrainingCallback=TrainingCallback),
        "mlx_lm.tuner.datasets": types.SimpleNamespace(load_dataset=load_dataset),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(
        feas, "resolve_model", lambda _m, _r: {"path": str(tmp_path), "revision": "abc", "license": "apache-2.0"}
    )
    return state


def _child_args(stage: str) -> Any:
    return feas.parse_args(
        ["--backend", "mlx", "--_child", stage, "--_model", "m", "--ctx", "2048"]
        + ["--completion-tokens", "256", "--gen-ctx", "2048", "4096"]
    )


class TestMlxChildren:
    def test_env_reads_the_metal_device(self, fake_mlx: dict) -> None:
        out = feas.child_mlx_env(_child_args("mlx_env"))
        assert out["device_name"] == "Apple M4 Pro"
        assert (out["memory_mib"], out["max_recommended_working_set_mib"]) == (49152, 36864)

    def test_gen_decodes_the_full_completion_at_every_context(
        self, fake_mlx: dict, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert feas.run_child(_child_args("mlx_gen")) == 0
        out = capsys.readouterr().out
        assert sum(ln.startswith(feas.PARTIAL_PREFIX) for ln in out.splitlines()) == 2  # one per context
        assert sum(ln.startswith(feas.RESULT_PREFIX) for ln in out.splitlines()) == 1  # then the final one
        result = feas.parse_result_line(out)
        assert result is not None
        assert [r["ctx"] for r in result["runs"]] == [2048, 4096]
        assert all(r["generated_tokens"] == 256 for r in result["runs"])  # end-of-sequence was ignored
        assert result["runs"][0]["prompt_tokens"] + 256 <= 2048
        assert result["runs"][0]["mlx_peak_mib"] == 6144

    def test_gen_keeps_the_shorter_context_when_a_longer_one_fails(
        self, fake_mlx: dict, capsys: pytest.CaptureFixture[str]
    ) -> None:
        fake_mlx["fail_over_tokens"] = 2500
        with pytest.raises(RuntimeError, match="metal::malloc"):
            feas.run_child(_child_args("mlx_gen"))
        out = capsys.readouterr().out
        assert feas.parse_result_line(out) is None  # never a finished result
        partial = feas.parse_partial_line(out)
        assert partial is not None and [r["ctx"] for r in partial["runs"]] == [2048]

    def test_gen_refuses_a_rollout_that_stopped_early(self, fake_mlx: dict, monkeypatch: pytest.MonkeyPatch) -> None:
        # A library whose stop list cannot be cleared: the stage must not report a 3-token decode as a rollout.
        class _Stubborn(_TokWrapper):
            eos_token_ids = property(lambda _s: {0}, lambda _s, _v: None)  # type: ignore[assignment]

        monkeypatch.setattr(sys.modules["mlx_lm"], "load", lambda _p: (types.SimpleNamespace(layers=[0]), _Stubborn()))
        with pytest.raises(RuntimeError, match="generated 3 of 256"):
            feas.child_mlx_gen(_child_args("mlx_gen"))

    def test_lora_trains_every_layer_at_the_context(self, fake_mlx: dict) -> None:
        out = feas.child_mlx_lora(_child_args("mlx_lora"))
        trained = fake_mlx["trained"]
        assert trained["ns"].num_layers == 3 and trained["ns"].max_seq_length == 2048
        assert trained["ns"].grad_checkpoint is True and trained["ns"].optimizer == "adam"  # library defaults kept
        assert trained["rows"] == 8 and 0.9 * 1984 <= len(trained["text"].split()) <= 2048
        assert out["seq_tokens"] == len(trained["text"].split())
        assert out["iters"] == feas.MLX_LORA_ITERS and out["mlx_peak_mib"] == int(9.5e9 / 2**20)
        assert out["revision"] == "abc" and "path" not in out


class TestMlxMeasures:
    def test_rollout_split(self) -> None:
        # 7000-token prompt at 350 tok/s = 20 s; 1024 tokens at 12.8 tok/s = 80 s; prefill share 0.2
        assert feas.rollout_split(7000, 350.0, 1024, 12.8) == {
            "prefill_s": 20.0,
            "decode_s": 80.0,
            "prefill_share": 0.2,
        }

    @staticmethod
    def _report(it: int, tps: float, peak_gb: float) -> dict:
        # The dict mlx-lm 0.32 hands TrainingCallback.on_train_loss_report.
        return {
            "iteration": it,
            "train_loss": 2.0,
            "learning_rate": 1e-5,
            "iterations_per_second": 0.05,
            "tokens_per_second": tps,
            "trained_tokens": 2048 * it,
            "peak_memory": peak_gb,
        }

    def test_summarizes_mlx_lm_training_reports(self) -> None:
        reports = [self._report(1, 100.0, 1.0), self._report(2, 480.0, 2.0), self._report(3, 500.0, 1.5)]
        out = feas.summarize_lora_reports(reports)
        # iteration 1 (compile + warm-up) leaves the median; peak is the max, decimal GB to MiB.
        assert out["train_tokens_per_s_median"] == 500.0
        assert out["mlx_peak_mib"] == int(2.0e9 / 2**20)
        assert [r["iter"] for r in out["reports"]] == [1, 2, 3]

    def test_single_report_still_measures(self) -> None:
        assert feas.summarize_lora_reports([self._report(1, 90.0, 1.0)])["train_tokens_per_s_median"] == 90.0

    def test_no_reports_is_an_error_not_a_zero(self) -> None:
        with pytest.raises(RuntimeError, match="no iterations"):
            feas.summarize_lora_reports([])
