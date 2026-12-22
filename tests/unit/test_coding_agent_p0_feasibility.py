"""Tests for scripts/coding_agent_p0_feasibility.py: the GPU-free parent side (preflight, outcomes, report)."""

from __future__ import annotations

import getpass
import importlib.util
import json
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "coding_agent_p0_feasibility.py"
_spec = importlib.util.spec_from_file_location("coding_agent_p0_feasibility", _SCRIPT)
assert _spec is not None and _spec.loader is not None
feas = importlib.util.module_from_spec(_spec)
sys.modules["coding_agent_p0_feasibility"] = feas  # dataclasses resolve their module through sys.modules
_spec.loader.exec_module(feas)

IDLE = feas.GpuSnapshot("NVIDIA GeForce RTX 5080", "580", 600, 16303)


def _args(*argv: str) -> Any:
    return feas.parse_args(list(argv))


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
        with pytest.raises(feas.GpuBusyError, match="Stop the model server"):
            feas.preflight(feas.GpuSnapshot("RTX 5080", "580", 10240, 16303), max_baseline_mib=1500)

    def test_idle_gpu_passes(self) -> None:
        feas.preflight(IDLE, max_baseline_mib=1500)

    def test_main_returns_2_and_writes_nothing_when_busy(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setattr(feas, "query_gpu", lambda _i: feas.GpuSnapshot("RTX 5080", "580", 9000, 16303))
        assert feas.main(["--out", str(tmp_path)]) == 2
        assert list(tmp_path.iterdir()) == []

    def test_main_returns_3_when_gpu_unreadable(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        def broken(_i: int) -> Any:
            raise feas.GpuQueryError("nvidia-smi: not found")

        monkeypatch.setattr(feas, "query_gpu", broken)
        assert feas.main(["--out", str(tmp_path)]) == 3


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
        code = feas.main(["--out", str(tmp_path), *argv])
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
        assert report["gpu"]["baseline_used_mib"] == 600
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
        argv = ["--out", str(tmp_path), "--stages", "env", "sft", "--models", "m1", "--baseline-settle-s", "0"]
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
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
    )
    assert proc.stdout.strip() == "[]"
