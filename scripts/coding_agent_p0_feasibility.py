"""Feasibility check for the coding-agent line on one machine (plan: docs/plans/coding_agent_learning.md, P0).

The plan's hardware lines are rules of thumb that P0 measures: "the RTX 5080 does 4–8B QLoRA", "RL runs at 4–8B
on the 5080 with short context", "the M4 Pro (mlx-lm-lora) does SFT/DPO up to about 27B at 4-bit", and the Mac
Studio rule's "32B-class rollouts on the M4 Pro are prefill-bound past a share set in P0". This script measures
them on the machine itself, with one of two backends (``--backend``, chosen from the platform by default).

``cuda`` (a Linux or WSL2 box with an NVIDIA GPU):

1. ``env``: does this PyTorch build carry kernels for the GPU (Blackwell is ``sm_120``), and how fast is a bf16
   matmul?
2. ``vllm_gen``: does vLLM load a 4-bit base and generate G completions after a long prompt, and how fast?
3. ``sft``: peak GPU memory and tokens/s for a few QLoRA SFT steps at the target context (Unsloth).
4. ``grpo_hf`` / ``grpo_vllm``: peak GPU memory for two GRPO steps (TRL ``GRPOTrainer`` through Unsloth),
   generating with Hugging Face ``generate`` or with Unsloth's colocated vLLM engine.

``mlx`` (an Apple-silicon Mac):

1. ``mlx_env``: the Metal device's memory and recommended working set, and a bf16 matmul speed.
2. ``mlx_gen``: prefill and decode speed for one rollout at each ``--gen-ctx`` total context (mlx-lm), and the
   share of a rollout's time spent in prefill. The completion always runs to full length (end-of-sequence is
   ignored, as on cuda). The share is cold, single-turn, batch 1 and without a prompt cache, so it is an UPPER
   bound on what a cached agent turn spends in prefill.
3. ``mlx_lora``: peak memory and tokens/s for a few LoRA SFT steps at ``--ctx``, through mlx-lm's own LoRA trainer
   (every layer, gradient checkpointing). It measures SFT only: not DPO, and not the ``mlx-lm-lora`` package the
   plan names. ``--ctx`` defaults to 8192; the plan's long-context fit question needs a run at ``--ctx 32768``.

The default MLX models stop at Qwen3.8-27B (owner's choice, 2026-12-22), so the plan's 32B questions are answered
only for the nearest size. These are engineering numbers for the plan, never ledger rows, and no stage keeps
anything it trains.

**How it measures.** Each stage runs in its own subprocess, in its own process group; on ``cuda`` it is pinned to
the measured GPU (``CUDA_DEVICE_ORDER=PCI_BUS_ID`` and ``CUDA_VISIBLE_DEVICES=--gpu``, the numbering ``nvidia-smi``
uses). An out-of-memory error or a missing kernel in one stage cannot lose the others, and every process a stage
started is killed when it ends (vLLM runs its engine in a separate process). The parent samples device memory while
a stage runs and ``device_peak_mib`` is the device's WHOLE used memory, so it includes the baseline recorded for
that stage: the card's memory from ``nvidia-smi`` on ``cuda``; on ``mlx`` the whole machine's "Memory Used"
(anonymous less purgeable, plus wired and compressed pages; other programs count), with each stage also reporting
MLX's own allocator peak, the number to read for fit. The report's ``device.memory_source`` says which. On ``mlx``
each stage also records its swap-outs: unified memory swaps rather than failing, so a configuration that only fits
by swapping shows there, not as ``oom``. Where vLLM runs, it reserves a fixed share of the
card up front (``gpu_memory_utilization``, recorded), so its device peak shows that setting, not the model's need.
Unsloth's ``"unsloth"`` gradient checkpointing offloads activations to CPU memory; the CUDA SFT and GRPO numbers
include that saving.

Every stage ends in one typed outcome: ``ok``, ``oom`` (the configuration does not fit: a measurement; on ``mlx`` a
stage killed by SIGKILL counts here only when the sampled memory was nearly full, with a note), ``unsupported_arch`` (no kernel image for this
GPU), ``missing_dependency``, ``gpu_busy`` (memory had not returned to baseline before the stage, so it was not
run), ``timeout`` or ``error``. Failures are classified from the exception lines in the stage's stderr, not its
warnings.

**Before running.** The check refuses to start while another model server holds the device: on ``cuda`` when the
GPU already uses more than ``--max-baseline-mib`` (1500 by default), on ``mlx`` when a known model server process
is running or more than ``--max-baseline-mib`` (half the memory by default) is in use. Stop the model server first.
Before each stage, memory must be back under that limit and within ``--stage-slack-mib`` of the starting baseline.
Run it in its OWN virtual environment, never a Maxim environment, because unsloth, trl and vllm pin their own torch
builds. It needs nothing from Maxim except three standard-library-only helper files, which it loads from this
checkout by path::

    python3 -m venv ~/venvs/coding-agent-p0
    ~/venvs/coding-agent-p0/bin/pip install unsloth vllm      # cuda
    ~/venvs/coding-agent-p0/bin/pip install mlx-lm            # mlx
    ~/venvs/coding-agent-p0/bin/python scripts/coding_agent_p0_feasibility.py --out ~/coding-agent-p0

**The report** (``feasibility-<UTC stamp>.json``, rewritten after every stage) records the backend, the device,
driver or OS version, installed package versions, each model's resolved snapshot hash and licence tag, this
script's SHA-256 and the checkout's git hash and clean flag. Stage stderr is kept only as a redacted tail: the home
directory, the venv prefix, the cache directories, the Hugging Face token, the host name, the user name and IP
addresses (IPv4 and every IPv6 form) are replaced before it is stored. Each stage prints its model's snapshot hash
and licence before loading it, so even a stage that runs out of memory names the exact snapshot it tried.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import importlib.util
import ipaddress
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

_SCRIPTS = Path(__file__).resolve().parent
_REPO = _SCRIPTS.parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from _child_env import child_env  # noqa: E402  (loads src/maxim/utils/child_env.py by path)


def _load_by_path(name: str, relative: str) -> ModuleType:
    """Load one stdlib-only module of this checkout by its path, never through ``import maxim`` (#1593)."""
    spec = importlib.util.spec_from_file_location(name, _REPO / relative)
    if spec is None or spec.loader is None:  # pragma: no cover - the files ship with the repo
        raise ImportError(f"cannot load {relative}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_atomic_io = _load_by_path("_maxim_atomic_io_by_path", "src/maxim/utils/atomic_io.py")
_format_version = _load_by_path("_maxim_format_version_by_path", "src/maxim/utils/format_version.py")
atomic_write_json = _atomic_io.atomic_write_json
with_format_version = _format_version.with_format_version

REPORT_KIND = "coding_agent_p0_feasibility"

# Apache-2.0 bases only (plan CA9; each repo's licence tag checked 2026-12-22 and recorded per run). The bnb-4bit
# checkpoints load in Unsloth and in vLLM's bitsandbytes path; the MLX 4-bit builds in mlx-lm.
BACKENDS = ("cuda", "mlx")
DEFAULT_MODELS = {
    "cuda": ("unsloth/Qwen3-4B-unsloth-bnb-4bit", "unsloth/Qwen3-8B-unsloth-bnb-4bit"),
    "mlx": ("mlx-community/Qwen3-8B-4bit", "mlx-community/Qwen3-14B-4bit", "mlx-community/Qwen3.8-27B-4bit"),
}
DEFAULT_STAGES = {
    "cuda": ("env", "vllm_gen", "sft", "grpo_hf", "grpo_vllm"),
    "mlx": ("mlx_env", "mlx_gen", "mlx_lora"),
}
ALL_STAGES = DEFAULT_STAGES["cuda"] + DEFAULT_STAGES["mlx"]
PER_MODEL_STAGES = frozenset({"vllm_gen", "sft", "grpo_hf", "grpo_vllm", "mlx_gen", "mlx_lora"})
DEFAULT_MAX_BASELINE_MIB_CUDA = 1500
DEFAULT_STAGE_SLACK_MIB = 4096
MLX_LORA_ITERS = 6
# Model servers that must not share the machine with the check, matched against each process's command line only
# where a program sits (the start of the line or the end of a path) or after ``-m``, so an editor open on
# ``ollama-setup.md``, a ``tail ~/.ollama/...`` or a ``grep mlx_lm.server`` does not count. ``llama_cpp.server`` is the server Maxim itself starts.
MODEL_SERVERS: dict[str, re.Pattern[str]] = {
    name: re.compile(pattern)
    for name, pattern in (
        ("llama-server", r"(?:^|/)llama-server(?=\s|$)"),
        ("llama_cpp.server", r"(?:^|\s)-m\s+llama_cpp\.server(?=\s|$)"),
        ("ollama", r"(?:^|/)ollama\s+(?:serve|runner)(?=\s|$)"),
        ("LM Studio", r"/LM Studio(?=\s|$)"),
        ("mlx_lm.server", r"(?:^|/|-m\s+)mlx_lm(?:\.server|\s+server)(?=\s|$)"),
        ("vllm", r"(?:^|/)vllm\s+serve(?=\s|$)|(?:^|\s)-m\s+vllm\.entrypoints\.\S+"),
    )
}
# On unified memory a SIGKILL counts as ``oom`` only when the sampled peak shows the machine was this full.
SIGKILL_OOM_SHARE = 0.85
RESULT_PREFIX = "FEASIBILITY_RESULT "
# A stage that measures in steps prints what it has so far on this prefix; only RESULT_PREFIX means it finished.
PARTIAL_PREFIX = "FEASIBILITY_PARTIAL "
IDENTITY_PREFIX = "FEASIBILITY_IDENTITY "
BASELINE_SETTLE_S = 30.0
PACKAGES = (
    "torch",
    "unsloth",
    "unsloth_zoo",
    "trl",
    "transformers",
    "peft",
    "bitsandbytes",
    "vllm",
    "accelerate",
    "datasets",
    "huggingface_hub",
    "triton",
    "xformers",
    "flash_attn",
    "mlx",
    "mlx-lm",
    "mlx-metal",
)
VLLM_GEN_MEMORY_UTILIZATION = 0.85
GRPO_VLLM_MEMORY_UTILIZATION = 0.55
# GRPOConfig keys whose loss would silently measure a different configuration.
GRPO_LOAD_BEARING = frozenset({"use_vllm", "num_generations", "max_completion_length", "per_device_train_batch_size"})

OUTCOMES = ("ok", "oom", "unsupported_arch", "missing_dependency", "gpu_busy", "timeout", "error")

# Matched against a failed stage's exception lines, in order; the first match names the outcome.
_FAILURE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "oom",
        (
            "CUDA out of memory",
            "OutOfMemoryError",
            "out of memory",
            "CUBLAS_STATUS_ALLOC_FAILED",
            "No available memory for the cache blocks",
            "larger than the maximum number of tokens that can be stored in KV cache",
            "[metal::malloc]",
            "Insufficient Memory",
            "kIOGPUCommandBufferCallbackErrorOutOfMemory",
            "maximum allowed buffer size",
        ),
    ),
    (
        "unsupported_arch",
        (
            "no kernel image is available",
            "not compatible with the current PyTorch installation",
            "Unsupported GPU architecture",
            "sm_120 is not",
        ),
    ),
    ("missing_dependency", ("ModuleNotFoundError", "No module named")),
)
# A Python exception line: "pkg.SomeError: message" (warnings are deliberately not matched), or the C++ runtime's
# abort line, which is how MLX reports a Metal command buffer that ran out of memory (the process then gets SIGABRT).
_EXCEPTION_LINE = re.compile(
    r"^\s*(?:(?:[A-Za-z_][\w.]*\.)?[A-Za-z_]\w*(?:Error|Exception|Exit)\b(?::|$)|libc\+\+abi: terminating)"
)


# --------------------------------------------------------------------------------------------------------------
# Parent side: preflight, sampling, stage runner, redaction, report
# --------------------------------------------------------------------------------------------------------------


class GpuBusyError(RuntimeError):
    """The device already holds more memory than ``--max-baseline-mib``, or a model server is running."""


class GpuQueryError(RuntimeError):
    """``nvidia-smi`` (or, on a Mac, ``sysctl``/``vm_stat``/``ps``) is missing, failed, or printed a value this
    script cannot read."""


@dataclass
class GpuSnapshot:
    name: str
    driver: str
    used_mib: int
    total_mib: int
    wired_limit_mb: int | None = None  # mlx only: ``iogpu.wired_limit_mb`` (0 means the macOS default)


def parse_gpu_query(text: str) -> GpuSnapshot:
    """Parse one line of ``nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total``."""
    line = next((ln for ln in text.splitlines() if ln.strip()), "")
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != 4:
        raise ValueError(f"unexpected nvidia-smi output: {text!r}")
    return GpuSnapshot(name=parts[0], driver=parts[1], used_mib=int(parts[2]), total_mib=int(parts[3]))


def query_gpu(gpu_index: int, runner: Callable[..., Any] = subprocess.run) -> GpuSnapshot:
    try:
        proc = runner(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=name,driver_version,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
            env=child_env(),
        )
        return parse_gpu_query(proc.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise GpuQueryError(f"nvidia-smi query failed: {exc}") from exc


def _run_text(argv: list[str], runner: Callable[..., Any]) -> str:
    proc = runner(argv, capture_output=True, text=True, check=True, timeout=30, env=child_env())
    return str(proc.stdout)


@dataclass
class VmStat:
    """One ``vm_stat`` reading: memory in use (MiB) and the cumulative swap-out and page-out counters (pages)."""

    used_mib: int
    swapouts: int
    pageouts: int


def parse_vm_stat(text: str) -> VmStat:
    """Memory in use as Activity Monitor's "Memory Used": anonymous pages less purgeable ones, plus wired and
    compressor-occupied pages. File-backed pages (the disk cache, model weights read from disk) are left out,
    because macOS frees them on demand; counting them would call the machine busy after every model load."""
    page = re.search(r"page size of (\d+) bytes", text)
    if page is None:
        raise ValueError(f"unexpected vm_stat output: {text[:80]!r}")
    counts: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r'^"?([A-Za-z][^:"]*?)"?:\s+(\d+)\.?$', line.strip())
        if m:
            counts[m.group(1)] = int(m.group(2))
    try:
        pages = (
            counts["Anonymous pages"]
            - counts["Pages purgeable"]
            + counts["Pages wired down"]
            + counts["Pages occupied by compressor"]
        )
        return VmStat(pages * int(page.group(1)) // 2**20, counts["Swapouts"], counts["Pageouts"])
    except KeyError as exc:
        raise ValueError(f"vm_stat output lacks {exc}") from exc


def mac_vm_stat(runner: Callable[..., Any] = subprocess.run) -> VmStat:
    try:
        return parse_vm_stat(_run_text(["vm_stat"], runner))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise GpuQueryError(f"vm_stat failed: {exc}") from exc


def query_mac(runner: Callable[..., Any] = subprocess.run) -> GpuSnapshot:
    """The Mac's unified memory, as one device: chip name, macOS version, used and total MiB, GPU wired limit."""
    try:
        total = int(_run_text(["sysctl", "-n", "hw.memsize"], runner).strip()) // 2**20
        name = _run_text(["sysctl", "-n", "machdep.cpu.brand_string"], runner).strip()
        wired_limit = int(_run_text(["sysctl", "-n", "iogpu.wired_limit_mb"], runner).strip())
        version = _run_text(["sw_vers", "-productVersion"], runner).strip()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise GpuQueryError(f"memory query failed: {exc}") from exc
    used = mac_vm_stat(runner).used_mib
    return GpuSnapshot(name=name, driver=f"macOS {version}", used_mib=used, total_mib=total, wired_limit_mb=wired_limit)


def query_device(args: argparse.Namespace) -> GpuSnapshot:
    return query_mac() if args.backend == "mlx" else query_gpu(args.gpu)


def device_used_mib(args: argparse.Namespace) -> int:
    """One memory reading for the sampler: on a Mac only ``vm_stat`` changes, so only it runs."""
    return mac_vm_stat().used_mib if args.backend == "mlx" else query_gpu(args.gpu).used_mib


def running_model_servers(ps_output: str, own_pid: int | None = None) -> list[str]:
    """The known model servers in ``ps -axo pid=,command=`` output (this process excluded)."""
    found = []
    for line in ps_output.splitlines():
        pid, _, command = line.strip().partition(" ")
        if own_pid is not None and pid == str(own_pid):
            continue
        found.extend(name for name, pattern in MODEL_SERVERS.items() if pattern.search(command.strip()))
    return sorted(set(found))


def mac_model_servers(runner: Callable[..., Any] = subprocess.run) -> list[str]:
    try:
        return running_model_servers(_run_text(["ps", "-axo", "pid=,command="], runner), os.getpid())
    except (OSError, subprocess.SubprocessError) as exc:
        raise GpuQueryError(f"process list failed: {exc}") from exc


def preflight(snapshot: GpuSnapshot, max_baseline_mib: int) -> None:
    """Refuse a busy device: a co-located model server would contend for memory and skew every number."""
    if snapshot.used_mib > max_baseline_mib:
        raise GpuBusyError(
            f"the device already uses {snapshot.used_mib} MiB of {snapshot.total_mib} (limit {max_baseline_mib}). "
            "Stop any model server (llama-server, Ollama, LM Studio, vLLM) and other GPU work, then run again; if "
            "this is the machine's ordinary use, raise the limit with --max-baseline-mib."
        )


class PeakSampler:
    """Samples the GPU's used memory on a thread and keeps the peak (MiB), the sample count and the failures."""

    def __init__(self, sample: Callable[[], int], interval_s: float = 0.5) -> None:
        self._sample = sample
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.peak_mib: int | None = None
        self.samples = 0
        self.sample_errors = 0

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                value = self._sample()
            except (OSError, ValueError, subprocess.SubprocessError, GpuQueryError):
                self.sample_errors += 1
            else:
                self.samples += 1
                self.peak_mib = value if self.peak_mib is None else max(self.peak_mib, value)
            self._stop.wait(self._interval_s)

    def __enter__(self) -> PeakSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=10)


def exception_lines(stderr: str) -> list[str]:
    return [ln for ln in stderr.splitlines() if _EXCEPTION_LINE.match(ln)]


def classify_failure(stderr: str, timed_out: bool) -> str:
    """Name the outcome of a stage that did not finish ``ok``, from its exception lines only.

    Library warnings (an optional ``flash_attn`` that is missing, a hint about memory) are not exceptions and
    cannot decide the outcome. vLLM's engine reports the root cause in an earlier exception than the one the
    parent re-raises, so every exception line is considered, ``oom`` first.
    """
    if timed_out:
        return "timeout"
    lines = "\n".join(exception_lines(stderr))
    for outcome, needles in _FAILURE_PATTERNS:
        if any(n in lines for n in needles):
            return outcome
    return "error"


def _finite(value: Any) -> Any:
    """NaN and infinities become None, so the report stays valid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    return value


def parse_result_line(stdout: str) -> dict[str, Any] | None:
    """Return the payload of the LAST result line a stage printed, or None. Raises ValueError if it is malformed."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            payload = json.loads(line[len(RESULT_PREFIX) :])
            if not isinstance(payload, dict):
                raise ValueError("stage result is not a JSON object")
            return _finite(payload)
    return None


def parse_partial_line(stdout: str) -> dict[str, Any] | None:
    """The last well-formed partial result a stage printed (it did not finish), or None.

    A line cut short by a kill mid-write is skipped, so the steps an earlier line recorded survive."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(PARTIAL_PREFIX):
            try:
                payload = json.loads(line[len(PARTIAL_PREFIX) :])
            except ValueError:
                continue
            if isinstance(payload, dict):
                return _finite(payload)
    return None


def parse_identity_line(stdout: str) -> dict[str, Any]:
    """The model identity a stage printed before its work began; present even when the stage then failed."""
    for line in stdout.splitlines():
        if line.startswith(IDENTITY_PREFIX):
            try:
                payload = json.loads(line[len(IDENTITY_PREFIX) :])
            except ValueError:
                return {"malformed": True}
            return payload if isinstance(payload, dict) else {"malformed": True}
    return {}


_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
# Any run of hex digits, colons and dots with at least two colons: a candidate IPv6 address (compressed ``::``,
# zoned ``%eth0`` and bracketed forms included). Only candidates that ``ipaddress`` accepts are replaced, so a clock
# time such as 12:30:45 is left alone.
_IPV6_CANDIDATE = re.compile(r"(?<![\w:])\[?[0-9A-Fa-f]*:[0-9A-Fa-f:.]*:[0-9A-Fa-f.]*(?:%[\w.]+)?\]?(?!\w)")
# Paths a cache or token may sit at, outside the home directory.
_PATH_ENV = (
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "VLLM_CACHE_ROOT",
    "TRITON_CACHE_DIR",
    "XDG_CACHE_HOME",
    "TORCH_HOME",
)
_SECRET_ENV = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def _user_name() -> str | None:
    try:
        return getpass.getuser()
    except (KeyError, OSError):  # a container uid with no passwd entry and no USER/LOGNAME
        return None


def redaction_pairs(environ: Mapping[str, str] | None = None) -> list[tuple[str, str]]:
    """The identifying strings to scrub from stderr, longest first, with their placeholders."""
    env = os.environ if environ is None else environ
    candidates: list[tuple[str | None, str]] = [(env.get(k), "<secret>") for k in _SECRET_ENV]
    candidates += [(env.get(k), "<cache>") for k in _PATH_ENV]
    candidates += [
        (sys.prefix, "<venv>"),
        (str(_REPO), "<repo>"),
        (str(Path.home()), "<home>"),
        (socket.gethostname(), "<host>"),
        (_user_name(), "<user>"),
    ]
    pairs = [(value, label) for value, label in candidates if value and len(value) >= 3]
    return sorted(pairs, key=lambda p: len(p[0]), reverse=True)


def _is_ipv6(token: str) -> bool:
    try:
        ipaddress.IPv6Address(token.strip("[]").split("%", 1)[0])
    except ValueError:
        return False
    return True


def _redact_ipv6(match: re.Match[str]) -> str:
    """Replace a candidate that is an IPv6 address, keeping punctuation that only followed it ("::5: refused")."""
    token = match.group(0)
    core, suffix = token, ""
    while True:
        if _is_ipv6(core):
            return "<ip>" + suffix
        if not core or core[-1] not in ":.":
            return token
        core, suffix = core[:-1], core[-1] + suffix


def redact(text: str, pairs: list[tuple[str, str]]) -> str:
    for value, label in pairs:
        text = text.replace(value, label)
    text = _IPV6_CANDIDATE.sub(_redact_ipv6, text)
    return _IPV4.sub("<ip>", text)


@dataclass
class StageRecord:
    stage: str
    model: str | None
    outcome: str
    seconds: float
    device_peak_mib: int | None
    baseline_mib: int | None = None
    samples: int = 0
    sample_errors: int = 0
    result: dict[str, Any] = field(default_factory=dict)
    stderr_tail: str = ""
    note: str = ""
    model_identity: dict[str, Any] = field(default_factory=dict)
    # mlx only: swap-outs and page-outs (pages) during the stage. Unified memory swaps rather than failing, so a
    # configuration that "fits" only by swapping shows here, not as ``oom``.
    swap_delta: dict[str, int] | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "model": self.model,
            "outcome": self.outcome,
            "seconds": round(self.seconds, 1),
            "device_peak_mib": self.device_peak_mib,
            "baseline_mib": self.baseline_mib,
            "samples": self.samples,
            "sample_errors": self.sample_errors,
            "result": self.result,
            "stderr_tail": self.stderr_tail,
            "note": self.note,
            "model_identity": self.model_identity,
            "swap_delta": self.swap_delta,
        }


def stage_command(stage: str, model: str | None, args: argparse.Namespace) -> list[str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_child",
        stage,
        "--ctx",
        str(args.ctx),
        "--completion-tokens",
        str(args.completion_tokens),
        "--generations",
        str(args.generations),
        "--lora-rank",
        str(args.lora_rank),
        "--revision",
        args.revision,
        "--backend",
        args.backend,
        "--gen-ctx",
        *[str(c) for c in args.gen_ctx],
    ]
    if model is not None:
        cmd += ["--_model", model]
    return cmd


def _kill_group(proc: Any) -> None:
    """Kill the stage and every process it started (its own session), so none keeps GPU memory.

    ``os.killpg(0, ...)`` would signal the CALLER's own group, so a pid that is not a real child is refused.
    """
    if not isinstance(proc.pid, int) or proc.pid <= 0:
        raise ValueError(f"refusing to signal process group {proc.pid!r}")
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def run_stage(
    stage: str,
    model: str | None,
    args: argparse.Namespace,
    sample: Callable[[], int],
    popen: Callable[..., Any] = subprocess.Popen,
    baseline_mib: int | None = None,
    kill_group: Callable[[Any], None] | None = None,
    total_mib: int | None = None,
) -> StageRecord:
    """Run one stage in its own child process group (pinned to ``--gpu`` on cuda), sampling peak device memory.

    ``total_mib`` (given on unified memory only) lets a SIGKILL count as ``oom`` when the sampled peak shows the
    machine was nearly full; any other SIGKILL is an ``error``, since an operator or a container may have sent it.
    """
    if args.backend == "cuda":
        env = child_env(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(args.gpu))
    else:
        env = child_env()
    start = time.monotonic()
    timed_out = False
    with PeakSampler(sample) as sampler:
        proc = popen(
            stage_command(stage, model, args),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=args.stage_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            (kill_group or _kill_group)(proc)
            try:
                stdout, stderr = proc.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                stdout, stderr = "", "parent: the stage's pipes stayed open after the kill"
        else:
            # vLLM's engine runs in a grandchild that can outlive a clean exit and keep GPU memory.
            (kill_group or _kill_group)(proc)
    seconds = time.monotonic() - start
    stdout, stderr = stdout or "", stderr or ""
    tail = redact("\n".join(stderr.splitlines()[-25:]), redaction_pairs())
    note = ""
    try:
        result = parse_result_line(stdout)
    except ValueError as exc:
        result, note = None, f"malformed result line: {exc}"
    if result is not None and proc.returncode == 0 and not timed_out:
        outcome = "ok"
        if classify_failure(stderr, timed_out=False) == "oom":
            note = "ok, but an out-of-memory exception was raised and caught along the way"
    elif not timed_out and not note and proc.returncode == -signal.SIGKILL:
        outcome, note = sigkill_outcome(result is not None, sampler.peak_mib, total_mib)
    else:
        outcome = "error" if note else classify_failure(stderr, timed_out)
        if timed_out and result is not None:
            note = "timed out AFTER printing its result (kept); likely a teardown hang"
    if result is None and outcome != "ok":
        # Steps measured before the failure are kept; the outcome above was decided without them.
        result = parse_partial_line(stdout)
        if result is not None:
            finished = " (it exited 0 without a finished result)" if proc.returncode == 0 and not timed_out else ""
            note = (note + "; " if note else "") + f"partial result kept: the stage did not finish{finished}"
    return StageRecord(
        stage,
        model,
        outcome,
        seconds,
        sampler.peak_mib,
        baseline_mib,
        sampler.samples,
        sampler.sample_errors,
        result or {},
        tail,
        note,
        parse_identity_line(stdout),
    )


def sigkill_outcome(printed_result: bool, peak_mib: int | None, total_mib: int | None) -> tuple[str, str]:
    """Outcome of a stage that ended by SIGKILL, which nothing in this script sends before a stage ends."""
    if printed_result:
        return "ok", "killed (SIGKILL) AFTER printing its result (kept); the kill came in teardown"
    if total_mib is not None and peak_mib is not None and peak_mib >= SIGKILL_OOM_SHARE * total_mib:
        return "oom", f"killed (SIGKILL) with memory at {peak_mib} of {total_mib} MiB: the system's memory kill"
    return "error", (
        f"killed (SIGKILL) without the sampled memory showing pressure (peak {peak_mib} of {total_mib} MiB); "
        "on Linux check dmesg for the OOM killer, otherwise something outside the check sent it"
    )


def plan_runs(stages: tuple[str, ...], models: tuple[str, ...]) -> list[tuple[str, str | None]]:
    runs: list[tuple[str, str | None]] = []
    for stage in stages:
        if stage not in ALL_STAGES:
            raise ValueError(f"unknown stage {stage!r}; known: {', '.join(ALL_STAGES)}")
        if stage in PER_MODEL_STAGES:
            runs.extend((stage, m) for m in models)
        else:
            runs.append((stage, None))
    return runs


def package_versions() -> dict[str, str | None]:
    """Installed versions in THIS interpreter (the same venv every stage runs in), read without importing them."""
    from importlib import metadata

    out: dict[str, str | None] = {}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _git(*argv: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(_REPO), *argv], capture_output=True, text=True, check=True, timeout=10, env=child_env()
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout


# What ``device_peak_mib`` and ``baseline_mib`` measure on each backend, and which stage field is the fit number.
MEMORY_SOURCE = {
    "cuda": "nvidia-smi memory.used of the measured GPU (the card only); fit: each stage's torch_peak_* fields",
    "mlx": "vm_stat Memory Used of the WHOLE machine (anonymous - purgeable + wired + compressed), sampled every "
    "0.5 s, so other programs count; fit: each stage's mlx_peak_mib (MLX's own allocator peak)",
}


def build_report(
    snapshot: GpuSnapshot, args: argparse.Namespace, records: list[StageRecord], started: datetime
) -> dict[str, Any]:
    script = Path(__file__).resolve()
    head = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    device_names = {r.result.get("device_name") for r in records if r.stage in ("env", "mlx_env") and r.outcome == "ok"}
    return with_format_version(
        {
            "kind": REPORT_KIND,
            "started_utc": started.isoformat(),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
            "git_hash": head.strip() if head else None,
            "git_clean": None if status is None else status.strip() == "",
            "python": sys.version.split()[0],
            "packages": package_versions(),
            "backend": args.backend,
            "device": {
                "name": snapshot.name,
                "driver": snapshot.driver,
                "total_mib": snapshot.total_mib,
                "baseline_used_mib": snapshot.used_mib,
                "index": args.gpu if args.backend == "cuda" else None,
                "wired_limit_mb": snapshot.wired_limit_mb,
                "child_device_names": sorted(n for n in device_names if n),
                "memory_source": MEMORY_SOURCE[args.backend],
            },
            "device_peak_includes_baseline": True,
            "settings": {
                "ctx": args.ctx,
                "completion_tokens": args.completion_tokens,
                "generations": args.generations,
                "lora_rank": args.lora_rank,
                "revision": args.revision,
                "gen_ctx": list(args.gen_ctx) if "mlx_gen" in args.stages else None,
                "max_baseline_mib": args.max_baseline_mib,
                "stage_slack_mib": args.stage_slack_mib,
                "stage_timeout_s": args.stage_timeout,
                "baseline_settle_s": args.baseline_settle_s,
                "vllm_gen_memory_utilization": VLLM_GEN_MEMORY_UTILIZATION,
                "grpo_vllm_memory_utilization": GRPO_VLLM_MEMORY_UTILIZATION,
            },
            "stages": [r.to_json() for r in records],
        }
    )


def settled_baseline(
    sample: Callable[[], int],
    limit_mib: int,
    settle_s: float = BASELINE_SETTLE_S,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """GPU memory in use before a stage, polled while the driver frees the previous stage's memory.

    Returns the first reading at or under ``limit_mib``, or the last reading once ``settle_s`` has passed. A
    failed reading is retried within the same window; if every reading fails, the last error is raised.
    """
    deadline = time.monotonic() + settle_s
    last: int | None = None
    while True:
        try:
            last = sample()
        except GpuQueryError:
            if time.monotonic() >= deadline:
                if last is None:
                    raise
                return last
        else:
            if last <= limit_mib or time.monotonic() >= deadline:
                return last
        sleep(1.0)


def run_mlx_stage(
    stage: str, model: str | None, args: argparse.Namespace, sample: Callable[[], int], baseline: int, total_mib: int
) -> StageRecord:
    """``run_stage`` on unified memory, with the swap counters read around it."""
    failure = ""
    try:
        before: VmStat | None = mac_vm_stat()
    except GpuQueryError as exc:
        before, failure = None, str(exc)
    record = run_stage(stage, model, args, sample, baseline_mib=baseline, total_mib=total_mib)
    try:
        after = mac_vm_stat()
    except GpuQueryError as exc:
        before, failure = None, str(exc)
    notes = [record.note] if record.note else []
    if before is None:
        # The stage's own measurement stands; only the swap reading is missing, and the report says so.
        notes.append(f"swap counters not read: {failure}")
    else:
        record.swap_delta = {"swapouts": after.swapouts - before.swapouts, "pageouts": after.pageouts - before.pageouts}
        if record.swap_delta["swapouts"] > 0:
            notes.append(
                f"the machine swapped out {record.swap_delta['swapouts']} pages during the stage (a machine-wide "
                "counter): the fit may not be clean"
            )
    record.note = "; ".join(notes)
    return record


def run_all(args: argparse.Namespace) -> int:
    started = datetime.now(timezone.utc)
    snapshot = query_device(args)
    if args.max_baseline_mib is None:
        args.max_baseline_mib = DEFAULT_MAX_BASELINE_MIB_CUDA if args.backend == "cuda" else snapshot.total_mib // 2
    if args.backend == "mlx":
        servers = mac_model_servers()
        if servers:
            raise GpuBusyError(f"model server(s) running: {', '.join(servers)}. Stop them, then run again.")
    preflight(snapshot, args.max_baseline_mib)
    # Before each stage, memory must be back near where the run started, so no stage measures on top of another.
    stage_limit = min(args.max_baseline_mib, snapshot.used_mib + args.stage_slack_mib)
    runs = plan_runs(tuple(args.stages), tuple(args.models))
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"feasibility-{started.strftime('%Y%m%dT%H%M%SZ')}.json"
    records: list[StageRecord] = []

    def sample() -> int:
        return device_used_mib(args)

    for stage, model in runs:
        label = f"{stage}{' ' + model if model else ''}"
        baseline = settled_baseline(sample, stage_limit, settle_s=args.baseline_settle_s)
        if baseline > stage_limit:
            # A stage (or something else) left memory behind: measuring on top of it would be wrong.
            record = StageRecord(
                stage,
                model,
                "gpu_busy",
                0.0,
                None,
                baseline,
                note=f"{baseline} MiB in use before the stage (limit {stage_limit})",
            )
        else:
            print(f"[feasibility] {label} ...", flush=True)
            if args.backend == "mlx":
                record = run_mlx_stage(stage, model, args, sample, baseline, snapshot.total_mib)
            else:
                record = run_stage(stage, model, args, sample, baseline_mib=baseline)
        records.append(record)
        print(
            f"[feasibility]   {label} -> {record.outcome} in {record.seconds:.0f}s, "
            f"device peak {record.device_peak_mib} MiB {record.note}",
            flush=True,
        )
        # Written after every stage, so an interrupted check keeps what it measured.
        atomic_write_json(str(path), build_report(snapshot, args, records, started))
    print(f"[feasibility] report: {path}")
    return 0 if all(r.outcome in ("ok", "oom") for r in records) else 1


# --------------------------------------------------------------------------------------------------------------
# Child side: one stage, one finished result line (mlx_gen also prints partial lines as it goes). Heavy imports
# live here only.
# --------------------------------------------------------------------------------------------------------------

_FILLER = (
    "def handle(request, session):\n"
    '    """Validate the request, load the record, apply the change and return the new state."""\n'
    "    record = session.get(request.record_id)\n"
    "    if record is None:\n"
    "        raise KeyError(request.record_id)\n"
    "    record.update(request.changes)\n"
    "    session.commit()\n"
    "    return record.to_dict()\n\n"
)


def long_prompt(tokenizer: Any, n_tokens: int) -> str:
    """A code-like prompt of about ``n_tokens`` tokens; stages record the length the tokenizer actually saw."""
    ids: list[int] = []
    while len(ids) < n_tokens:
        ids.extend(tokenizer(_FILLER, add_special_tokens=False)["input_ids"])
    return "Review this module and propose one fix.\n\n" + tokenizer.decode(ids[:n_tokens])


def chat_prompt_tokens(tokenizer: Any, text: str) -> int:
    """Tokens in ``text`` once wrapped in the model's chat template, as the trainer and server see it."""
    out = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True, return_dict=False
    )
    # Some versions return a BatchEncoding (a Mapping) whatever return_dict says; its len() is its key count.
    ids = out["input_ids"] if isinstance(out, Mapping) else out
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return len(ids)


def check_prompt_length(measured: int, requested: int, ctx: int, completion_tokens: int) -> None:
    """Refuse a prompt that would measure another configuration: far short of the request, or one that leaves no
    room for the full completion inside ``ctx``."""
    if measured < 0.9 * requested or measured + completion_tokens > ctx:
        raise RuntimeError(
            f"prompt is {measured} tokens (requested about {requested}, completion {completion_tokens}, "
            f"ctx {ctx}): the length check failed"
        )


def filter_kwargs(cls: Any, wanted: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Keep the kwargs ``cls`` accepts (a dataclass config such as GRPOConfig); report the dropped names."""
    fields = getattr(cls, "__dataclass_fields__", None)
    if fields is None:
        return dict(wanted), []
    kept = {k: v for k, v in wanted.items() if k in fields}
    return kept, sorted(set(wanted) - set(kept))


def resolve_model(model_id: str, revision: str) -> dict[str, Any]:
    """Download (or reuse) the exact snapshot; return its local path, commit hash and licence tag."""
    from huggingface_hub import HfApi, snapshot_download

    local = snapshot_download(model_id, revision=revision)
    info = HfApi().model_info(model_id, revision=revision)
    card = getattr(info, "card_data", None)
    licence = card.get("license") if card is not None else None
    resolved = {"path": local, "revision": info.sha, "license": licence}
    # Printed before any loading, so a stage that later runs out of memory still names its exact snapshot.
    print(IDENTITY_PREFIX + json.dumps(_public(resolved)), flush=True)
    return resolved


def _cuda_peak_reset() -> None:
    import torch

    torch.cuda.reset_peak_memory_stats()


def _cuda_peak() -> dict[str, int]:
    import torch

    torch.cuda.synchronize()
    return {
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() // 2**20,
        "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() // 2**20,
    }


def child_env_stage(_args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    arch_list = torch.cuda.get_arch_list()
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):  # warm-up
        a @ a
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(20):
        a @ a
    torch.cuda.synchronize()
    return {
        "torch_cuda": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0),
        "capability": arch,
        "torch_arch_list": arch_list,
        "arch_in_build": arch in arch_list,
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "bf16_matmul_tflops": round(20 * 2 * 4096**3 / (time.perf_counter() - start) / 1e12, 1),
    }


def _load_unsloth(args: argparse.Namespace, model_path: str, *, fast_inference: bool) -> tuple[Any, Any]:
    from unsloth import FastLanguageModel  # must import before trl/transformers so its patches apply

    kwargs: dict[str, Any] = {"model_name": model_path, "max_seq_length": args.ctx, "load_in_4bit": True}
    if fast_inference:
        kwargs.update(
            fast_inference=True, max_lora_rank=args.lora_rank, gpu_memory_utilization=GRPO_VLLM_MEMORY_UTILIZATION
        )
    model, tokenizer = FastLanguageModel.from_pretrained(**kwargs)
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        lora_alpha=args.lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=0,
    )
    return model, tokenizer


def _public(resolved: dict[str, Any]) -> dict[str, Any]:
    """The model identity for the report: never the local path."""
    return {"revision": resolved["revision"], "license": resolved["license"]}


def child_sft(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    resolved = resolve_model(args._model, args.revision)
    model, tokenizer = _load_unsloth(args, resolved["path"], fast_inference=False)
    text = long_prompt(tokenizer, args.ctx - 64)
    batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.ctx).to("cuda")
    batch["labels"] = batch["input_ids"].clone()
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    model.train()

    def step() -> float:
        loss = model(**batch).loss
        loss.backward()
        optim.step()
        optim.zero_grad(set_to_none=True)
        return float(loss)

    _cuda_peak_reset()
    step()  # warm-up: compile and first allocation, counted in the peak but not in the timing
    torch.cuda.synchronize()
    timed_steps = 3
    start = time.perf_counter()
    for _ in range(timed_steps):
        loss = step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    seq = int(batch["input_ids"].shape[1])
    return {
        **_public(resolved),
        **_cuda_peak(),
        "seq_tokens": seq,
        "timed_steps": timed_steps,
        "train_tokens_per_s": round(seq * timed_steps / elapsed, 1),
        "final_loss": loss,
    }


def child_grpo(args: argparse.Namespace, *, use_vllm: bool) -> dict[str, Any]:
    resolved = resolve_model(args._model, args.revision)
    model, tokenizer = _load_unsloth(args, resolved["path"], fast_inference=use_vllm)
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    text = long_prompt(tokenizer, args.ctx - args.completion_tokens - 128)
    prompt_tokens = chat_prompt_tokens(tokenizer, text)
    check_prompt_length(prompt_tokens, args.ctx - args.completion_tokens - 128, args.ctx, args.completion_tokens)
    data = Dataset.from_list([{"prompt": [{"role": "user", "content": text}]}] * 8)

    def length_reward(completions: list[Any], **_: Any) -> list[float]:
        """Any reward with variance across the group gives GRPO nonzero advantages; the value is irrelevant."""
        out = []
        for c in completions:
            content = c[-1]["content"] if isinstance(c, list) else str(c)
            out.append(-abs(len(content) - 400) / 400)
        return out

    with tempfile.TemporaryDirectory(prefix="coding-agent-p0-grpo-") as out_dir:
        wanted = {
            "output_dir": out_dir,
            "learning_rate": 1e-6,
            "per_device_train_batch_size": args.generations,
            "gradient_accumulation_steps": 1,
            "num_generations": args.generations,
            "max_prompt_length": prompt_tokens + 16,
            "max_completion_length": args.completion_tokens,
            "max_steps": 2,
            "logging_steps": 1,
            "save_strategy": "no",
            "report_to": "none",
            "bf16": True,
            "use_vllm": use_vllm,
            "temperature": 1.0,
        }
        kwargs, dropped = filter_kwargs(GRPOConfig, wanted)
        lost = sorted(GRPO_LOAD_BEARING & set(dropped))
        if lost:
            raise RuntimeError(f"this TRL's GRPOConfig lacks {lost}: the stage would measure another configuration")
        trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=[length_reward],
            args=GRPOConfig(**kwargs),
            train_dataset=data,
        )
        _cuda_peak_reset()
        start = time.perf_counter()
        trainer.train()
        elapsed = time.perf_counter() - start
        history = [
            {k: v for k, v in row.items() if "completion" in k or k in ("step", "loss")}
            for row in trainer.state.log_history
        ]
    result = {
        **_public(resolved),
        **_cuda_peak(),
        "prompt_tokens": prompt_tokens,
        "completion_tokens_cap": args.completion_tokens,
        "generations": args.generations,
        "steps": 2,
        "seconds_per_step": round(elapsed / 2, 1),
        "config_dropped": dropped,
        "log_history": history,
    }
    if use_vllm:
        result["gpu_memory_utilization"] = GRPO_VLLM_MEMORY_UTILIZATION
    return result


def child_vllm_gen(args: argparse.Namespace) -> dict[str, Any]:
    resolved = resolve_model(args._model, args.revision)  # identity line first, before the heavy imports
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(resolved["path"])
    requested = args.ctx - args.completion_tokens - 128
    text = long_prompt(tokenizer, requested)
    check_prompt_length(chat_prompt_tokens(tokenizer, text), requested, args.ctx, args.completion_tokens)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )
    llm = LLM(
        model=resolved["path"],
        quantization="bitsandbytes",
        max_model_len=args.ctx,
        gpu_memory_utilization=VLLM_GEN_MEMORY_UTILIZATION,
    )
    params = SamplingParams(n=args.generations, temperature=1.0, max_tokens=args.completion_tokens, ignore_eos=True)
    llm.generate([prompt], params)  # warm-up (compile, cache)
    start = time.perf_counter()
    out = llm.generate([prompt], params)
    elapsed = time.perf_counter() - start
    generated = sum(len(c.token_ids) for c in out[0].outputs)
    return {
        **_public(resolved),
        "prompt_tokens": len(out[0].prompt_token_ids),
        "generations": args.generations,
        "generated_tokens": generated,
        "seconds": round(elapsed, 2),
        "gen_tokens_per_s": round(generated / elapsed, 1),
        "gpu_memory_utilization": VLLM_GEN_MEMORY_UTILIZATION,
    }


def _mx_call(name: str) -> Any:
    """``mx.<name>`` (current mlx) or ``mx.metal.<name>`` (older)."""
    import mlx.core as mx

    fn = getattr(mx, name, None)
    return fn if fn is not None else getattr(mx.metal, name)


def child_mlx_env(_args: argparse.Namespace) -> dict[str, Any]:
    import mlx.core as mx

    info = dict(_mx_call("device_info")())
    a = mx.random.normal((4096, 4096)).astype(mx.bfloat16)
    for _ in range(3):  # warm-up
        mx.eval(a @ a)
    start = time.perf_counter()
    for _ in range(20):
        mx.eval(a @ a)
    elapsed = time.perf_counter() - start
    return {
        "device_name": info.get("device_name") or info.get("architecture"),
        "architecture": info.get("architecture"),
        "memory_mib": int(info.get("memory_size", 0)) // 2**20,
        "max_recommended_working_set_mib": int(info.get("max_recommended_working_set_size", 0)) // 2**20,
        "bf16_matmul_tflops": round(20 * 2 * 4096**3 / elapsed / 1e12, 1),
    }


def _hf_tokenizer(tokenizer: Any) -> Any:
    """mlx-lm wraps the Hugging Face tokenizer; calling it needs the wrapped one."""
    return getattr(tokenizer, "_tokenizer", tokenizer)


def rollout_split(prompt_tokens: int, prompt_tps: float, completion_tokens: int, generation_tps: float) -> dict:
    """Time one rollout spends in prefill and in decode, from measured speeds, and prefill's share of it."""
    prefill_s = prompt_tokens / prompt_tps
    decode_s = completion_tokens / generation_tps
    return {
        "prefill_s": round(prefill_s, 2),
        "decode_s": round(decode_s, 2),
        "prefill_share": round(prefill_s / (prefill_s + decode_s), 3),
    }


def child_mlx_gen(args: argparse.Namespace) -> dict[str, Any]:
    resolved = resolve_model(args._model, args.revision)  # identity line first, before the heavy imports
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(resolved["path"])
    hf = _hf_tokenizer(tokenizer)
    sampler = make_sampler(temp=1.0)
    # Like vLLM's ignore_eos on cuda: every rollout decodes the full completion, so speeds and the split compare.
    tokenizer.eos_token_ids = []
    for _ in stream_generate(model, tokenizer, "Say hello.", max_tokens=8, sampler=sampler):
        pass  # warm-up: compile kernels outside the timed runs
    runs: list[dict[str, Any]] = []
    result = {**_public(resolved), "completion_tokens": args.completion_tokens, "runs": runs}
    for ctx in args.gen_ctx:
        requested = ctx - args.completion_tokens - 128
        text = long_prompt(hf, requested)
        check_prompt_length(chat_prompt_tokens(hf, text), requested, ctx, args.completion_tokens)
        prompt = hf.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        _mx_call("reset_peak_memory")()
        last = None
        for last in stream_generate(model, tokenizer, prompt, max_tokens=args.completion_tokens, sampler=sampler):
            pass
        if last is None or last.generation_tokens < args.completion_tokens:
            got = None if last is None else last.generation_tokens
            raise RuntimeError(f"generated {got} of {args.completion_tokens} tokens: the decode was not measured")
        runs.append(
            {
                "ctx": ctx,
                "prompt_tokens": last.prompt_tokens,
                "prompt_tps": round(last.prompt_tps, 1),
                "generated_tokens": last.generation_tokens,
                "generation_tps": round(last.generation_tps, 1),
                "mlx_peak_mib": int(_mx_call("get_peak_memory")()) // 2**20,
                # Cold, single-turn, batch 1, no prompt cache: an UPPER bound on a cached agent turn's prefill share.
                **rollout_split(last.prompt_tokens, last.prompt_tps, args.completion_tokens, last.generation_tps),
            }
        )
        _mx_call("clear_cache")()
        emit_result(result, partial=True)  # a later, longer context that fails keeps the shorter ones
    return result


def summarize_lora_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Steady throughput and allocator peak from mlx-lm's training-loss reports.

    Each report is the dict mlx-lm hands ``TrainingCallback.on_train_loss_report``:
    ``iteration``, ``tokens_per_second`` and ``peak_memory`` (decimal GB of
    MLX's allocator peak) are the keys read. The first iteration carries the
    compile and warm-up, so the median skips it when later ones exist.
    """
    if not reports:
        raise RuntimeError("mlx-lm training reported no iterations")
    rows = [
        {
            "iter": int(r["iteration"]),
            "tokens_per_s": float(r["tokens_per_second"]),
            "peak_gb": float(r["peak_memory"]),
            "train_loss": float(r["train_loss"]),
        }
        for r in reports
    ]
    steady = sorted(r["tokens_per_s"] for r in rows if r["iter"] > 1) or [rows[-1]["tokens_per_s"]]
    peak_gb = max(r["peak_gb"] for r in rows)
    return {
        "mlx_peak_mib": int(peak_gb * 1e9 / 2**20),
        "train_tokens_per_s_median": steady[len(steady) // 2],
        "reports": rows,
    }


def child_mlx_lora(args: argparse.Namespace) -> dict[str, Any]:
    """LoRA SFT steps through mlx-lm's own trainer, in this (killable) child.

    ``mlx_lm.lora.run`` replaces any callback it is given with its reporting
    callbacks, so the stage loads the model and data and calls ``train_model``
    itself, with a callback that records each report as structured values.
    """
    resolved = resolve_model(args._model, args.revision)
    import types

    from mlx_lm import load as mlx_load
    from mlx_lm.lora import CONFIG_DEFAULTS, train_model
    from mlx_lm.tuner.callbacks import TrainingCallback
    from mlx_lm.tuner.datasets import load_dataset

    class _Recorder(TrainingCallback):
        def __init__(self) -> None:
            self.reports: list[dict[str, Any]] = []

        def on_train_loss_report(self, train_info: dict) -> None:
            self.reports.append(dict(train_info))

    model, tokenizer = mlx_load(resolved["path"])
    hf = _hf_tokenizer(tokenizer)
    text = long_prompt(hf, args.ctx - 64)
    seq_tokens = len(hf(text, add_special_tokens=False)["input_ids"])
    check_prompt_length(seq_tokens, args.ctx - 64, args.ctx, 0)
    recorder = _Recorder()
    with tempfile.TemporaryDirectory(prefix="coding-agent-p0-mlx-lora-") as work:
        data = Path(work) / "data"
        data.mkdir()
        for name, n in (("train", 8), ("valid", 2)):
            (data / f"{name}.jsonl").write_text("".join(json.dumps({"text": text}) + "\n" for _ in range(n)))
        config = {
            **CONFIG_DEFAULTS,
            "model": resolved["path"],
            "train": True,
            "data": str(data),
            "fine_tune_type": "lora",
            "num_layers": len(model.layers),
            "batch_size": 1,
            "iters": MLX_LORA_ITERS,
            "max_seq_length": args.ctx,
            "grad_checkpoint": True,
            "learning_rate": 1e-5,
            "steps_per_report": 1,
            "steps_per_eval": 100000,
            "val_batches": 1,
            "save_every": 100000,
            "adapter_path": str(Path(work) / "adapters"),
            "lora_parameters": {"rank": args.lora_rank, "scale": 20.0, "dropout": 0.0},
        }
        ns = types.SimpleNamespace(**config)
        train_set, valid_set, _test = load_dataset(ns, tokenizer)
        train_model(ns, model, train_set, valid_set, recorder)
    return {
        **_public(resolved),
        "seq_tokens": seq_tokens,
        "iters": MLX_LORA_ITERS,
        "lora_layers": "all",
        "grad_checkpoint": True,
        **summarize_lora_reports(recorder.reports),
    }


_CHILDREN: dict[str, Callable[[argparse.Namespace], dict[str, Any]]] = {
    "env": child_env_stage,
    "sft": child_sft,
    "grpo_hf": lambda a: child_grpo(a, use_vllm=False),
    "grpo_vllm": lambda a: child_grpo(a, use_vllm=True),
    "vllm_gen": child_vllm_gen,
    "mlx_env": child_mlx_env,
    "mlx_gen": child_mlx_gen,
    "mlx_lora": child_mlx_lora,
}


def emit_result(result: dict[str, Any], *, partial: bool = False) -> None:
    """Print a result line; the parent keeps the LAST one. A partial line never makes a stage ``ok``."""
    prefix = PARTIAL_PREFIX if partial else RESULT_PREFIX
    print(prefix + json.dumps(_finite(result), default=str, allow_nan=False), flush=True)


def run_child(args: argparse.Namespace) -> int:
    emit_result(_CHILDREN[args._child](args))
    return 0


# --------------------------------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--out", default="~/coding-agent-p0", help="directory for the JSON report")
    p.add_argument(
        "--backend",
        choices=BACKENDS,
        default=default_backend(),
        help="cuda (NVIDIA, via nvidia-smi) or mlx (Apple silicon); default from this platform",
    )
    p.add_argument("--models", nargs="+", default=None, help="Hugging Face model ids (default: per backend)")
    p.add_argument("--revision", default="main", help="model revision; the resolved commit hash is recorded")
    p.add_argument("--stages", nargs="+", default=None, choices=ALL_STAGES, help="default: the backend's stages")
    p.add_argument("--ctx", type=int, default=8192, help="total context per sequence (tokens)")
    p.add_argument("--completion-tokens", type=int, default=1024)
    p.add_argument(
        "--gen-ctx",
        type=int,
        nargs="+",
        default=[8192, 32768],
        help="mlx_gen: total context of each measured rollout (prompt fills the rest after the completion)",
    )
    p.add_argument("--generations", type=int, default=4, help="GRPO group size G")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--gpu", type=int, default=0, help="GPU index as nvidia-smi numbers it (PCI bus order)")
    p.add_argument(
        "--max-baseline-mib",
        type=int,
        default=None,
        help="refuse to start, or to run a stage, while the device uses more than this "
        f"(default: {DEFAULT_MAX_BASELINE_MIB_CUDA} on cuda, half the memory on mlx)",
    )
    p.add_argument(
        "--stage-slack-mib",
        type=int,
        default=DEFAULT_STAGE_SLACK_MIB,
        help="before each stage, memory must be within this much of the run's starting baseline",
    )
    p.add_argument(
        "--baseline-settle-s",
        type=float,
        default=BASELINE_SETTLE_S,
        help="seconds to wait for the previous stage's GPU memory to be freed",
    )
    p.add_argument("--stage-timeout", type=int, default=3600, help="seconds per stage")
    p.add_argument("--_child", choices=sorted(_CHILDREN), help=argparse.SUPPRESS)
    p.add_argument("--_model", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.models is None:
        args.models = list(DEFAULT_MODELS[args.backend])
    if args.stages is None:
        args.stages = list(DEFAULT_STAGES[args.backend])
    foreign = [s for s in args.stages if s not in DEFAULT_STAGES[args.backend]]
    if foreign:
        p.error(f"stage(s) {', '.join(foreign)} do not run on the {args.backend} backend")
    if args.completion_tokens + 256 >= args.ctx:
        p.error("--completion-tokens must leave room for a prompt inside --ctx")
    if "mlx_gen" in args.stages and any(args.completion_tokens + 256 >= c for c in args.gen_ctx):
        p.error("--completion-tokens must leave room for a prompt inside every --gen-ctx")
    return args


def default_backend() -> str:
    return "mlx" if sys.platform == "darwin" and os.uname().machine == "arm64" else "cuda"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args._child:
        return run_child(args)
    try:
        return run_all(args)
    except GpuBusyError as exc:
        print(f"[feasibility] refused: {exc}", file=sys.stderr)
        return 2
    except GpuQueryError as exc:
        print(f"[feasibility] cannot read the device: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
