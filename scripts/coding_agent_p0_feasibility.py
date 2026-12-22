"""Feasibility check for the coding-agent line on one CUDA box (plan: docs/plans/coding_agent_learning.md, P0).

The plan's hardware lines ("the RTX 5080 does 4–8B QLoRA", "RL runs at 4–8B on the 5080 with short context")
are rules of thumb; P0 measures them. This script answers, on the box itself:

1. ``env``: does this PyTorch build carry kernels for the GPU (Blackwell is ``sm_120``), and how fast is a bf16
   matmul?
2. ``vllm_gen``: does vLLM load a 4-bit base and generate G completions after a long prompt, and how fast?
3. ``sft``: peak GPU memory and tokens/s for a few QLoRA SFT steps at the target context (Unsloth).
4. ``grpo_hf`` / ``grpo_vllm``: peak GPU memory for two GRPO steps (TRL ``GRPOTrainer`` through Unsloth),
   generating with Hugging Face ``generate`` or with Unsloth's colocated vLLM engine.

These are engineering numbers for the plan, never ledger rows, and no stage keeps anything it trains.

**How it measures.** Each stage runs in its own subprocess, in its own process group, pinned to the measured GPU
(``CUDA_DEVICE_ORDER=PCI_BUS_ID`` and ``CUDA_VISIBLE_DEVICES=--gpu``, the same numbering ``nvidia-smi`` uses). An
out-of-memory error or a missing kernel in one stage cannot lose the others, and a timed-out stage is killed with
every process it started (vLLM runs its engine in a separate process). The parent samples ``nvidia-smi`` while a
stage runs; ``device_peak_mib`` is the device's whole used memory, so it INCLUDES the baseline recorded for that
stage (a display, for one). Where vLLM runs, it reserves a fixed share of the card up front
(``gpu_memory_utilization``, recorded in the stage result), so its device peak shows that setting, not the model's
need. Unsloth's ``"unsloth"`` gradient checkpointing offloads activations to CPU memory; the SFT and GRPO numbers
include that saving.

Every stage ends in one typed outcome: ``ok``, ``oom`` (the configuration does not fit: a measurement),
``unsupported_arch`` (no kernel image for this GPU), ``missing_dependency``, ``gpu_busy`` (memory had not returned
to baseline before the stage, so it was not run), ``timeout`` or ``error``. Failures are classified from the
exception lines in the stage's stderr, not its warnings.

**Before running.** The check refuses to start while the GPU is already in use (``--max-baseline-mib``), because a
second consumer such as the leader's llama-server would contend for the card and skew every number: stop the
model server first. Run it in its OWN virtual environment, never the leader's Maxim environment, because unsloth,
trl and vllm pin their own torch builds. It needs nothing from Maxim except three standard-library-only helper
files, which it loads from this checkout by path::

    python3 -m venv ~/venvs/coding-agent-p0
    ~/venvs/coding-agent-p0/bin/pip install unsloth vllm
    ~/venvs/coding-agent-p0/bin/python scripts/coding_agent_p0_feasibility.py --out ~/coding-agent-p0

**The report** (``feasibility-<UTC stamp>.json``, rewritten after every stage) records the GPU, driver, installed
package versions, each model's resolved snapshot hash and licence tag, this script's SHA-256 and the checkout's
git hash and clean flag. Stage stderr is kept only as a redacted tail: the home directory, the venv prefix, the
cache directories, the Hugging Face token, the host name, the user name and IP addresses (IPv4 and every IPv6 form)
are replaced before it is stored. Each stage prints its model's snapshot hash and licence before loading it, so
even a stage that runs out of memory names the exact snapshot it tried.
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

# Apache-2.0 bases only (plan CA9). The bnb-4bit checkpoints load in Unsloth and in vLLM's bitsandbytes path.
DEFAULT_MODELS = ("unsloth/Qwen3-4B-unsloth-bnb-4bit", "unsloth/Qwen3-8B-unsloth-bnb-4bit")
DEFAULT_STAGES = ("env", "vllm_gen", "sft", "grpo_hf", "grpo_vllm")
PER_MODEL_STAGES = frozenset({"vllm_gen", "sft", "grpo_hf", "grpo_vllm"})
RESULT_PREFIX = "FEASIBILITY_RESULT "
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
# A Python exception line: "pkg.SomeError: message" (warnings are deliberately not matched).
_EXCEPTION_LINE = re.compile(r"^\s*(?:[A-Za-z_][\w.]*\.)?[A-Za-z_]\w*(?:Error|Exception|Exit)\b(?::|$)")


# --------------------------------------------------------------------------------------------------------------
# Parent side: preflight, sampling, stage runner, redaction, report
# --------------------------------------------------------------------------------------------------------------


class GpuBusyError(RuntimeError):
    """The GPU already holds more memory than ``--max-baseline-mib``: something else is using it."""


class GpuQueryError(RuntimeError):
    """``nvidia-smi`` is missing, failed, or printed a value this script cannot read."""


@dataclass
class GpuSnapshot:
    name: str
    driver: str
    used_mib: int
    total_mib: int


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


def preflight(snapshot: GpuSnapshot, max_baseline_mib: int) -> None:
    """Refuse a busy GPU: a co-located model server would contend for the card and skew every number."""
    if snapshot.used_mib > max_baseline_mib:
        raise GpuBusyError(
            f"GPU already uses {snapshot.used_mib} MiB of {snapshot.total_mib} (limit {max_baseline_mib}). "
            "Stop the model server (llama-server, LM Studio, vLLM) and any other GPU job, then run again."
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
) -> StageRecord:
    """Run one stage in a child process group pinned to ``--gpu``, sampling the device's peak memory."""
    env = child_env(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(args.gpu))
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
    else:
        outcome = "error" if note else classify_failure(stderr, timed_out)
        if timed_out and result is not None:
            note = "timed out AFTER printing its result (kept); likely a teardown hang"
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


def plan_runs(stages: tuple[str, ...], models: tuple[str, ...]) -> list[tuple[str, str | None]]:
    runs: list[tuple[str, str | None]] = []
    for stage in stages:
        if stage not in DEFAULT_STAGES:
            raise ValueError(f"unknown stage {stage!r}; known: {', '.join(DEFAULT_STAGES)}")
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


def build_report(
    snapshot: GpuSnapshot, args: argparse.Namespace, records: list[StageRecord], started: datetime
) -> dict[str, Any]:
    script = Path(__file__).resolve()
    head = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    device_names = {r.result.get("device_name") for r in records if r.stage == "env" and r.outcome == "ok"}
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
            "gpu": {
                "name": snapshot.name,
                "driver": snapshot.driver,
                "total_mib": snapshot.total_mib,
                "baseline_used_mib": snapshot.used_mib,
                "index": args.gpu,
                "child_device_names": sorted(n for n in device_names if n),
            },
            "device_peak_includes_baseline": True,
            "settings": {
                "ctx": args.ctx,
                "completion_tokens": args.completion_tokens,
                "generations": args.generations,
                "lora_rank": args.lora_rank,
                "revision": args.revision,
                "max_baseline_mib": args.max_baseline_mib,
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


def run_all(args: argparse.Namespace) -> int:
    started = datetime.now(timezone.utc)
    snapshot = query_gpu(args.gpu)
    preflight(snapshot, args.max_baseline_mib)
    runs = plan_runs(tuple(args.stages), tuple(args.models))
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"feasibility-{started.strftime('%Y%m%dT%H%M%SZ')}.json"
    records: list[StageRecord] = []

    def sample() -> int:
        return query_gpu(args.gpu).used_mib

    for stage, model in runs:
        label = f"{stage}{' ' + model if model else ''}"
        baseline = settled_baseline(sample, args.max_baseline_mib, settle_s=args.baseline_settle_s)
        if baseline > args.max_baseline_mib:
            # A stage (or something else) left memory behind: measuring on top of it would be wrong.
            record = StageRecord(
                stage,
                model,
                "gpu_busy",
                0.0,
                None,
                baseline,
                note=f"{baseline} MiB in use before the stage (limit {args.max_baseline_mib})",
            )
        else:
            print(f"[feasibility] {label} ...", flush=True)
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
# Child side: one stage, one result line. Heavy imports live here only.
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


_CHILDREN: dict[str, Callable[[argparse.Namespace], dict[str, Any]]] = {
    "env": child_env_stage,
    "sft": child_sft,
    "grpo_hf": lambda a: child_grpo(a, use_vllm=False),
    "grpo_vllm": lambda a: child_grpo(a, use_vllm=True),
    "vllm_gen": child_vllm_gen,
}


def run_child(args: argparse.Namespace) -> int:
    result = _finite(_CHILDREN[args._child](args))
    print(RESULT_PREFIX + json.dumps(result, default=str, allow_nan=False), flush=True)
    return 0


# --------------------------------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--out", default="~/coding-agent-p0", help="directory for the JSON report")
    p.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), help="Hugging Face model ids")
    p.add_argument("--revision", default="main", help="model revision; the resolved commit hash is recorded")
    p.add_argument("--stages", nargs="+", default=list(DEFAULT_STAGES), choices=DEFAULT_STAGES)
    p.add_argument("--ctx", type=int, default=8192, help="total context per sequence (tokens)")
    p.add_argument("--completion-tokens", type=int, default=1024)
    p.add_argument("--generations", type=int, default=4, help="GRPO group size G")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--gpu", type=int, default=0, help="GPU index as nvidia-smi numbers it (PCI bus order)")
    p.add_argument(
        "--max-baseline-mib",
        type=int,
        default=1500,
        help="refuse to start, or to run a stage, while the GPU uses more than this (a display uses some)",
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
    if args.completion_tokens + 256 >= args.ctx:
        p.error("--completion-tokens must leave room for a prompt inside --ctx")
    return args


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
        print(f"[feasibility] cannot read the GPU: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
