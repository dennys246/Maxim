"""Model download utilities for Maxim.

Provides easy downloading of LLM and TTS models from HuggingFace.

Usage:
    # Download default LLM model
    python -m maxim.models.download --llm

    # Download specific LLM model
    python -m maxim.models.download --llm smollm-1.7b-instruct

    # Download TTS model
    python -m maxim.models.download --tts

    # Download all models
    python -m maxim.models.download --all

    # List available models
    python -m maxim.models.download --list
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from maxim import _offline

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Model Registry
# ─────────────────────────────────────────────────────────────────────────────

# expected_bytes is the authoritative size for download verification. When set,
# downloaded files must match exactly or download_file treats them as corrupted
# and deletes them. Leave None for profiles where the upstream size has not
# been verified yet; the download path skips the size check in that case.
LLM_MODELS: dict[str, dict[str, Any]] = {
    "smollm-135m-instruct": {
        "description": (
            "SmolLM 135M - Tiniest LLM in the registry (~90 MB). "
            "Great for CI smoke tests, constrained hardware, and download "
            "pipeline verification."
        ),
        "size_gb": 0.09,
        # Pinned Q4_K_M from QuantFactory. expected_bytes left None because
        # the upstream has not been byte-verified yet; the download path
        # falls through on the size check and relies on streamed integrity.
        "expected_bytes": None,
        "quantization": "Q4_K_M",
        "url": "https://huggingface.co/QuantFactory/SmolLM-135M-Instruct-GGUF/resolve/main/SmolLM-135M-Instruct.Q4_K_M.gguf",
        "filename": "SmolLM-135M-Instruct.Q4_K_M.gguf",
    },
    "smollm-1.7b-instruct": {
        "description": "SmolLM 1.7B - Small, fast, good for CPU (recommended for limited hardware)",
        "size_gb": 1.1,
        "expected_bytes": 1055609344,
        "quantization": "Q4_K_M",
        "url": "https://huggingface.co/QuantFactory/SmolLM-1.7B-Instruct-GGUF/resolve/main/SmolLM-1.7B-Instruct.Q4_K_M.gguf",
        "filename": "SmolLM-1.7B-Instruct.Q4_K_M.gguf",
    },
    "smollm2-1.7b-instruct": {
        "description": "SmolLM2 1.7B - Improved SmolLM, small and efficient",
        "size_gb": 1.0,
        "expected_bytes": None,
        "quantization": "Q4_K_M",
        "url": "https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/main/SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
        "filename": "SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
    },
    "phi-2": {
        "description": "Microsoft Phi-2 2.7B - Compact but capable",
        "size_gb": 1.8,
        "expected_bytes": 1789239136,
        "quantization": "Q4_K_M",
        "url": "https://huggingface.co/TheBloke/phi-2-GGUF/resolve/main/phi-2.Q4_K_M.gguf",
        "filename": "phi-2.Q4_K_M.gguf",
    },
    "gemma-2-2b-it": {
        "description": "Google Gemma 2 2B Instruct - Small and efficient",
        "size_gb": 1.6,
        "expected_bytes": 1708582752,
        "quantization": "Q4_K_M",
        "url": "https://huggingface.co/bartowski/gemma-2-2b-it-GGUF/resolve/main/gemma-2-2b-it-Q4_K_M.gguf",
        "filename": "gemma-2-2b-it-Q4_K_M.gguf",
    },
    "mistral-7b-instruct-v0.2": {
        "description": "Mistral 7B Instruct v0.2 - High quality, needs more RAM",
        "size_gb": 4.4,
        "expected_bytes": 4368439584,
        "quantization": "Q4_K_M",
        "url": "https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF/resolve/main/mistral-7b-instruct-v0.2.Q4_K_M.gguf",
        "filename": "mistral-7b-instruct-v0.2.Q4_K_M.gguf",
    },
    "llama-3-8b-instruct": {
        "description": "Meta Llama 3 8B Instruct - Excellent quality, needs GPU or lots of RAM",
        "size_gb": 4.9,
        "expected_bytes": 4920734272,
        "quantization": "Q4_K_M",
        "url": "https://huggingface.co/QuantFactory/Meta-Llama-3-8B-Instruct-GGUF/resolve/main/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf",
        "filename": "Meta-Llama-3-8B-Instruct.Q4_K_M.gguf",
    },
    "qwen2-7b-instruct": {
        "description": "Alibaba Qwen2 7B Instruct - Strong multilingual support",
        "size_gb": 4.4,
        "expected_bytes": 4683071264,
        "quantization": "Q4_K_M",
        "url": "https://huggingface.co/Qwen/Qwen2-7B-Instruct-GGUF/resolve/main/qwen2-7b-instruct-q4_k_m.gguf",
        "filename": "qwen2-7b-instruct-q4_k_m.gguf",
    },
    "qwen2.5-14b-instruct": {
        "description": "Alibaba Qwen2.5 14B Instruct - Excellent instruction following, 32K context",
        "size_gb": 8.5,
        "expected_bytes": 8988110976,
        "quantization": "Q4_K_M",
        "url": "https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/main/Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        "filename": "Qwen2.5-14B-Instruct.Q4_K_M.gguf",
    },
    "qwen2.5-32b-instruct": {
        "description": (
            "Alibaba Qwen2.5 32B Instruct - The leader-grade default for "
            "48 GB+ Apple Silicon or 24 GB+ VRAM. 32K context."
        ),
        "size_gb": 19.9,
        # expected_bytes left None — upstream size not byte-verified yet;
        # the download path falls through on the size check and relies
        # on streamed integrity, same as the smollm-135m entry above.
        "expected_bytes": None,
        "quantization": "Q4_K_M",
        "url": "https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF/resolve/main/Qwen2.5-32B-Instruct-Q4_K_M.gguf",
        "filename": "Qwen2.5-32B-Instruct-Q4_K_M.gguf",
    },
    "llama-3.1-70b-instruct": {
        "description": (
            "Meta Llama 3.1 70B Instruct - True large-model territory. "
            "Comfortable on 64 GB+ unified memory; borderline on 48 GB."
        ),
        "size_gb": 42.5,
        "expected_bytes": None,
        "quantization": "Q4_K_M",
        "url": "https://huggingface.co/bartowski/Meta-Llama-3.1-70B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf",
        "filename": "Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf",
    },
    "mixtral-8x7b-instruct": {
        "description": (
            "Mistral Mixtral-8x7B Instruct v0.1 - MoE (8 experts, top-2). "
            "All experts must reside in memory; ~26 GB Q4_K_M weights."
        ),
        "size_gb": 26.4,
        "expected_bytes": None,
        "quantization": "Q4_K_M",
        "url": "https://huggingface.co/bartowski/Mixtral-8x7B-Instruct-v0.1-GGUF/resolve/main/Mixtral-8x7B-Instruct-v0.1-Q4_K_M.gguf",
        "filename": "Mixtral-8x7B-Instruct-v0.1-Q4_K_M.gguf",
    },
}

# Piper voices are pinned to ONE commit of rhasspy/piper-voices, and every file carries its size and sha256, verified
# on download and when already present (#1268 follow-up F1: a robot provisions its voice unattended). To re-pin:
# pick a commit, download each file from ``resolve/<commit>/...`` and record ``stat`` size + ``shasum -a 256``
# (for an LFS ``.onnx`` HF's ``x-linked-etag`` header is the same sha256; a ``.json``'s etag is a git sha1, not it).
_PIPER_VOICES = "https://huggingface.co/rhasspy/piper-voices/resolve/c10ece1aade47bb51c153c893d14e5bf8e5b7117/"


def llm_models() -> dict[str, dict[str, Any]]:
    """``LLM_MODELS`` with the user's ``profiles.yml`` downloads merged in (#1315 step 0a: the merge runs on first
    use, never at import). Every reader goes through here; a CI check forbids the bare name outside this module."""
    from maxim.models.language.config import _ensure_user_profiles

    _ensure_user_profiles()
    return LLM_MODELS


TTS_MODELS: dict[str, dict[str, Any]] = {
    "en_US-lessac-medium": {
        "description": "English US - Lessac voice (medium quality, recommended)",
        "size_mb": 63,
        "files": [
            {
                "url": _PIPER_VOICES + "en/en_US/lessac/medium/en_US-lessac-medium.onnx",
                "filename": "en_US-lessac-medium.onnx",
                "expected_bytes": 63201294,
                "sha256": "5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f",
            },
            {
                "url": _PIPER_VOICES + "en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
                "filename": "en_US-lessac-medium.onnx.json",
                "expected_bytes": 4885,
                "sha256": "efe19c417bed055f2d69908248c6ba650fa135bc868b0e6abb3da181dab690a0",
            },
        ],
    },
    "en_US-amy-medium": {
        "description": "English US - Amy voice (female, medium quality)",
        "size_mb": 63,
        "files": [
            {
                "url": _PIPER_VOICES + "en/en_US/amy/medium/en_US-amy-medium.onnx",
                "filename": "en_US-amy-medium.onnx",
                "expected_bytes": 63201294,
                "sha256": "b3a6e47b57b8c7fbe6a0ce2518161a50f59a9cdd8a50835c02cb02bdd6206c18",
            },
            {
                "url": _PIPER_VOICES + "en/en_US/amy/medium/en_US-amy-medium.onnx.json",
                "filename": "en_US-amy-medium.onnx.json",
                "expected_bytes": 4882,
                "sha256": "95a23eb4d42909d38df73bb9ac7f45f597dbfcde2d1bf9526fdeaf5466977d77",
            },
        ],
    },
    "en_GB-alan-medium": {
        "description": "English UK - Alan voice (British male)",
        "size_mb": 63,
        "files": [
            {
                "url": _PIPER_VOICES + "en/en_GB/alan/medium/en_GB-alan-medium.onnx",
                "filename": "en_GB-alan-medium.onnx",
                "expected_bytes": 63201294,
                "sha256": "0a309668932205e762801f1efc2736cd4b0120329622adf62be09e56339d3330",
            },
            {
                "url": _PIPER_VOICES + "en/en_GB/alan/medium/en_GB-alan-medium.onnx.json",
                "filename": "en_GB-alan-medium.onnx.json",
                "expected_bytes": 4888,
                "sha256": "c0f0d124e5895c00e7c03b35dcc8287f319a6998a365b182deb5c8e752ee8c1e",
            },
        ],
    },
}

VISION_MODELS: dict[str, dict[str, Any]] = {
    "rtmdet-m": {
        "description": "RTMDet-m - 80-class COCO object detection (Apache 2.0, ~49.4 mAP)",
        "size_mb": 100,
        "url": "https://huggingface.co/ziq/rtm/resolve/main/rtmdet-m.onnx",
        "filename": "rtmdet-m.onnx",
    },
    "rtmpose-m": {
        "description": "RTMPose-m - 17-keypoint COCO pose estimation (Apache 2.0, ~75.8 AP)",
        "size_mb": 55,
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
        "filename": "rtmpose-m.onnx",
        "archive": True,  # .zip containing .onnx file
    },
}

# Default models
DEFAULT_LLM = "smollm-1.7b-instruct"
DEFAULT_TTS = "en_US-lessac-medium"
DEFAULT_VISION = "rtmdet-m"

# Default paths — resolved lazily via helpers below
_DEFAULT_LLM_DIR: str | None = None
_DEFAULT_TTS_DIR: str | None = None
_DEFAULT_VISION_DIR: str | None = None


def _llm_dir() -> str:
    global _DEFAULT_LLM_DIR
    if _DEFAULT_LLM_DIR is None:
        from maxim.utils.paths import model_dir

        _DEFAULT_LLM_DIR = str(model_dir() / "LLM")
    return _DEFAULT_LLM_DIR


def _tts_dir() -> str:
    global _DEFAULT_TTS_DIR
    if _DEFAULT_TTS_DIR is None:
        from maxim.utils.paths import model_dir

        _DEFAULT_TTS_DIR = str(model_dir() / "tts")
    return _DEFAULT_TTS_DIR


def _vision_dir() -> str:
    global _DEFAULT_VISION_DIR
    if _DEFAULT_VISION_DIR is None:
        from maxim.utils.paths import model_dir

        _DEFAULT_VISION_DIR = str(model_dir() / "YOLO")
    return _DEFAULT_VISION_DIR


# Backward-compatible module-level names (lazy property via __getattr__)
def __getattr__(name: str) -> str:
    if name == "DEFAULT_LLM_DIR":
        return _llm_dir()
    if name == "DEFAULT_TTS_DIR":
        return _tts_dir()
    if name == "DEFAULT_VISION_DIR":
        return _vision_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ─────────────────────────────────────────────────────────────────────────────
# Download Functions
# ─────────────────────────────────────────────────────────────────────────────


def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    """Progress callback for urlretrieve."""
    if total_size > 0:
        downloaded = block_num * block_size
        percent = min(100, downloaded * 100 // total_size)
        downloaded_mb = downloaded / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        bar_length = 40
        filled = int(bar_length * percent // 100)
        bar = "=" * filled + "-" * (bar_length - filled)
        sys.stdout.write(f"\r  [{bar}] {percent}% ({downloaded_mb:.1f}/{total_mb:.1f} MB)")
        sys.stdout.flush()
        if downloaded >= total_size:
            sys.stdout.write("\n")
            sys.stdout.flush()


def _file_matches(path: Path, expected_bytes: int | None, expected_sha256: str) -> bool:
    """True when ``path`` has the expected size (if given) and sha256."""
    import hashlib

    if expected_bytes is not None and path.stat().st_size != expected_bytes:
        return False
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected_sha256.lower()


def download_file(
    url: str,
    dest_path: Path,
    desc: str = "",
    *,
    expected_bytes: int | None = None,
    expected_sha256: str | None = None,
) -> bool:
    """Download a file atomically with progress indicator.

    Writes to ``{dest_path}.partial``, verifies size if ``expected_bytes``
    is provided, then ``os.replace()`` atomically to ``dest_path``. A
    partial file is cleaned up on ANY failure path, including
    ``KeyboardInterrupt`` — the previous implementation left a corrupt
    file at the final name on ``URLError`` and on Ctrl+C, which then
    passed ``profile_has_local_file`` on subsequent runs and crashed the
    loader in a retry loop.

    Args:
        url: URL to download from.
        dest_path: Final destination path (the atomic rename target).
        desc: Optional description used in the progress print.
        expected_bytes: If provided, the downloaded file must match this
            byte count exactly or the download is rejected. Sourced from
            ``LLM_MODELS[<profile>]["expected_bytes"]``. ``None`` skips
            the size check (legacy profiles that have not been verified
            against HuggingFace yet).
        expected_sha256: If provided, the downloaded file's sha256 must
            match before the atomic rename, AND a file already at
            ``dest_path`` is verified the same way and replaced when it does
            not match (an earlier unverified download of a moving URL, a
            same-size corruption). Without it a present file is trusted, as
            before (the LLM GGUFs).

    Returns:
        True if the file exists at ``dest_path`` after the call (either
        newly downloaded or already present). False on any failure, with
        no residual ``.partial`` file left behind.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists():
        if expected_sha256 is None:
            print(f"  Already exists: {dest_path}")
            return True
        if _file_matches(dest_path, expected_bytes, expected_sha256):
            return True
        logger.warning("%s does not match its pinned size/sha256; downloading it again", dest_path.name)

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".partial")
    # Clean up any stale partial from a prior crashed run before starting.
    if tmp_path.exists():
        try:
            tmp_path.unlink()
        except OSError as e:
            print(f"  Warning: could not remove stale partial {tmp_path.name}: {e}")

    print(f"  Downloading: {desc or dest_path.name}")
    print(f"  From: {url}")

    from maxim.utils import http as _http

    try:
        _http.download_to_file(
            url,
            tmp_path,
            progress_hook=_progress_hook,
            # Large models can take 10+ minutes over slow links — generous budget.
            timeout=_http.TimeoutPolicy(connect_s=10.0, read_s=300.0, pool_s=3600.0),
        )
    except BaseException as e:
        # BaseException catches KeyboardInterrupt (which Exception doesn't)
        # so Ctrl+C mid-download cleans up before exiting. Re-raise after
        # cleanup so the caller's interrupt handling still fires.
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        if isinstance(e, KeyboardInterrupt):
            print("  Download interrupted — cleaned up partial file")
            raise
        if isinstance(e, _http.HTTPError):
            print(f"  Download failed: {e.fix_hint}")
            return False
        print(f"  Error: {e}")
        return False

    # Verify size before the atomic rename. A truncated download (network
    # drop that urlretrieve didn't notice, HF returning a partial response,
    # etc.) would otherwise land at the final path and pass future
    # profile_has_local_file checks — leading to cryptic load failures.
    if expected_bytes is not None:
        actual_bytes = tmp_path.stat().st_size
        if actual_bytes != expected_bytes:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            print(f"  Download size mismatch: got {actual_bytes} bytes, expected {expected_bytes}. File rejected.")
            return False
    if expected_sha256 is not None and not _file_matches(tmp_path, None, expected_sha256):
        try:
            tmp_path.unlink()
        except OSError:
            pass
        logger.warning("%s: downloaded bytes do not match the pinned sha256; file rejected", dest_path.name)
        return False

    try:
        import os as _os

        _os.replace(tmp_path, dest_path)
    except OSError as e:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        print(f"  Rename failed: {e}")
        return False

    print(f"  Saved to: {dest_path}")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Auto-download (P5: peer_leader_flexibility_plan)
# ─────────────────────────────────────────────────────────────────────────────


def _prompt_yes_no_with_timeout(question: str, timeout_s: float = 30.0) -> bool | None:
    """Prompt the user for a yes/no answer with a wall-clock timeout.

    Returns True/False on a real answer, None on timeout. Used by
    :func:`ensure_available` so an unattended terminal doesn't deadlock
    a Maxim startup waiting for input that will never come.

    POSIX uses ``select`` on stdin. Windows uses a thread + Event so the
    main thread can be interrupted by Ctrl+C without ``msvcrt`` getting
    in the way.
    """
    import sys

    print(question, end="", flush=True)
    if sys.platform == "win32":
        import threading

        result: dict[str, str] = {}
        done = threading.Event()

        def _reader() -> None:
            try:
                result["line"] = sys.stdin.readline()
            except Exception:
                result["line"] = ""
            finally:
                done.set()

        threading.Thread(target=_reader, daemon=True, name="download-prompt").start()
        if not done.wait(timeout=timeout_s):
            print(" [timeout]")
            return None
        response = (result.get("line") or "").strip().lower()
    else:
        import select

        ready, _, _ = select.select([sys.stdin], [], [], timeout_s)
        if not ready:
            print(" [timeout]")
            return None
        response = sys.stdin.readline().strip().lower()
    return response in ("y", "yes")


def _auto_download_enabled() -> bool:
    """The standing consent to download: ``MAXIM_AUTO_DOWNLOAD_MODELS`` (``--auto-download`` sets it), else
    config.json's ``llm.auto_download``.

    The gate reads config itself (#1343): it used to read only the env var, which config reached only through
    ``build_primary_router``'s lane setup, so a router built any other way (the CLI agentic path, the fallbacks)
    ignored an operator's config grant. A config.json that does not load grants nothing: ``resolve_setting``
    raises it, typed (D1).
    """
    raw = os.environ.get("MAXIM_AUTO_DOWNLOAD_MODELS", "").strip().lower()
    if raw:
        from maxim._offline import truthy  # the one canonical parser (#1315 step 0b)

        return truthy(raw)
    from maxim.runtime.config_loader import resolve_setting

    value, _source = resolve_setting("llm.auto_download")
    return bool(value)


def _soft_budget_gb() -> float | None:
    """Read MAXIM_DATA_BUDGET_GB env var, return None if unset / invalid."""
    raw = os.environ.get("MAXIM_DATA_BUDGET_GB", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
        return value if value > 0 else None
    except ValueError:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Decline memory (#1396, owner decision 2026-11-12): one run asks a question once
# ─────────────────────────────────────────────────────────────────────────────
# Module state under a lock, not a contextvar: Python threads do not inherit the caller's context, and the scope is
# opened on the main thread while gates may be reached from others. Since #1658 only the main thread asks
# (consent_interactive), so only its answers are remembered; a gate that does not ask neither reads nor writes the
# memory. Only an armed scope
# remembers; the CLI arms one per run (cli.py::_main_guarded opens it unarmed, _main_impl arms it after the subcommand
# dispatch) and per bare-maxim menu choice (cli.py::_run_menu_choice). The library and every subcommand never arm one,
# so they ask every time; the console's talk never asks.
_DECLINE_LOCK = threading.RLock()
_decline_depth = 0  # open scopes
_decline_armed = False  # the innermost scope remembers
_declined: set[str] = set()  # profiles the innermost scope's run answered "no" (or let time out) for


@contextmanager
def download_decline_scope(*, armed: bool) -> Iterator[None]:
    """One run's decline memory: entry saves the outer state and starts empty (armed or not); exit restores it.

    A stack, not a clear: an inner scope (a menu choice inside the CLI's run) neither inherits the outer "no"s nor
    wipes them, and an exception or Ctrl+C restores the outer state too. One global stack: open and exit scopes on
    one thread, last in first out (the CLI's two sites, both on the main thread; the scope pin in
    tests/unit/test_download_decline_memory_1396.py keeps it so). Any thread may ASK inside a scope.
    """
    global _decline_depth, _decline_armed, _declined
    with _DECLINE_LOCK:
        saved = (_decline_armed, _declined)
        _decline_depth += 1
        _decline_armed, _declined = armed, set()
    try:
        yield
    finally:
        with _DECLINE_LOCK:
            _decline_depth = max(0, _decline_depth - 1)  # a scope outliving a test reset never goes negative
            _decline_armed, _declined = saved


def arm_download_decline_memory() -> None:
    """Arm the innermost open :func:`download_decline_scope`: from here, a "no" at the prompt is not asked again.

    With no scope open, a WARNING and no effect: nothing would ever clear the memory.
    """
    global _decline_armed
    with _DECLINE_LOCK:
        if _decline_depth <= 0:
            logger.warning("arm_download_decline_memory: no download decline scope is open; nothing remembered")
            return
        _decline_armed = True


def _decline_memory_token() -> set[str] | None:
    """The asking scope's set, taken before the prompt: None when no armed scope is open."""
    with _DECLINE_LOCK:
        return _declined if _decline_armed else None


def _remember_decline(profile_name: str, token: set[str] | None) -> None:
    """Record a "no" in the scope that ASKED: if that scope exited while the prompt waited (a thread still at the
    prompt), the answer belongs to no current run and is dropped rather than landing in the outer scope."""
    with _DECLINE_LOCK:
        if token is not None and token is _declined:
            token.add(profile_name)


def _declined_earlier(profile_name: str) -> bool:
    with _DECLINE_LOCK:
        return _decline_armed and profile_name in _declined


def _reset_decline_memory_for_tests() -> None:
    """Back to no scope open (tests/conftest.py's autouse reset)."""
    global _decline_depth, _decline_armed, _declined
    with _DECLINE_LOCK:
        _decline_depth, _decline_armed, _declined = 0, False, set()


def ensure_available(
    profile_name: str,
    *,
    auto: bool | None = None,
    interactive: bool | None = None,
    logger: Any | None = None,
) -> bool:
    """Make sure the GGUF for ``profile_name`` is on disk; download if not.

    The single entry point used by ``build_primary_router`` (P5) and any
    other code path that needs to guarantee a profile's local file exists
    before it tries to load it. Composes the F0.1–F0.5 building blocks:
    storage preflight, advisory file lock, atomic download with size
    verification.

    Args:
        profile_name: Profile key from ``LLM_MODELS``.
        auto: Override the env-derived auto-download flag. ``True`` skips
            the prompt unconditionally; ``None`` (default) reads
            ``MAXIM_AUTO_DOWNLOAD_MODELS`` via :func:`_auto_download_enabled`.
        interactive: Override the tty check. ``None`` (default) asks only where
            :func:`consent_interactive` allows (the main thread, no running
            event loop), and then checks ``sys.stdin.isatty()``; elsewhere it
            never asks (#1658). ``False`` never asks; ``True`` forces the ask.
        logger: Logger for warnings; ``print`` for user-facing messages.

    Inside an armed :func:`download_decline_scope` (one CLI run), an answer of "no" or a timeout at the prompt is
    remembered: a later call for the same profile returns False without asking and prints how to grant it (#1396).

    Returns:
        True iff the file is on disk after this call (already-present or
        newly downloaded). False on any failure — caller should fall
        through to the next-smaller profile via tier re-walk.
    """
    import sys

    from maxim.runtime.llm_server import profile_has_local_file
    from maxim.utils.process_lock import LockContended, LockUnavailable, file_lock
    from maxim.utils.paths import data_home
    from maxim.utils.storage import can_download, format_report, report_storage

    if profile_has_local_file(profile_name):
        return True
    _offline.refuse_if_offline("models.download.ensure_available", f"{profile_name} is not on disk")  # before consent

    if profile_name not in llm_models():
        msg = (
            f"Auto-download skipped: profile '{profile_name}' is not in the LLM_MODELS "
            f"registry. Custom profiles must be downloaded manually — point "
            f"~/.maxim/config/llm.json at an existing GGUF file."
        )
        if logger is not None:
            logger.warning(msg)
        else:
            print(msg)
        return False

    info = llm_models()[profile_name]
    # User profiles added via ``maxim model add`` don't have a
    # known size_gb; profile_loader.py injects ``size_gb: None`` for
    # them. ``.get(key, default)`` only returns the default when the
    # key is ABSENT, not when the value is None — so guard against
    # both. 0.0 disables the soft-budget pre-check (acceptable for
    # user profiles where the operator chose the GGUF deliberately).
    raw_size = info.get("size_gb")
    size_gb = float(raw_size) if raw_size is not None else 0.0

    ok, reason = can_download(
        size_gb,
        headroom_gb=2.0,
        soft_budget_gb=_soft_budget_gb(),
    )
    if not ok:
        report = report_storage()
        print(f"\n  Cannot download '{profile_name}' ({size_gb:.1f} GB): {reason}\n")
        print(format_report(report))
        print("\n  Free up space (delete unused models with `maxim --delete-model NAME`) or")
        print("  raise MAXIM_DATA_BUDGET_GB and retry.\n")
        return False

    if interactive is None:
        interactive = consent_interactive()  # the default asks only where the rule allows (#1658 review round)
    auto_flag = _auto_download_enabled() if auto is None else bool(auto)
    is_tty = (sys.stdin.isatty() if interactive is None else bool(interactive)) if sys.stdin else False

    if not auto_flag:
        if is_tty:
            if _declined_earlier(profile_name):  # an answer this run already gave (#1396): not asked twice
                print(
                    f"\n  '{profile_name}' was declined earlier in this run, so it is not asked again. To download it,\n"
                    f"  from another terminal (a later check in this run, if any, picks the file up):\n"
                    f"    python -m maxim.models.download --llm {profile_name}\n"
                    f"  From the next run: --auto-download, or `maxim config set llm.auto_download true`.\n"
                )
                return False
            question = (
                f"\n  Maxim wants to download '{profile_name}' (~{size_gb:.1f} GB) "
                f"from HuggingFace.\n  Disk: {reason}\n  Proceed? [y/N] (30s timeout) "
            )
            asking_scope = _decline_memory_token()
            answer = _prompt_yes_no_with_timeout(question, timeout_s=30.0)
            if not answer:
                _remember_decline(profile_name, asking_scope)  # a "no" or a timeout; a no-op outside an armed scope
            if answer is None:
                print(
                    f"\n  Auto-download cancelled (timeout). Run with --auto-download "
                    f"to skip the prompt, or download manually:\n"
                    f"    python -m maxim.models.download --llm {profile_name}\n"
                )
                return False
            if not answer:
                print(
                    f"\n  Auto-download declined. Run manually when ready:\n"
                    f"    python -m maxim.models.download --llm {profile_name}\n"
                )
                return False
        elif interactive is False:
            # A caller that never asks (a backend's lazy load, on a worker thread): say so, and keep it off stdout
            # when the caller has a logger, since a print there lands in the middle of a live display (#1343).
            msg = (
                f"Profile '{profile_name}' is not downloaded, and this path does not ask. Grant it with "
                f"--auto-download or `maxim config set llm.auto_download true` (MAXIM_AUTO_DOWNLOAD_MODELS, when "
                f"set, overrides it), or download it: "
                f"python -m maxim.models.download --llm {profile_name}"
            )
            if logger is not None:
                logger.warning(msg)
            else:
                print(f"\n  {msg}\n")
            return False
        else:
            print(
                f"\n  Profile '{profile_name}' is not downloaded and stdin is not a tty.\n"
                f"  Either pass --auto-download (or set MAXIM_AUTO_DOWNLOAD_MODELS=1)\n"
                f"  or run manually:\n"
                f"    python -m maxim.models.download --llm {profile_name}\n"
            )
            return False

    # Acquire the download lock so two concurrent `maxim` invocations don't
    # race on the same target file.
    lock_path = data_home() / "util" / "download.lock"
    try:
        with file_lock(lock_path):
            # Re-check inside the lock — another process may have just
            # finished downloading the same profile while we were prompting.
            if profile_has_local_file(profile_name):
                return True
            return download_llm(profile_name)
    except LockContended:
        print(
            f"\n  Another maxim process is downloading models. Wait for it to finish, "
            f"or kill it and retry.\n  (lock file: {lock_path})\n"
        )
        return False
    except LockUnavailable as e:
        print(
            f"\n  Cannot lock the download ({e.strerror}): the data home's filesystem does not support file locks.\n"
            f"  Keep ~/.maxim on a local filesystem (not NFS without a lock daemon).\n  (lock file: {lock_path})\n"
        )
        return False


def consent_interactive(interactive: Literal[False] | None = None) -> Literal[False] | None:
    """Whether a consent gate may ask at a terminal: the one rule (#1658, owner decision OD-G).

    ``False``: never. ``None`` (the default): ask (where stdin is a terminal) only on the main thread outside a running
    event loop, the operator's own startup; anywhere else never, because a prompt there (a console talk request, the
    robot's wake-word rebuild, a campaign worker, an ``async def`` route on uvicorn's main-thread loop) blocks on a
    terminal nobody may be watching and can read a line typed for something else as consent. There the gate logs how
    to grant the download instead. Anything else raises ``TypeError``: no caller forces a prompt
    (``ensure_available(interactive=True)`` would ask even when stdin is not a terminal). :func:`ensure_available`
    applies this to its own default, and the preflight in ``build_primary_router``, ``build_run_router``'s check,
    ``ExecAgent`` and the CLI's local router decide here; a pin test refuses a consent site that asks
    ``threading.main_thread()`` itself.
    """
    import asyncio

    if interactive is False:
        return False
    if interactive is not None:
        raise TypeError(f"interactive must be False or None, not {interactive!r}")
    if threading.current_thread() is not threading.main_thread():
        return False
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return None  # the main thread, no loop running: the operator's startup
    return False  # a coroutine on the main thread's loop (uvicorn's): a request, not the startup


def router_model_problem(
    llm_router: Any,
    *,
    interactive: bool | None = None,
    declined: frozenset[str] | set[str] = frozenset(),
    logger: Any | None = None,
) -> str | None:
    """Why a built router's local model is unusable, after asking the consent gate for it, or None when it is usable.

    The one router-level check (#1343, #1396), moved here from ``cli.py`` (#1396 bullet 2) so every router build
    (:func:`consented_router`, ``runtime/lane_backends.py::build_run_router``) reaches it without importing the CLI.
    None when the router loads no local GGUF (its resolved backend is not llama_cpp: ``load_llm_config`` fills a
    ``.gguf`` ``model_path`` even for a cloud backend, so the path alone cannot say), when its file is present, when a
    provider that loads no local GGUF (a ``--cloud-fallback`` tail, a peer) is among its providers while the local
    file is missing (the router skips a provider that fails to load, so the run keeps its LLM, as before the check),
    or when the gate put the profile's file on disk and the router's own ``model_path`` now exists.

    Otherwise the cause, one of ``LocalModelUnavailable.CAUSES``: ``NOT_DOWNLOADED`` (the gate did not put a registry
    model on disk, or this build's preflight already left that profile missing: a profile in ``declined`` is not asked
    about again), ``NOT_IN_REGISTRY`` (no registry file to download, so it is placed by hand; the gate is still asked,
    and says so), ``MODEL_PATH_MISSING`` (the registry file is present, but the router loads its own ``model_path``,
    from llm.json or the quantization it is built from, which does not exist). ``interactive`` goes to
    :func:`ensure_available` (``False``: never ask, for a path off the main thread or mid-run). This never prints
    (#1396 bullet 2 review round): each cause is logged, and a CLI caller prints its own line.
    """
    from maxim.models.language.router import LLAMA_CPP_PROVIDER_TYPES, normalize_provider_type
    from maxim.models.language.types import LocalModelUnavailable as Unavailable

    cfg = getattr(llm_router, "cfg", None)
    backend = getattr(cfg, "backend", "") or "llama_cpp"
    if normalize_provider_type(backend) not in LLAMA_CPP_PROVIDER_TYPES:
        return None  # cloud, transformers, a peer: no local GGUF to load (load_llm_config fills model_path anyway)
    model_path = str(getattr(cfg, "model_path", "")).strip()
    if not model_path or os.path.exists(model_path):
        return None
    log = logger if logger is not None else logging.getLogger(__name__)
    if _another_provider_serves(getattr(cfg, "providers", None), backend, LLAMA_CPP_PROVIDER_TYPES):
        log.info("Local model %s is not on disk; the router's non-local provider serves instead", model_path)
        return None
    profile = str(getattr(cfg, "profile", "") or getattr(cfg, "model_base", "")).strip()
    if not profile:
        log.warning("The router's model %s is not on disk and names no profile to download", model_path)
        return Unavailable.NOT_IN_REGISTRY
    if profile in declined:
        log.info("Model %s was declined earlier in this build; not asking again", profile)
        return Unavailable.NOT_DOWNLOADED
    log.info("Model not found at %s — checking the download gate for %s", model_path, profile)
    if not ensure_available(profile, interactive=interactive, logger=log):
        return Unavailable.NOT_DOWNLOADED if profile in llm_models() else Unavailable.NOT_IN_REGISTRY
    if not os.path.exists(model_path):
        log.warning(
            "The router's model_path %s does not exist; point it at the downloaded %s file", model_path, profile
        )
        return Unavailable.MODEL_PATH_MISSING
    return None


def _another_provider_serves(providers: Any, backend: str, llama_types: tuple[str, ...]) -> bool:
    """True when the router's providers include one that loads no local GGUF (a cloud or peer provider), so a missing
    local file does not leave the router without a model (a ``--cloud-fallback`` tail; #1396 bullet 2 review round)."""
    from maxim.models.language.router import normalize_provider_type

    if not isinstance(providers, dict):
        return False
    for provider_cfg in providers.values():
        raw = (provider_cfg.get("type") or provider_cfg.get("backend")) if isinstance(provider_cfg, dict) else None
        if normalize_provider_type(raw or backend) not in llama_types:
            return True
    return False


#: :func:`consented_router`'s cause beside ``LocalModelUnavailable.CAUSES``: ``llm_config.enabled`` is False (llm.json
#: switches the LLM off), so no router is built. Not a missing model: no fix hint, no ``LocalModelUnavailable`` (#1680).
LLM_DISABLED = "llm_disabled"


def consented_router(
    llm_config: Any,
    *,
    interactive: bool | None = False,
    declined: frozenset[str] | set[str] = frozenset(),
    logger: Any | None = None,
) -> tuple[Any | None, str | None]:
    """An ``LLMRouter`` on ``llm_config`` whose local model is usable, or why not: ``(router, None)`` / ``(None, cause)``.

    The one place a router is built outside a lane manager (#1396 bullet 2, the review round's D43 fold): the CLI's
    foundry and ``--auto-curate`` router (``cli.py::_cli_local_router``, which asks at a terminal), ``ExecAgent``,
    ``runtime/lane_backends.py::build_run_router``'s fallback, the benchmark's paper writer and offline scripts. No
    lanes, no spawned server, no banner or decision record. ``interactive`` defaults to ``False`` (never ask: a missing
    model downloads only with a standing grant); a caller that may ask passes :func:`consent_interactive`'s answer.
    ``cause`` is one of ``LocalModelUnavailable.CAUSES``, for a caller that refuses the run, typed, or
    :data:`LLM_DISABLED` for a config whose LLM is switched off (checked here, once, for every caller; #1680). Never
    prints.
    """
    from maxim.models.language.config import require_known_prompt_styles, with_cloud_settings
    from maxim.models.language.router import LLMRouter

    if not llm_config.enabled:
        return None, LLM_DISABLED
    require_known_prompt_styles()  # refused before a model is asked for, as a lane manager's build does (#2097)
    router = LLMRouter(with_cloud_settings(llm_config))
    cause = router_model_problem(router, interactive=interactive, declined=declined, logger=logger)
    return (router, None) if cause is None else (None, cause)


def download_llm(
    model_name: str = DEFAULT_LLM,
    models_dir: str | Path | None = None,
) -> bool:
    """Download an LLM model.

    Args:
        model_name: Name of the model to download.
        models_dir: Directory to save the model.

    Returns:
        True if download succeeded, False otherwise.
    """
    if models_dir is None:
        models_dir = _llm_dir()
    if model_name not in llm_models():
        print(f"Unknown LLM model: {model_name}")
        print(f"Available models: {', '.join(llm_models().keys())}")
        return False

    model_info = llm_models()[model_name]
    models_dir = Path(models_dir)

    print(f"\nDownloading LLM: {model_name}")
    print(f"  {model_info['description']}")
    print(f"  Size: ~{model_info['size_gb']} GB")

    dest_path = models_dir / model_info["filename"]
    return download_file(
        model_info["url"],
        dest_path,
        model_info["filename"],
        expected_bytes=model_info.get("expected_bytes"),
    )


def delete_llm(
    model_name: str,
    models_dir: str | Path | None = None,
) -> bool:
    """Delete a downloaded LLM model to free disk space.

    Args:
        model_name: Name of the model to delete.
        models_dir: Directory where models are stored.

    Returns:
        True if the file was deleted, False if not found or on error.
    """
    if models_dir is None:
        models_dir = _llm_dir()
    models_dir = Path(models_dir)

    # Try the download registry first (exact filename)
    if model_name in llm_models():
        dest_path = models_dir / llm_models()[model_name]["filename"]
        if dest_path.is_file():
            size_gb = dest_path.stat().st_size / (1024**3)
            dest_path.unlink()
            print(f"Deleted {model_name}: {dest_path.name} ({size_gb:.1f} GB freed)")
            return True

    # Fallback: try resolving via build_model_path (handles case-insensitive
    # matching) — but ONLY for names that are actually KNOWN profiles.
    # load_llm_config resolves an UNKNOWN profile with the DEFAULT
    # model_base, so an unguarded fallback deletes the default model's GGUF
    # when the user typos a name (2026-08-04: the test suite deleted the
    # operator's real 4.4 GB mistral file this way — the config-side path
    # healing made the previously-dead resolution succeed). Deleting a
    # file the user did not name is the same silent-substitution class the
    # model_path fold closed; never fall through for unknown names.
    try:
        from maxim.models.language.config import get_profile, list_llm_profiles, normalize_llm_profile

        key = normalize_llm_profile(model_name) or model_name
        known_profile = get_profile(key) is not None or key in set(list_llm_profiles() or [])
        if known_profile:
            from maxim.models.language.config import load_llm_config

            cfg = load_llm_config(profile_override=model_name)
            model_path = Path(getattr(cfg, "model_path", "") or "")
            if model_path.is_file():
                size_gb = model_path.stat().st_size / (1024**3)
                model_path.unlink()
                print(f"Deleted {model_name}: {model_path.name} ({size_gb:.1f} GB freed)")
                return True
    except Exception:
        pass

    print(f"Model not found on disk: {model_name}")
    return False


def download_tts(
    model_name: str = DEFAULT_TTS,
    models_dir: str | Path | None = None,
) -> bool:
    """Download a TTS model.

    Args:
        model_name: Name of the model to download.
        models_dir: Directory to save the model.

    Returns:
        True if all files downloaded successfully, False otherwise.
    """
    if models_dir is None:
        models_dir = _tts_dir()
    if model_name not in TTS_MODELS:
        print(f"Unknown TTS model: {model_name}")
        print(f"Available models: {', '.join(TTS_MODELS.keys())}")
        return False

    model_info = TTS_MODELS[model_name]
    models_dir = Path(models_dir)

    print(f"\nDownloading TTS: {model_name}")
    print(f"  {model_info['description']}")
    print(f"  Size: ~{model_info['size_mb']} MB")

    for file_info in model_info["files"]:
        dest_path = models_dir / file_info["filename"]
        if not download_file(
            file_info["url"],
            dest_path,
            file_info["filename"],
            expected_bytes=file_info.get("expected_bytes"),
            expected_sha256=file_info.get("sha256"),
        ):
            logger.warning("TTS voice %s: %s failed to download or verify", model_name, file_info["filename"])
            return False  # stop at the first failure: a half-provisioned voice is reported, not loaded
    return True


def ensure_tts_voice(
    model_name: str = DEFAULT_TTS,
    *,
    auto: bool | None = None,
    interactive: bool | None = None,
    models_dir: str | Path | None = None,
) -> bool:
    """Make sure a Piper voice is on disk and VERIFIED; download it if not (#1268 follow-up F1).

    The voice's files are pinned in :data:`TTS_MODELS` (one HF commit, size + sha256 each). Present files are hashed
    (about a second for ~63 MB), so an earlier unverified or corrupted copy is replaced, not trusted. Otherwise, in
    order: the storage preflight, consent (``auto``, else ``MAXIM_AUTO_DOWNLOAD_MODELS``, else a tty prompt; a
    headless caller without consent is refused), then the voice's OWN lock (``download-tts-<name>.lock``, so a long
    GGUF download holding ``download.lock`` never blocks a robot's sign-in voice), a re-check, and the download.

    A device bootstrap calls this through :class:`maxim.models.audio.tts.VoiceProvisioner` with ``auto=True``
    (deploying the robot app is the consent); a desktop ``maxim serve`` never calls it.

    Returns True iff every file of the voice is present and verified after the call.
    """
    import sys

    from maxim.utils.paths import data_home
    from maxim.utils.process_lock import LockContended, LockUnavailable, file_lock
    from maxim.utils.storage import can_download

    info = TTS_MODELS.get(model_name)
    if info is None:
        logger.warning("Unknown TTS voice %r (known: %s)", model_name, ", ".join(TTS_MODELS))
        return False
    tts_dir = Path(models_dir) if models_dir is not None else Path(_tts_dir())

    def verified() -> bool:
        for f in info["files"]:
            path = tts_dir / f["filename"]
            sha = f.get("sha256")
            if not path.exists() or (sha is not None and not _file_matches(path, f.get("expected_bytes"), sha)):
                return False
        return True

    if verified():
        return True
    _offline.refuse_if_offline(
        "models.download.ensure_tts_voice", f"{model_name} is not verified on disk"
    )  # before consent
    ok, reason = can_download(float(info.get("size_mb", 0)) / 1024.0, headroom_gb=0.5, soft_budget_gb=_soft_budget_gb())
    if not ok:
        logger.warning("Cannot download TTS voice %s: %s", model_name, reason)
        return False
    consent = _auto_download_enabled() if auto is None else bool(auto)
    if not consent:
        try:
            is_tty = (sys.stdin.isatty() if interactive is None else bool(interactive)) if sys.stdin else False
        except ValueError:  # a closed stdin (a daemon): not a terminal
            is_tty = False
        answer = (
            _prompt_yes_no_with_timeout(
                f"\n  Maxim wants to download the TTS voice '{model_name}' (~{info.get('size_mb')} MB). Proceed? [y/N] "
            )
            if is_tty
            else None
        )
        if not answer:
            logger.warning(
                "TTS voice %s is not provisioned; run `python -m maxim.models.download --tts %s`",
                model_name,
                model_name,
            )
            return False
    try:
        with file_lock(data_home() / "util" / f"download-tts-{model_name}.lock"):
            return verified() or (download_tts(model_name, tts_dir) and verified())
    except LockContended:
        logger.warning("Another process is downloading TTS voice %s; try again shortly", model_name)
        return False
    except LockUnavailable as e:
        logger.warning(
            "Cannot lock the TTS voice %s download (%s): the data home's filesystem does not support file locks",
            model_name,
            e.strerror,
        )
        return False


def download_vision(
    model_name: str = DEFAULT_VISION,
    models_dir: str | Path | None = None,
) -> bool:
    """Download a vision model (RTMDet or RTMPose ONNX).

    Args:
        model_name: Name of the model to download.
        models_dir: Directory to save the model.

    Returns:
        True if download succeeded, False otherwise.
    """
    if models_dir is None:
        models_dir = _vision_dir()
    if model_name not in VISION_MODELS:
        print(f"Unknown vision model: {model_name}")
        print(f"Available models: {', '.join(VISION_MODELS.keys())}")
        return False

    model_info = VISION_MODELS[model_name]
    models_dir = Path(models_dir)

    print(f"\nDownloading Vision: {model_name}")
    print(f"  {model_info['description']}")
    print(f"  Size: ~{model_info['size_mb']} MB")

    if model_info.get("archive"):
        # Download zip, extract the .onnx file
        import tempfile
        import zipfile

        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        # Remove any stale temp file so download_file doesn't skip it
        tmp_path.unlink(missing_ok=True)

        if not download_file(model_info["url"], tmp_path, f"{model_name} (archive)"):
            tmp_path.unlink(missing_ok=True)
            return False

        try:
            models_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(tmp_path, "r") as zf:
                # Find the .onnx file inside
                onnx_files = [n for n in zf.namelist() if n.endswith(".onnx")]
                if not onnx_files:
                    print("  No .onnx file found in archive")
                    return False
                for onnx_name in onnx_files:
                    dest = models_dir / model_info["filename"]
                    with zf.open(onnx_name) as src, open(dest, "wb") as dst:
                        import shutil

                        shutil.copyfileobj(src, dst)
                    print(f"  Extracted: {dest}")
            return True
        except Exception as e:
            print(f"  Extract failed: {e}")
            return False
        finally:
            tmp_path.unlink(missing_ok=True)
    else:
        dest_path = models_dir / model_info["filename"]
        return download_file(model_info["url"], dest_path, model_info["filename"])


def list_models() -> None:
    """Print available models."""
    print("\n=== Available LLM Models ===")
    print(f"(Default: {DEFAULT_LLM})\n")

    for name, info in llm_models().items():
        marker = " [recommended]" if name == DEFAULT_LLM else ""
        print(f"  {name}{marker}")
        print(f"    {info['description']}")
        print(f"    Size: ~{info['size_gb']} GB")
        print()

    print("\n=== Available TTS Models ===")
    print(f"(Default: {DEFAULT_TTS})\n")

    for name, info in TTS_MODELS.items():
        marker = " [recommended]" if name == DEFAULT_TTS else ""
        print(f"  {name}{marker}")
        print(f"    {info['description']}")
        print(f"    Size: ~{info['size_mb']} MB")
        print()

    print("\n=== Available Vision Models ===")
    print("(Default: all)\n")

    for name, info in VISION_MODELS.items():
        print(f"  {name}")
        print(f"    {info['description']}")
        print(f"    Size: ~{info['size_mb']} MB")
        print()


def check_models(
    llm_dir: str | Path | None = None,
    tts_dir: str | Path | None = None,
    vision_dir: str | Path | None = None,
) -> dict[str, bool]:
    """Check which models are already downloaded.

    Returns:
        Dict mapping model names to whether they exist.
    """
    llm_dir = Path(llm_dir or _llm_dir())
    tts_dir = Path(tts_dir or _tts_dir())
    vision_dir = Path(vision_dir or _vision_dir())

    status = {}

    for name, info in llm_models().items():
        path = llm_dir / info["filename"]
        status[f"llm:{name}"] = path.exists()

    for name, info in TTS_MODELS.items():
        # TTS model is complete if all files exist
        all_exist = all((tts_dir / f["filename"]).exists() for f in info["files"])
        status[f"tts:{name}"] = all_exist

    for name, info in VISION_MODELS.items():
        path = vision_dir / info["filename"]
        status[f"vision:{name}"] = path.exists()

    return status


def print_status(
    llm_dir: str | Path | None = None,
    tts_dir: str | Path | None = None,
    vision_dir: str | Path | None = None,
) -> None:
    """Print status of downloaded models."""
    status = check_models(llm_dir, tts_dir, vision_dir)

    print("\n=== Model Status ===\n")

    print("LLM Models:")
    for name in llm_models():
        key = f"llm:{name}"
        icon = "[x]" if status.get(key) else "[ ]"
        print(f"  {icon} {name}")

    print("\nTTS Models:")
    for name in TTS_MODELS:
        key = f"tts:{name}"
        icon = "[x]" if status.get(key) else "[ ]"
        print(f"  {icon} {name}")

    print("\nVision Models:")
    for name in VISION_MODELS:
        key = f"vision:{name}"
        icon = "[x]" if status.get(key) else "[ ]"
        print(f"  {icon} {name}")

    print()


def enable_llm_config(
    model_name: str = DEFAULT_LLM,
    config_path: str | Path | None = None,
) -> bool:
    """Enable LLM in config and set the model.

    Args:
        model_name: Model to set as active.
        config_path: Path to llm.json config.

    Returns:
        True if config was updated, False otherwise.
    """
    import json

    if config_path is None:
        # Write to the SAME file load_llm_config will read (2026-08-03 fix,
        # refined by the two-lens fold). The pre-fix code opened
        # resolve_config's result for writing — the BUNDLED template when
        # ~/.maxim/config/llm.json is absent (PermissionError on an
        # installed wheel, or silent mutation of bundled defaults). An
        # intermediate fix seeded the user config from the full template,
        # but that permanently SHADOWED a developer checkout's
        # data/util/llm.json (max_tokens 1024, richer profiles) with the
        # template's max_tokens 128 — read/write symmetry is the actual
        # invariant: update the first existing discovery candidate; only
        # when none exists, create a MINIMAL user config carrying exactly
        # the keys this function writes.
        from maxim.models.language.config import llm_config_file
        from maxim.utils.paths import user_config

        found = llm_config_file()  # the loader's own file (#1806 PR 0: one resolver, no CWD candidate)
        allow_create = found is None
        config_path = Path(found) if found else user_config() / "llm.json"
    else:
        # Explicit path keeps the historical contract: it must exist.
        allow_create = False
    config_path = Path(config_path)

    if not config_path.exists() and not allow_create:
        print(f"Config not found: {config_path}")
        return False

    try:
        from maxim.utils.atomic_io import atomic_write_json

        if config_path.exists():
            with open(config_path) as f:
                config = json.load(f)
            if not isinstance(config, dict):
                print(f"Config is not a JSON object: {config_path}")
                return False
        else:
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config = {}

        config["enabled"] = True
        config["profile"] = model_name

        atomic_write_json(str(config_path), config)

        print(f"Updated {config_path}:")
        print("  enabled: true")
        print(f"  profile: {model_name}")
        return True

    except Exception as e:
        print(f"Failed to update config: {e}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# CLI Interface
# ─────────────────────────────────────────────────────────────────────────────


def main() -> int:
    """CLI entry point."""
    from maxim.exceptions import ConfigurationError
    from maxim.runtime.config_loader import engage_offline_and_require_loadable_config

    try:
        # First, before any subprocess or socket (#1315 item 10b); a config.json that does not load refuses (V20, D1).
        engage_offline_and_require_loadable_config()
    except ConfigurationError as e:
        fix = getattr(e, "fix_hint", None)
        print(f"✗ {e}" + (f"\n  → {fix}" if fix else ""), file=sys.stderr)
        return 2
    parser = argparse.ArgumentParser(
        description="Download models for Maxim (LLM, TTS, and Vision)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --llm                      # Download default LLM (smollm-1.7b)
  %(prog)s --llm mistral-7b-instruct-v0.2  # Download Mistral 7B
  %(prog)s --tts                      # Download default TTS voice
  %(prog)s --vision                   # Download vision models (RTMDet + RTMPose)
  %(prog)s --all                      # Download default LLM + TTS + Vision
  %(prog)s --list                     # List available models
  %(prog)s --status                   # Show downloaded models
  %(prog)s --enable                   # Enable LLM in config
""",
    )

    parser.add_argument(
        "--llm",
        nargs="?",
        const=DEFAULT_LLM,
        metavar="MODEL",
        help=f"Download LLM model (default: {DEFAULT_LLM})",
    )
    parser.add_argument(
        "--tts",
        nargs="?",
        const=DEFAULT_TTS,
        metavar="MODEL",
        help=f"Download TTS model (default: {DEFAULT_TTS})",
    )
    parser.add_argument(
        "--vision",
        action="store_true",
        help="Download vision models (RTMDet + RTMPose ONNX, Apache 2.0)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download default LLM, TTS, and Vision models",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available models",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show status of downloaded models",
    )
    parser.add_argument(
        "--enable",
        action="store_true",
        help="Enable LLM in config after download",
    )
    parser.add_argument(
        "--llm-dir",
        type=str,
        default=None,
        help="LLM models directory (default: ~/.maxim/models/LLM)",
    )
    parser.add_argument(
        "--tts-dir",
        type=str,
        default=None,
        help="TTS models directory (default: ~/.maxim/models/tts)",
    )
    parser.add_argument(
        "--vision-dir",
        type=str,
        default=None,
        help="Vision models directory (default: ~/.maxim/models/YOLO)",
    )

    args = parser.parse_args()

    # Handle --list
    if args.list:
        list_models()
        return 0

    # Handle --status
    if args.status:
        print_status(args.llm_dir, args.tts_dir, args.vision_dir)
        return 0

    # Handle --all
    if args.all:
        args.llm = DEFAULT_LLM
        args.tts = DEFAULT_TTS
        args.vision = True

    # Track what was downloaded
    downloaded_llm = None

    # Download LLM
    if args.llm:
        if download_llm(args.llm, args.llm_dir):
            downloaded_llm = args.llm
            print(f"\nLLM model ready: {args.llm}")
        else:
            print(f"\nFailed to download LLM: {args.llm}")
            return 1

    # Download TTS
    if args.tts:
        if download_tts(args.tts, args.tts_dir):
            print(f"\nTTS model ready: {args.tts}")
        else:
            print(f"\nFailed to download TTS: {args.tts}")
            return 1

    # Download Vision models
    if args.vision:
        for vname in VISION_MODELS:
            if download_vision(vname, args.vision_dir):
                print(f"\nVision model ready: {vname}")
            else:
                print(f"\nFailed to download vision model: {vname}")
                return 1

    # Enable LLM in config if requested
    if args.enable and downloaded_llm:
        print()
        enable_llm_config(downloaded_llm)

    # Show help if no action specified
    if not (args.llm or args.tts or args.vision or args.all or args.list or args.status):
        parser.print_help()
        return 0

    print("\nDone!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
