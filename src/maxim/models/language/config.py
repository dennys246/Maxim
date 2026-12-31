"""LLM configuration — profiles, quantization, and config loading.

Extracted from router.py for modularity. Contains all config data
(builtin profiles, quantization levels, aliases) and the
load_llm_config() function that assembles LLMConfig from JSON files,
environment variables, and builtin defaults.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

from maxim.models.language.prompt_formats import DEFAULT_PROMPT_STYLE

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Quantization levels
# ─────────────────────────────────────────────────────────────────────────────

# Quantization levels ordered by quality (higher = better quality, larger size)
QUANTIZATION_LEVELS: dict[str, dict[str, Any]] = {
    "Q2_K": {"bits": 2, "description": "Smallest, lowest quality", "suffix": "Q2_K"},
    "Q3_K_S": {"bits": 3, "description": "Very small, low quality", "suffix": "Q3_K_S"},
    "Q3_K_M": {"bits": 3, "description": "Small, low quality", "suffix": "Q3_K_M"},
    "Q3_K_L": {"bits": 3, "description": "Small, better quality", "suffix": "Q3_K_L"},
    "Q4_0": {"bits": 4, "description": "Medium, legacy format", "suffix": "Q4_0"},
    "Q4_K_S": {"bits": 4, "description": "Medium, good balance", "suffix": "Q4_K_S"},
    "Q4_K_M": {"bits": 4, "description": "Medium, recommended default", "suffix": "Q4_K_M"},
    "Q5_0": {"bits": 5, "description": "Large, legacy format", "suffix": "Q5_0"},
    "Q5_K_S": {"bits": 5, "description": "Large, high quality", "suffix": "Q5_K_S"},
    "Q5_K_M": {"bits": 5, "description": "Large, higher quality", "suffix": "Q5_K_M"},
    "Q6_K": {"bits": 6, "description": "Very large, very high quality", "suffix": "Q6_K"},
    "Q8_0": {"bits": 8, "description": "Largest, near-original quality", "suffix": "Q8_0"},
    "F16": {"bits": 16, "description": "Full precision float16", "suffix": "F16"},
    "F32": {"bits": 32, "description": "Full precision float32", "suffix": "F32"},
}

DEFAULT_QUANTIZATION = "Q4_K_M"


def list_quantization_levels() -> list[str]:
    """Return available quantization levels ordered by size (smallest first)."""
    return sorted(QUANTIZATION_LEVELS.keys(), key=lambda k: (QUANTIZATION_LEVELS[k]["bits"], k))


def get_quantization_info(level: str) -> dict[str, Any] | None:
    """Get info about a quantization level."""
    normalized = str(level or "").strip().upper().replace("-", "_")
    return QUANTIZATION_LEVELS.get(normalized)


# ─────────────────────────────────────────────────────────────────────────────
# Profile aliases and builtin profiles
# ─────────────────────────────────────────────────────────────────────────────

_PROFILE_ALIASES: dict[str, str] = {
    "mistral": "mistral-7b-instruct-v0.2",
    "mistral-7b": "mistral-7b-instruct-v0.2",
    "mistral-7b-instruct": "mistral-7b-instruct-v0.2",
    "mixtral": "mixtral-8x7b-instruct",
    "mixtral-8x7b": "mixtral-8x7b-instruct",
    "smollm": "smollm-1.7b-instruct",
    "smollm-1.7b": "smollm-1.7b-instruct",
    "smollm-1.7b-instruct": "smollm-1.7b-instruct",
    # Llama models
    "llama2": "llama-2-7b-chat",
    "llama2-7b": "llama-2-7b-chat",
    "llama2-13b": "llama-2-13b-chat",
    "llama3": "llama-3-8b-instruct",
    "llama3-8b": "llama-3-8b-instruct",
    "llama-3.1-70b": "llama-3.1-70b-instruct",
    "llama3.1-70b": "llama-3.1-70b-instruct",
    "llama70b": "llama-3.1-70b-instruct",
    # Phi models
    "phi2": "phi-2",
    "phi3": "phi-3-mini-4k-instruct",
    "phi3-mini": "phi-3-mini-4k-instruct",
    # Qwen models
    "qwen": "qwen2-7b-instruct",
    "qwen2": "qwen2-7b-instruct",
    "qwen2-7b": "qwen2-7b-instruct",
    "qwen2.5-14b": "qwen2.5-14b-instruct",
    "qwen2.5": "qwen2.5-14b-instruct",
    "qwen14b": "qwen2.5-14b-instruct",
    "qwen2.5-32b": "qwen2.5-32b-instruct",
    "qwen32b": "qwen2.5-32b-instruct",
    # Gemma models
    "gemma": "gemma-2b-it",
    "gemma-2b": "gemma-2b-it",
    "gemma-7b": "gemma-7b-it",
    # PyTorch/Transformers variants (for Blackwell GPU support)
    "smollm-torch": "smollm-1.7b-instruct-torch",
    "mistral-torch": "mistral-7b-instruct-torch",
    "llama3-torch": "llama3-8b-instruct-torch",
    "phi3-torch": "phi3-mini-torch",
    # Cloud providers (Anthropic)
    "claude": "claude-sonnet-4-6",
    "claude-sonnet": "claude-sonnet-4-6",
    "claude-haiku": "claude-haiku-4-5-20251001",
    "claude-opus": "claude-opus-4-6",
    # Cloud providers (OpenAI)
    "gpt4o": "gpt-4o",
    "gpt-4o": "gpt-4o",
    "gpt4o-mini": "gpt-4o-mini",
    "gpt-4o-mini": "gpt-4o-mini",
}

_BUILTIN_PROFILES: dict[str, dict[str, Any]] = {
    "mistral-7b-instruct-v0.2": {
        "backend": "llama_cpp",
        "model": "mistral-7b-instruct-v0.2",
        "model_base": "mistral-7b-instruct-v0.2",
        "prompt_style": "mistral_instruct",
        "stop": ["</s>"],
        "n_ctx": 4096,
        # Architecture metadata for P4c dynamic n_ctx sizing (see
        # peer_leader_flexibility_plan). weights_gb is the Q4_K_M GGUF
        # size (4.07 GB measured from bartowski/TheBloke HF metadata).
        # GQA: 32 attention heads / 4 = 8 KV heads. kv_type_bytes=2
        # is f16 KV cache (llama.cpp default without --type_k/--type_v).
        "arch": {
            "n_layers": 32,
            "n_kv_heads": 8,
            "head_dim": 128,
            "kv_type_bytes": 2,
            "weights_gb": 4.1,
        },
    },
    "mixtral-8x7b-instruct": {
        "backend": "llama_cpp",
        "model": "mixtral-8x7b-instruct",
        "model_base": "Mixtral-8x7B-Instruct-v0.1",
        "prompt_style": "mistral_instruct",
        "stop": ["</s>"],
        "n_ctx": 32768,
        # Mistral Mixtral-8x7B-Instruct-v0.1 published arch: 32 layers,
        # 32 attention heads, 8 KV heads (GQA ratio 4), hidden_size 4096
        # → head_dim 128. MoE: 8 experts with top-2 routing per token,
        # but ALL experts must reside in memory simultaneously, so the
        # VRAM/RAM footprint reflects the full ~26.4 GB Q4_K_M weights.
        # Q4_K_M GGUF: 26.44 GB measured (bartowski).
        "arch": {
            "n_layers": 32,
            "n_kv_heads": 8,
            "head_dim": 128,
            "kv_type_bytes": 2,
            "weights_gb": 26.4,
        },
    },
    "smollm-1.7b-instruct": {
        "backend": "llama_cpp",
        "model": "smollm-1.7b-instruct",
        "model_base": "smollm-1.7b-instruct",
        "prompt_style": "chatml",
        "stop": ["<|im_end|>", "</s>"],
        "n_ctx": 4096,
        # HuggingFaceTB/SmolLM-1.7B-Instruct config: 24 layers,
        # 32 attention heads, 32 KV heads (MHA, no GQA on the
        # smaller SmolLM variants), hidden_size 2048 → head_dim 64.
        # Q4_K_M GGUF: 0.98 GB measured.
        "arch": {
            "n_layers": 24,
            "n_kv_heads": 32,
            "head_dim": 64,
            "kv_type_bytes": 2,
            "weights_gb": 1.0,
        },
    },
    "llama-2-7b-chat": {
        "backend": "llama_cpp",
        "model": "llama-2-7b-chat",
        "model_base": "llama-2-7b-chat",
        "prompt_style": "llama2_chat",
        "stop": ["</s>"],
        "n_ctx": 4096,
        # Llama 2 7B published arch: 32 layers, 32 attention heads,
        # 32 KV heads (MHA — GQA wasn't introduced until Llama 2 70B),
        # hidden_size 4096 → head_dim 128.
        # Q4_K_M GGUF: ~3.83 GB (TheBloke; not in our HF scrape because
        # meta-llama repos are gated behind auth).
        "arch": {
            "n_layers": 32,
            "n_kv_heads": 32,
            "head_dim": 128,
            "kv_type_bytes": 2,
            "weights_gb": 3.9,
        },
    },
    "llama-2-13b-chat": {
        "backend": "llama_cpp",
        "model": "llama-2-13b-chat",
        "model_base": "llama-2-13b-chat",
        "prompt_style": "llama2_chat",
        "stop": ["</s>"],
        "n_ctx": 4096,
        # Llama 2 13B published arch: 40 layers, 40 attention heads,
        # 40 KV heads (MHA), hidden_size 5120 → head_dim 128.
        # Q4_K_M GGUF: ~7.37 GB (TheBloke).
        "arch": {
            "n_layers": 40,
            "n_kv_heads": 40,
            "head_dim": 128,
            "kv_type_bytes": 2,
            "weights_gb": 7.4,
        },
    },
    "llama-3-8b-instruct": {
        "backend": "llama_cpp",
        "model": "llama-3-8b-instruct",
        "model_base": "Meta-Llama-3-8B-Instruct",
        "prompt_style": "llama3_instruct",
        "stop": ["<|eot_id|>"],
        "n_ctx": 8192,
        # Meta Llama 3 8B published arch: 32 layers, 32 attention
        # heads, 8 KV heads (GQA ratio 4), hidden_size 4096 → head_dim 128.
        # Q4_K_M GGUF: 4.58 GB measured (QuantFactory).
        "arch": {
            "n_layers": 32,
            "n_kv_heads": 8,
            "head_dim": 128,
            "kv_type_bytes": 2,
            "weights_gb": 4.6,
        },
    },
    "llama-3.1-70b-instruct": {
        "backend": "llama_cpp",
        "model": "llama-3.1-70b-instruct",
        "model_base": "Meta-Llama-3.1-70B-Instruct",
        "prompt_style": "llama3_instruct",
        "stop": ["<|eot_id|>"],
        "n_ctx": 32768,
        # Meta Llama 3.1 70B published arch: 80 layers, 64 attention
        # heads, 8 KV heads (GQA ratio 8), hidden_size 8192 → head_dim 128.
        # The training-time n_ctx ceiling is 131072 (128K); the 32K cap
        # above is the conservative production default — long-context
        # inference at 128K on 70B-Q4 needs 64 GB+ of unified memory.
        # Q4_K_M GGUF: 42.52 GB measured (bartowski). Borderline on
        # 48 GB Apple Silicon (leaves ~6 GB for KV cache + OS); fully
        # comfortable on 64 GB+.
        "arch": {
            "n_layers": 80,
            "n_kv_heads": 8,
            "head_dim": 128,
            "kv_type_bytes": 2,
            "weights_gb": 42.5,
        },
    },
    "phi-2": {
        "backend": "llama_cpp",
        "model": "phi-2",
        "model_base": "phi-2",
        "prompt_style": "phi",
        "stop": ["<|endoftext|>"],
        "n_ctx": 2048,
        # Microsoft phi-2 published arch: 32 layers, 32 attention heads,
        # 32 KV heads (MHA), hidden_size 2560 → head_dim 80.
        # Q4_K_M GGUF: 1.67 GB measured (TheBloke).
        "arch": {
            "n_layers": 32,
            "n_kv_heads": 32,
            "head_dim": 80,
            "kv_type_bytes": 2,
            "weights_gb": 1.7,
        },
    },
    "phi-3-mini-4k-instruct": {
        "backend": "llama_cpp",
        "model": "phi-3-mini-4k-instruct",
        "model_base": "Phi-3-mini-4k-instruct",
        "prompt_style": "phi3",
        "stop": ["<|end|>", "<|endoftext|>"],
        "n_ctx": 4096,
        # Microsoft Phi-3-mini-4k published arch: 32 layers, 32
        # attention heads, 32 KV heads (MHA for the mini variant;
        # the medium variant uses GQA), hidden_size 3072 → head_dim 96.
        # Q4_K_M GGUF: ~2.3 GB (microsoft/Phi-3-mini-4k-instruct-gguf).
        "arch": {
            "n_layers": 32,
            "n_kv_heads": 32,
            "head_dim": 96,
            "kv_type_bytes": 2,
            "weights_gb": 2.3,
        },
    },
    "qwen2.5-14b-instruct": {
        "backend": "llama_cpp",
        "model": "qwen2.5-14b-instruct",
        "model_base": "Qwen2.5-14B-Instruct",
        "prompt_style": "chatml",
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "n_ctx": 32768,
        # Alibaba Qwen2.5-14B-Instruct published arch: 48 layers,
        # 40 attention heads, 8 KV heads (GQA ratio 5), hidden_size
        # 5120 → head_dim 128.
        # Q4_K_M GGUF: 8.37 GB measured (bartowski). The 32K declared
        # n_ctx above is the training-time ceiling; actual runtime
        # n_ctx on tight hardware is computed dynamically by P4c's
        # estimate_max_ctx (e.g., 16 GB VRAM caps it at ~4K f16 KV).
        "arch": {
            "n_layers": 48,
            "n_kv_heads": 8,
            "head_dim": 128,
            "kv_type_bytes": 2,
            "weights_gb": 8.4,
        },
    },
    "qwen2.5-32b-instruct": {
        "backend": "llama_cpp",
        "model": "qwen2.5-32b-instruct",
        "model_base": "Qwen2.5-32B-Instruct",
        "prompt_style": "chatml",
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "n_ctx": 32768,
        # Alibaba Qwen2.5-32B-Instruct published arch: 64 layers,
        # 40 attention heads, 8 KV heads (GQA ratio 5), hidden_size
        # 5120 → head_dim 128. Same GQA shape as the 14B sibling.
        # Q4_K_M GGUF: 19.85 GB measured (bartowski). Comfortable on
        # 48 GB Apple Silicon; the "I bought a Mac with unified memory
        # for this" default per the leader-UX plan doc.
        "arch": {
            "n_layers": 64,
            "n_kv_heads": 8,
            "head_dim": 128,
            "kv_type_bytes": 2,
            "weights_gb": 19.9,
        },
    },
    "qwen2-7b-instruct": {
        "backend": "llama_cpp",
        "model": "qwen2-7b-instruct",
        "model_base": "Qwen2-7B-Instruct",
        "prompt_style": "chatml",
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "n_ctx": 8192,
        # Alibaba Qwen2-7B-Instruct published arch: 28 layers,
        # 28 attention heads, 4 KV heads (GQA ratio 7), hidden_size
        # 3584 → head_dim 128.
        # Q4_K_M GGUF: 4.36 GB measured (Qwen/Qwen2-7B-Instruct-GGUF).
        "arch": {
            "n_layers": 28,
            "n_kv_heads": 4,
            "head_dim": 128,
            "kv_type_bytes": 2,
            "weights_gb": 4.4,
        },
    },
    "gemma-2b-it": {
        "backend": "llama_cpp",
        "model": "gemma-2b-it",
        "model_base": "gemma-2b-it",
        "prompt_style": "gemma",
        "stop": ["<end_of_turn>"],
        "n_ctx": 8192,
        # Google Gemma 1 2B published arch: 18 layers, 8 attention
        # heads, 1 KV head (MQA — a single shared KV head), hidden_size
        # 2048, head_dim 256 (head_dim * num_heads != hidden_size
        # because Gemma uses separate projection). kv_type_bytes is
        # still f16. Weights ~1.5 GB.
        "arch": {
            "n_layers": 18,
            "n_kv_heads": 1,
            "head_dim": 256,
            "kv_type_bytes": 2,
            "weights_gb": 1.5,
        },
    },
    "gemma-7b-it": {
        "backend": "llama_cpp",
        "model": "gemma-7b-it",
        "model_base": "gemma-7b-it",
        "prompt_style": "gemma",
        "stop": ["<end_of_turn>"],
        "n_ctx": 8192,
        # Google Gemma 1 7B published arch: 28 layers, 16 attention
        # heads, 16 KV heads (MHA), hidden_size 3072, head_dim 256
        # (Gemma uses the same "large heads, non-standard ratio"
        # pattern as Gemma 2B). Weights ~5.0 GB Q4_K_M.
        "arch": {
            "n_layers": 28,
            "n_kv_heads": 16,
            "head_dim": 256,
            "kv_type_bytes": 2,
            "weights_gb": 5.0,
        },
    },
    # PyTorch/Transformers profiles (for Blackwell GPU support)
    "smollm-1.7b-instruct-torch": {
        "backend": "pytorch",
        "model": "smollm-1.7b-instruct",
        "model_base": "HuggingFaceTB/SmolLM-1.7B-Instruct",
        "prompt_style": "chatml",
        "stop": ["<|im_end|>"],
        "n_ctx": 2048,
        "quantization": "F16",
    },
    "mistral-7b-instruct-torch": {
        "backend": "pytorch",
        "model": "mistral-7b-instruct-v0.2",
        "model_base": "mistralai/Mistral-7B-Instruct-v0.2",
        "prompt_style": "mistral_instruct",
        "stop": ["</s>"],
        "n_ctx": 4096,
        "quantization": "F16",
    },
    "llama3-8b-instruct-torch": {
        "backend": "pytorch",
        "model": "llama-3-8b-instruct",
        "model_base": "meta-llama/Meta-Llama-3-8B-Instruct",
        "prompt_style": "llama3_instruct",
        "stop": ["<|eot_id|>"],
        "n_ctx": 8192,
        "quantization": "F16",
    },
    "phi3-mini-torch": {
        "backend": "pytorch",
        "model": "phi-3-mini-4k-instruct",
        "model_base": "microsoft/Phi-3-mini-4k-instruct",
        "prompt_style": "phi3",
        "stop": ["<|end|>"],
        "n_ctx": 4096,
        "quantization": "F16",
    },
    # Cloud providers (Anthropic). prompt_cache marks the system prompt as
    # cacheable (cache_read_input_tokens do NOT count toward ITPM on Sonnet
    # 4.x / Haiku 4.5 / Opus 4.x). See
    # docs/plans/archive/prompt_caching_for_cloud_backends.md.
    "claude-sonnet-4-6": {
        "backend": "anthropic",
        "model": "claude-sonnet-4-6",
        "model_base": "claude-sonnet-4-6",
        "prompt_style": "chatml",
        "n_ctx": 200000,
        "cloud": True,
        "api_key_env": "ANTHROPIC_API_KEY",
        "prompt_cache": True,
    },
    "claude-haiku-4-5-20251001": {
        "backend": "anthropic",
        "model": "claude-haiku-4-5-20251001",
        "model_base": "claude-haiku-4-5-20251001",
        "prompt_style": "chatml",
        "n_ctx": 200000,
        "cloud": True,
        "api_key_env": "ANTHROPIC_API_KEY",
        "prompt_cache": True,
    },
    "claude-opus-4-6": {
        "backend": "anthropic",
        "model": "claude-opus-4-6",
        "model_base": "claude-opus-4-6",
        "prompt_style": "chatml",
        "n_ctx": 200000,
        "cloud": True,
        "api_key_env": "ANTHROPIC_API_KEY",
        "prompt_cache": True,
    },
    # Cloud providers (OpenAI). prompt_cache here gates the openai_cache
    # measurement event — OpenAI caching itself is automatic/server-side for
    # prompts >1024 tokens (no marker), enabled by Phase 1's stable system
    # prefix. See docs/plans/archive/prompt_caching_for_cloud_backends.md Phase 2.
    "gpt-4o": {
        "backend": "openai",
        "model": "gpt-4o",
        "model_base": "gpt-4o",
        "prompt_style": "chatml",
        "n_ctx": 128000,
        "cloud": True,
        "api_key_env": "OPENAI_API_KEY",
        "prompt_cache": True,
    },
    "gpt-4o-mini": {
        "backend": "openai",
        "model": "gpt-4o-mini",
        "model_base": "gpt-4o-mini",
        "prompt_style": "chatml",
        "n_ctx": 128000,
        "cloud": True,
        "api_key_env": "OPENAI_API_KEY",
    },
    # ─── Cloud providers (OpenAI-compatible endpoints) ────────────────
    # These use the openai backend with custom base_url.
    # Users just set the API key env var and use the profile name.
    "gemini-2.5-flash": {
        "backend": "openai",
        "model": "gemini-2.5-flash-preview-05-20",
        "model_base": "gemini-2.5-flash-preview-05-20",
        "prompt_style": "chatml",
        "n_ctx": 1000000,
        "cloud": True,
        "api_key_env": "GOOGLE_API_KEY",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
    },
    "gemini-2.5-pro": {
        "backend": "openai",
        "model": "gemini-2.5-pro-preview-05-06",
        "model_base": "gemini-2.5-pro-preview-05-06",
        "prompt_style": "chatml",
        "n_ctx": 1000000,
        "cloud": True,
        "api_key_env": "GOOGLE_API_KEY",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
    },
    "groq-llama3-70b": {
        "backend": "openai",
        "model": "llama-3.3-70b-versatile",
        "model_base": "llama-3.3-70b-versatile",
        "prompt_style": "chatml",
        "n_ctx": 128000,
        "cloud": True,
        "api_key_env": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
    },
    "groq-mixtral": {
        "backend": "openai",
        "model": "mixtral-8x7b-32768",
        "model_base": "mixtral-8x7b-32768",
        "prompt_style": "chatml",
        "n_ctx": 32768,
        "cloud": True,
        "api_key_env": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
    },
    "together-llama3-70b": {
        "backend": "openai",
        "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "model_base": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "prompt_style": "chatml",
        "n_ctx": 128000,
        "cloud": True,
        "api_key_env": "TOGETHER_API_KEY",
        "base_url": "https://api.together.xyz/v1",
    },
    "fireworks-llama3-70b": {
        "backend": "openai",
        "model": "accounts/fireworks/models/llama-v3p3-70b-instruct",
        "model_base": "accounts/fireworks/models/llama-v3p3-70b-instruct",
        "prompt_style": "chatml",
        "n_ctx": 128000,
        "cloud": True,
        "api_key_env": "FIREWORKS_API_KEY",
        "base_url": "https://api.fireworks.ai/inference/v1",
    },
    "mistral-large": {
        "backend": "openai",
        "model": "mistral-large-latest",
        "model_base": "mistral-large-latest",
        "prompt_style": "chatml",
        "n_ctx": 128000,
        "cloud": True,
        "api_key_env": "MISTRAL_API_KEY",
        "base_url": "https://api.mistral.ai/v1",
    },
    "mistral-small": {
        "backend": "openai",
        "model": "mistral-small-latest",
        "model_base": "mistral-small-latest",
        "prompt_style": "chatml",
        "n_ctx": 128000,
        "cloud": True,
        "api_key_env": "MISTRAL_API_KEY",
        "base_url": "https://api.mistral.ai/v1",
    },
    "deepseek-chat": {
        "backend": "openai",
        "model": "deepseek-chat",
        "model_base": "deepseek-chat",
        "prompt_style": "chatml",
        "n_ctx": 64000,
        "cloud": True,
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com/v1",
        # DeepSeek does automatic context caching (reports prompt_cache_hit_tokens);
        # gates the openai_cache measurement event. See
        # docs/plans/archive/prompt_caching_for_cloud_backends.md Phase 2.
        "prompt_cache": True,
    },
    "deepseek-reasoner": {
        "backend": "openai",
        "model": "deepseek-reasoner",
        "model_base": "deepseek-reasoner",
        "prompt_style": "chatml",
        "n_ctx": 64000,
        "cloud": True,
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com/v1",
    },
}


def _normalize_profile(name: Any) -> str:
    _ensure_user_profiles()  # load_llm_config resolves its profile here first, so it reads the merged tables
    raw = str(name or "").strip()
    if not raw:
        return ""
    key = raw.strip().lower().replace("_", "-").replace(" ", "")
    return _PROFILE_ALIASES.get(key, raw.strip())


def normalize_llm_profile(name: Any) -> str:
    return _normalize_profile(name)


def _llm_config_candidates() -> list[str]:
    """llm.json discovery order — the ONE place it is defined.

    Was duplicated between ``list_llm_profiles`` and ``load_llm_config``,
    and neither copy consulted the DOCUMENTED user location
    (``~/.maxim/config/llm.json`` — cli_parser, the downloader, and the
    docs all point there): env override → user config → repo-root
    ``data/util`` legacy developer-checkout fallbacks.

    No CWD candidate (#1806 PR 0 round 3, owner decision): ``./llm.json`` and ``./data/util/llm.json`` were read
    when the data home had none, and an agent working in the launch directory could create either, outside the
    control-plane write deny, to raise its own budget or enable cloud calls. The repo-root pair stays ONLY in a real
    source checkout (:func:`_source_checkout_root`): on a wheel install the same arithmetic lands in
    ``<venv>/lib/python3.X/``, an in-project ``.venv`` an agent can write (round 4 S1). The checkout pair is a
    stated residual in ``docs/user/safety.md``.
    """
    candidates: list[str] = []
    env_path = str(os.getenv("MAXIM_LLM_CONFIG", "")).strip()
    if env_path:
        candidates.append(env_path)
    try:
        from maxim.utils.paths import user_config

        candidates.append(str(user_config() / "llm.json"))
    except (ImportError, OSError):
        pass
    candidates.extend(_repo_root_candidates())
    return candidates


def _repo_root_candidates() -> list[str]:
    """The source checkout's own ``data/util/llm.json`` and ``llm.json``; empty for an installed package."""
    repo_root = _source_checkout_root()
    if repo_root is None:
        return []
    return [os.path.join(repo_root, "data", "util", "llm.json"), os.path.join(repo_root, "llm.json")]


def _source_checkout_root(package_file: str = __file__) -> str | None:
    """The source checkout this module runs from, or None for an installed package (#1806 PR 0 round 4 S1).

    A checkout is ``<root>/src/maxim/models/language/config.py`` with ``<root>/pyproject.toml``; an installed wheel's
    ``site-packages/maxim/...`` has neither the ``src`` level nor the ``pyproject.toml``.
    """
    from maxim.utils.paths import source_checkout_root

    package_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(package_file))))  # .../maxim
    return source_checkout_root(package_dir)


def llm_config_file() -> str | None:
    """The ``llm.json`` :func:`load_llm_config` reads: the first existing :func:`_llm_config_candidates` entry."""
    return next((path for path in _llm_config_candidates() if path and os.path.isfile(path)), None)


def _warn_ignored_cwd_llm_json(winner: str | None, candidates: list[str]) -> None:
    """One WARNING (per process) for a launch-directory ``llm.json`` Maxim no longer reads (#1806 PR 0 round 4 S2).

    Before #1806 such a file was the config when the data home had none, and the docs said to put one there, so a
    user's stricter ``routing`` caps there would otherwise drop to the defaults without a word. A file that is itself
    a discovery candidate (a source checkout run from its root) is not "ignored", only shadowed, which
    :func:`_log_shadowed_llm_configs` reports (round 5 S1). Nor is one the pre-#1806 order would also have skipped,
    because an env-named or user-config file won.
    """
    if winner is not None and winner not in _repo_root_candidates():
        return  # an env or user-config file won: the old order read no launch-directory file here either (fold NIT)
    from maxim.utils.paths import data_home, warn_ignored_launch_dir_config

    # One helper for every launch-directory config (#1825): a deleted launch directory warns nothing and loading
    # never fails (S2), and a file that is itself a candidate is shadowed, not ignored.
    warn_ignored_launch_dir_config(
        "llm.json",
        candidates,
        move_to=data_home() / "config" / "llm.json",
        since="#1806",
        using=f"using {winner}" if winner else "using the built-in defaults",
    )


def configured_profile_uses_llama_cpp() -> bool:
    """Whether the ``llm.json`` :func:`load_llm_config` reads declares a llama.cpp profile (Metal-friendly).

    The one reader for both CPU fallbacks (``cli_utils.configure_cpu_fallback_model`` and the robot runtime's
    ``_apply_llm_backend_fallback``), which each read a ``<home_dir>/util/llm.json`` of their own, a file the
    loader never reads (#1806 PR 0 round 3). Only an explicit file entry counts, as before: a missing or
    unreadable file is False (logged), so the CPU fallback applies.
    """
    path = llm_config_file()
    if path is None:
        return False
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError) as e:
        logger.debug("Could not inspect %s for the CPU backend fallback: %s", path, e)
        return False
    profiles = raw.get("profiles") if isinstance(raw, dict) else None
    name = raw.get("profile", "") if isinstance(raw, dict) else ""
    if not isinstance(profiles, dict) or not isinstance(name, str):  # a non-string profile is no entry (round 4 N1)
        return False
    entry = profiles.get(name)
    return isinstance(entry, dict) and entry.get("backend") == "llama_cpp"


def get_profile(name: str) -> dict[str, Any] | None:
    """The profile named ``name`` (built-in or from ``profiles.yml``), or None. It does not normalise: callers pass
    a name already resolved through :func:`normalize_llm_profile`, as they read the table before. Read-only: the
    dict is the live table entry."""
    _ensure_user_profiles()
    return _BUILTIN_PROFILES.get(name)


def profile_cloud_flag(profile: str) -> bool | None:
    """The profile's own ``cloud`` field when it is registered (builtin or ``maxim model add``), else ``None``.

    The one reading: the CLI's cloud auto-detect and ``maxim embody``'s plan block both ask it (#1806 PR 2b-ii)."""
    entry = get_profile(normalize_llm_profile(profile))
    return None if entry is None else bool(entry.get("cloud", False))


# Cloud backend type → (import name, pyproject extra). Used to validate that an
# explicitly-requested cloud model's SDK is installed BEFORE any worker thread
# starts. The openai-compatible providers (gemini/groq/together/fireworks/
# mistral/deepseek) all route through the ``openai`` SDK. (Moved from ``cli_utils`` so ``maxim embody``'s plan, in
# ``devices``, can ask it without importing the CLI, #1806 PR 2b-ii delta review.)
_CLOUD_BACKEND_DEPENDENCY: dict[str, tuple[str, str]] = {
    "anthropic": ("anthropic", "llm-anthropic"),
    "claude": ("anthropic", "llm-anthropic"),
    "openai": ("openai", "llm-openai"),
    "openai_compatible": ("openai", "llm-openai"),
    "openai_compat": ("openai", "llm-openai"),
}


def missing_backend_dependency(backend_type: str) -> tuple[str, str] | None:
    """Return ``(import_name, extra)`` if a cloud backend's SDK is missing.

    Returns ``None`` when the backend has no optional dependency (or the
    dependency is already importable). Read through :func:`cloud_profile_refusal`, so a
    requested-but-missing cloud SDK fails loudly + synchronously.
    """
    from maxim.utils.optional_deps import optional_dependency_available

    dep = _CLOUD_BACKEND_DEPENDENCY.get(str(backend_type).strip().lower())
    if dep is None:
        return None
    import_name, extra = dep
    if optional_dependency_available(import_name):
        return None
    return import_name, extra


def cloud_profile_refusal(profile: dict[str, Any]) -> str | None:
    """Why a run could not reach the cloud profile ``profile`` (its registry dict), or ``None`` (also for a local
    one): its API key variable is unset, or its backend's SDK is not installed. The one check: ``--llm``
    (``cli_utils.normalize_args``), ``--cloud-fallback``/``--cloud-lane`` and ``maxim embody``'s plan
    (:func:`llm_profile_refusal`) all ask it, each prefixing its own subject (#1806 PR 2b-ii delta review). Without
    the SDK check a missing package surfaces only as a swallowed worker warning and the run completes with cost=$0
    and every action an ``_llm_unavailable`` fallback (the 2026-06-05 cloud-dispatch incident)."""
    if not profile.get("cloud"):
        return None
    key = str(profile.get("api_key_env", "") or "")
    if key and not os.environ.get(key):
        return f"requires {key} to be set.\n  Fix: export {key}=<your-key>"
    missing = missing_backend_dependency(str(profile.get("backend", "")))
    if missing is not None:
        import_name, extra = missing
        return f"needs the {import_name!r} package, which is not installed.\n  Fix: pip install 'pymaxim[{extra}]'"
    return None


def llm_profile_refusal(name: str) -> str | None:
    """Why a run could not load the LLM profile ``name``, or ``None``: not a known profile (builtin, ``maxim model
    add`` or llm.json), or a cloud profile :func:`cloud_profile_refusal` refuses. Asked by ``maxim embody``'s plan
    (#1806 PR 2b-ii review) so a plan that cannot launch is refused, not shown; ``normalize_args`` keeps its own
    unknown-name branch only for its "did you mean" hint, and asks :func:`cloud_profile_refusal` for the rest."""
    selected = normalize_llm_profile(name)
    available = list_llm_profiles()
    if available and selected not in available:
        return f"unknown LLM profile {name!r} (`maxim --list-models` lists them)"
    reason = cloud_profile_refusal(get_profile(selected) or {})
    return None if reason is None else f"LLM profile {name!r} {reason}"


def iter_profiles() -> list[tuple[str, dict[str, Any]]]:
    """Every profile as ``(name, profile)`` pairs, sorted by name, with the user's profiles merged in."""
    _ensure_user_profiles()
    return sorted(_BUILTIN_PROFILES.items())


def profile_aliases() -> dict[str, str]:
    """A copy of the alias -> profile-name table, with the user's aliases merged in."""
    _ensure_user_profiles()
    return dict(_PROFILE_ALIASES)


def list_llm_profiles() -> list[str]:
    _ensure_user_profiles()
    profiles = set(_BUILTIN_PROFILES.keys())

    for path in _llm_config_candidates():
        if not path or not os.path.isfile(path):
            continue
        loaded = _read_json(path)
        if not isinstance(loaded, dict):
            continue
        cfg_profiles = loaded.get("profiles")
        if isinstance(cfg_profiles, dict):
            profiles.update(str(k) for k in cfg_profiles.keys() if isinstance(k, str) and k.strip())
        break

    return sorted(profiles)


def build_model_path(
    model_base: str,
    quantization: str = DEFAULT_QUANTIZATION,
    models_dir: str | None = None,
) -> str:
    """Build the model path from base name and quantization level.

    Tries the canonical path first, then falls back to case-insensitive
    search in the models directory. This handles mismatches between
    profile model_base casing and downloader output filenames.
    """
    if models_dir is None:
        from maxim.utils.paths import model_dir

        models_dir = str(model_dir() / "LLM")
    quant = str(quantization or DEFAULT_QUANTIZATION).strip().upper().replace("-", "_")
    if quant not in QUANTIZATION_LEVELS:
        quant = DEFAULT_QUANTIZATION
    base = str(model_base or "").strip()
    canonical = os.path.join(models_dir, f"{base}.{quant}.gguf")

    # If canonical path exists, use it
    if os.path.isfile(canonical):
        return canonical

    # Case-insensitive fallback: scan the directory for a match
    try:
        target = f"{base}.{quant}.gguf".lower()
        # Also try with hyphens instead of dots for quantization
        target_alt = f"{base}-{quant.lower()}.gguf".lower()
        for filename in os.listdir(models_dir):
            if filename.lower() == target or filename.lower() == target_alt:
                return os.path.join(models_dir, filename)
    except OSError:
        pass

    # No match found — return canonical (caller handles missing file)
    return canonical


# ─────────────────────────────────────────────────────────────────────────────
# LLMConfig dataclass
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class LLMConfig:
    enabled: bool = False
    backend: str = "llama_cpp"
    cloud_enabled: bool = False
    profile: str = "mistral-7b-instruct-v0.2"
    model: str = "mistral-7b-instruct-v0.2"
    model_base: str = "mistral-7b-instruct-v0.2"
    model_path: str = ""  # resolved at runtime via build_model_path()
    quantization: str = "Q4_K_M"
    prompt_style: str = DEFAULT_PROMPT_STYLE
    stop: tuple[str, ...] = ("</s>",)
    n_ctx: int = 16384
    max_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 0.95
    top_k: int = 40
    repeat_penalty: float = 1.1
    n_gpu_layers: int = -1
    n_threads: int | None = None
    seed: int = -1
    # repr=False: provider entries carry inline api_key values, and a repr reaches logs and tracebacks.
    providers: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    routing: dict[str, Any] = field(default_factory=dict)
    agent_profiles: dict[str, str] = field(default_factory=dict)
    prompt_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    pricing: dict[str, dict[str, Any]] = field(default_factory=dict)
    redaction: dict[str, Any] = field(default_factory=dict)
    contemplation: tuple[tuple[str, Any], ...] = ()
    # Cloud prompt caching (prompt_caching_for_cloud_backends.md). When True,
    # the active profile's system prompt is marked cacheable. Surfaced from the
    # profile via load_llm_config and propagated into the synthesized provider
    # entry by normalize_providers; the cloud backends read it via
    # _prompt_cache_enabled(). Default False (off — local/peer profiles).
    prompt_cache: bool = False
    # OpenAI-compatible providers that need a custom endpoint / key env on the
    # DEFAULT (no user-configured providers) path. Surfaced from the profile and
    # propagated into the synthesized provider entry by normalize_providers.
    # Empty = use the backend defaults (api.openai.com / OPENAI_API_KEY). Needed
    # for e.g. DeepSeek (api.deepseek.com / DEEPSEEK_API_KEY); claude/gpt-4o use
    # defaults so they leave these blank.
    base_url: str = ""
    api_key_env: str = ""
    # Direct config-carried API key (post-merge review Exec #3, 2026-07-26).
    # Populated ONLY from a resolved placement api_key_ref (Console cloud
    # setup) at lane-build time — carried in config so the backend can read
    # it WITHOUT the build mutating os.environ (a setdefault'd key made a
    # re-keyed setup unrecoverable in-process: the stale first key was
    # indistinguishable from an operator export and won forever). Precedence
    # at the backend stays env > this field, matching CLI > env > config.
    # Never persisted; runtime-ephemeral (config.json stores only refs).
    api_key: str = field(default="", repr=False)  # a credential: never in a repr
    # No source set a style for the model file this config names, so ``prompt_style`` is only the default (#2097). The
    # router warns when it builds an in-process backend from it.
    prompt_style_omitted: bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Config loading helpers
# ─────────────────────────────────────────────────────────────────────────────


def _as_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    raw = str(value).strip().lower()
    if raw in ("1", "true", "t", "yes", "y", "on"):
        return True
    if raw in ("0", "false", "f", "no", "n", "off"):
        return False
    return None


def _read_json(path: str) -> dict[str, Any] | None:
    try:
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        return data if isinstance(data, dict) else None
    except FileNotFoundError:
        return None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# load_llm_config — the main config assembly function
# ─────────────────────────────────────────────────────────────────────────────


_shadow_log_emitted = False


def _log_shadowed_llm_configs(winner: str, losers: list[str]) -> None:
    """One INFO line (per process) when the winning llm.json shadows others.

    The user-config file (`~/.maxim/config/llm.json`) ranking above a
    developer checkout's `data/util/llm.json` is correct per the docs, but
    silent shadowing means edits to the loser mysteriously stop taking
    effect — say which file won, once.
    """
    global _shadow_log_emitted
    if _shadow_log_emitted:
        return
    winner_real = os.path.realpath(winner)
    shadowed = sorted(
        {os.path.realpath(p) for p in losers if p and os.path.isfile(p) and os.path.realpath(p) != winner_real}
    )
    if shadowed:
        _shadow_log_emitted = True
        logger.info("llm.json loaded from %s (shadowing: %s)", winner, ", ".join(shadowed))


def _read_discovered_llm_config() -> dict[str, Any]:
    """The first existing :func:`_llm_config_candidates` file's JSON object (``{}`` when none, or not an object).

    Logs the candidates it shadows and, once, an ignored launch-directory ``llm.json`` (#1806 PR 0; moved out of
    :func:`load_llm_config` by the touch rule).
    """
    raw: dict[str, Any] = {}
    candidates = _llm_config_candidates()
    winner: str | None = None
    for i, path in enumerate(candidates):
        if path and os.path.isfile(path):
            winner = path
            loaded = _read_json(path)
            if isinstance(loaded, dict):
                raw = loaded
            _log_shadowed_llm_configs(path, candidates[i + 1 :])
            break
    _warn_ignored_cwd_llm_json(winner, candidates)
    return raw


def llm_json_routing_sections() -> tuple[dict[str, Any], dict[str, Any]]:
    """llm.json's ``tiers`` and ``functions`` sections (``{}`` when absent or when there is no llm.json), read strictly
    from the file :func:`load_llm_config` discovers (#1601).

    ``LLMConfig`` carries neither: they are lane routing, and :func:`load_llm_config` drops them. The two readers,
    ``lane_backends.build_primary_router`` and ``lane_backends._profile_is_pinned``, used to look for them on the
    config's ``_raw`` attribute, which the frozen, slotted ``LLMConfig`` never had, so both sections silently applied
    nothing. Unlike :func:`load_llm_config` (which reads a broken file as empty), this refuses with
    :class:`~maxim.exceptions.LLMRoutingConfigInvalid` an llm.json that exists but does not parse, a root that is not an
    object, and a section that is not an object. The entries are checked by
    ``runtime/lane_models.py::require_valid_llm_sections``.
    """
    from maxim.exceptions import LLMRoutingConfigInvalid

    path = llm_config_file()  # the one llm.json resolver (#1806 PR 0)
    if path is None:
        return {}, {}
    try:
        with open(path, encoding="utf-8") as fp:
            raw = json.load(fp)
    except (OSError, ValueError, RecursionError) as exc:  # ValueError: JSONDecodeError, UnicodeDecodeError, int limit
        raise LLMRoutingConfigInvalid(f"{path} cannot be read as JSON: {exc}", context={"path": path}) from exc
    if not isinstance(raw, dict):
        raise LLMRoutingConfigInvalid(
            f"{path} must hold a JSON object, not {type(raw).__name__}", context={"path": path}
        )
    sections: list[dict[str, Any]] = []
    for key in ("tiers", "functions"):
        section = raw.get(key)
        if section is None:
            section = {}
        if not isinstance(section, dict):
            raise LLMRoutingConfigInvalid(
                f"{path}: {key!r} must be an object, not {type(section).__name__}", context={"path": path}
            )
        sections.append(section)
    return sections[0], sections[1]


def _explicit_llm_enabled(raw: dict[str, Any]) -> bool | None:
    """Whether the operator switched the LLM on or off: ``MAXIM_LLM_ENABLED`` (which carries a config.json
    ``llm.enabled``), else llm.json's ``enabled``; ``None`` when neither says."""
    enabled = _as_bool(os.getenv("MAXIM_LLM_ENABLED"))
    return _as_bool(raw.get("enabled")) if enabled is None else enabled


def llm_switched_off() -> bool:
    """True when the env, config.json or llm.json says ``enabled: false`` (read by :func:`open_for_cloud`). An untouched
    copy of the llm.json template says so too: it cannot be told from an operator's own off."""
    return _explicit_llm_enabled(_read_discovered_llm_config()) is False


def cloud_switch() -> bool | None:
    """The operator's cloud switch, ``cloud.enabled`` from env, then config.json; ``None`` when neither sets it. A value
    that cannot be read as a boolean is off, with a warning: it must not open a billed path (#2043)."""
    from maxim.exceptions import ConfigDirUnreadable, ConfigJsonInvalid, ConfigJsonTooNew, ConfigurationError
    from maxim.runtime.config_loader import resolve_setting

    try:
        value, source = resolve_setting("cloud.enabled")
    except (ConfigDirUnreadable, ConfigJsonInvalid, ConfigJsonTooNew):
        raise  # the whole file does not load: its own refusal, not a switch read as off (D1)
    except (ConfigurationError, OSError) as e:
        spelled = _as_bool(os.getenv("MAXIM_LLM_CLOUD_ENABLED"))  # y / n, which the config layer does not take
        if spelled is not None:
            return spelled
        logger.warning("cloud.enabled cannot be read, so cloud models stay off: %s", e)
        return False
    return None if source == "default" else bool(value)


class LLMJsonChoices(NamedTuple):
    """What llm.json itself says, before env and config.json: see :func:`llm_json_choices`."""

    enabled: bool | None
    cloud_enabled: bool
    model: str | None


def llm_json_choices() -> LLMJsonChoices:
    """llm.json's own switches and model, by the rules :func:`load_llm_config` reads them (``leader_report``)."""
    raw = _read_discovered_llm_config()
    model = raw.get("profile") or raw.get("model")
    return LLMJsonChoices(
        enabled=_as_bool(raw.get("enabled")),
        cloud_enabled=_as_bool(raw.get("cloud_enabled")) is True,
        model=str(model) if model else None,
    )


def open_for_cloud(llm_config: LLMConfig) -> LLMConfig:
    """``llm_config`` for a router whose placement (or ``--cloud-fallback``) names a cloud model: cloud dispatch on, and
    the LLM with it, unless the operator switched either off (#2043).

    The cloud off-switch is an explicit ``cloud.enabled=false`` (env, then config.json): it stops a saved placement
    from spending. llm.json's ``cloud_enabled: false`` is its template's default, not a switch, as before."""
    if cloud_switch() is False:
        return replace(llm_config, cloud_enabled=False)
    return replace(llm_config, cloud_enabled=True, enabled=llm_config.enabled or not llm_switched_off())


def _resolve_backend(
    profile_cfg: dict[str, Any], raw: dict[str, Any], builtin: dict[str, Any], default: str, override: str | None = None
) -> str:
    """The backend a profile runs on: ``MAXIM_LLM_BACKEND``, else its ``provider``, else its ``backend``, each read
    from the profile before llm.json's top level, then the builtin profile's.

    ``llm.backend`` chooses between the engines that run a LOCAL model, so a process-wide choice of one (the env var
    or llm.json's top level) never applies to a cloud profile. It did, and the lane projection exports the default
    ``llama_cpp``: a Claude profile was built as a missing GGUF (#2043). An entry on the profile itself stands."""
    from maxim.models.language.router import LLAMA_CPP_PROVIDER_TYPES, normalize_provider_type

    cloud = bool(profile_cfg.get("cloud", builtin.get("cloud", False)))

    def process_wide(value: Any) -> Any:
        local_engine = normalize_provider_type(value) in (*LLAMA_CPP_PROVIDER_TYPES, "pytorch")
        return None if cloud and local_engine else value

    chosen = (
        process_wide(os.getenv("MAXIM_LLM_BACKEND") if override is None else override)
        or profile_cfg.get("provider")
        or process_wide(raw.get("provider"))
        or profile_cfg.get("backend")
        or process_wide(raw.get("backend"))
        or builtin.get("backend")
        or default
    )
    return str(chosen).strip()


def with_cloud_settings(llm_config: LLMConfig) -> LLMConfig:
    """``llm_config`` with the operator's cloud redaction policy and session spend cap, when it may dispatch to a cloud.

    Every production ``LLMRouter`` build ends here (#2043): the lane manager's two builders and
    ``models/download.py::consented_router``. The router refuses cloud dispatch without a redaction policy and
    otherwise caps a session at its own $5; both settings used to arrive on some build paths only.

    - ``cloud.redaction_policy`` fills a missing policy; one named in llm.json, globally or on a provider, stands.
    - ``cloud.session_budget_usd`` sets the cap when env or config.json names one, else llm.json's
      ``routing.max_session_cost`` or the router's default applies. 0 means no cap. An unreadable value raises
      ``CloudBudgetInvalid``: a spend cap is never guessed."""
    from maxim.exceptions import (
        CloudBudgetInvalid,
        ConfigDirUnreadable,
        ConfigJsonInvalid,
        ConfigJsonTooNew,
        ConfigurationError,
    )
    from maxim.runtime.config_loader import resolve_setting

    if not llm_config.cloud_enabled:
        return llm_config
    redaction = dict(llm_config.redaction or {})
    providers = (llm_config.providers or {}).values()
    if not redaction.get("policy") and not any(isinstance(p, dict) and p.get("redaction_policy") for p in providers):
        redaction["policy"] = resolve_setting("cloud.redaction_policy")[0]
    routing = dict(llm_config.routing or {})
    try:
        budget, source = resolve_setting("cloud.session_budget_usd")
    except (ConfigDirUnreadable, ConfigJsonInvalid, ConfigJsonTooNew):
        raise  # the whole file does not load: its own refusal, not a bad cap (D1)
    except (ConfigurationError, OSError) as e:
        raise CloudBudgetInvalid(str(e)) from e
    if source != "default":
        if not math.isfinite(budget):  # the router would read NaN as no cap
            raise CloudBudgetInvalid(f"cloud.session_budget_usd is {budget!r}, not an amount")
        routing["max_session_cost"] = float(budget)
    return replace(llm_config, redaction=redaction, routing=routing)


def _saved_profile(raw: dict[str, Any]) -> Any:
    return raw.get("profile") or raw.get("model") or LLMConfig().profile


def _requested_profile(profile_override: str | None, raw: dict[str, Any]) -> Any:
    """The caller's profile, else ``MAXIM_LLM_PROFILE`` (an empty one counts as set), else llm.json's or the default."""
    requested = profile_override or os.getenv("MAXIM_LLM_PROFILE")
    return _saved_profile(raw) if requested is None else requested


def saved_llm_profile() -> str:
    """The profile :func:`load_llm_config` serves when neither its caller nor ``MAXIM_LLM_PROFILE`` names one."""
    return str(_saved_profile(_read_discovered_llm_config()))


def _stop_tokens(value: Any, default: tuple[str, ...]) -> tuple[str, ...]:
    """A ``stop`` setting as a list or a comma-separated string, else ``default``."""
    if isinstance(value, (list, tuple)) and value:
        return tuple(str(s) for s in value if isinstance(s, (str, int, float)) and str(s).strip())
    if isinstance(value, str) and value.strip():
        return tuple(s.strip() for s in value.split(",") if s.strip())
    return tuple(default)


def _first_set(env_name: str, key: str, sources: tuple[dict[str, Any], ...]) -> str:
    """The first value that is set: the env var, then ``key`` in each source (llm.json's profile entry, its root, the
    built-in profile); "" when none is. A blank, null or false one is not a choice: a blank env var used to replace the
    profile's own value with a default (#2097)."""
    choices = (os.getenv(env_name), *(src.get(key) for src in sources))
    return next((text for c in choices if c and (text := str(c).strip())), "")


def _number(kind: type, env_name: str, key: str, sources: tuple[dict[str, Any], ...], fallback: Any) -> Any:
    """The first number that is set, looked up as :func:`_first_set` does (0 is a choice); ``fallback`` when none is, or
    when the one set is not a number."""
    choices = (os.getenv(env_name), *(src.get(key) for src in sources))
    chosen = next((c for c in choices if c is not None and str(c).strip()), None)
    try:
        return kind(chosen)
    except (TypeError, ValueError, OverflowError):
        return fallback


def _prompt_style(sources: tuple[dict[str, Any], ...]) -> tuple[str, bool]:
    """The prompt style, and whether it was omitted for a model file the config names: nothing says that file expects
    the default (Mistral) format. With no file named, the default model is used and the default format is right."""
    if style := _first_set("MAXIM_LLM_PROMPT_STYLE", "prompt_style", sources):
        return style, False
    names_a_file = any(_first_set(f"MAXIM_LLM_{key.upper()}", key, sources) for key in ("model_path", "model_base"))
    return DEFAULT_PROMPT_STYLE, names_a_file


_warned_quantizations: set[str] = set()


def _quantization(value: str) -> str:
    """``value`` as a known level, or the default. An unknown one names a different model file, so it is warned (once)."""
    level = value.upper().replace("-", "_") or DEFAULT_QUANTIZATION
    if level in QUANTIZATION_LEVELS:
        return level
    if level not in _warned_quantizations:
        _warned_quantizations.add(level)
        logger.warning(
            "Unknown quantization %r: using %s (one of %s)", value, DEFAULT_QUANTIZATION, ", ".join(QUANTIZATION_LEVELS)
        )
    return DEFAULT_QUANTIZATION


RESOLVED_MODEL_KEY = "_resolved_model"  # set only by Maxim, on a provider entry it built from a loaded config


def fallback_provider_entry(cfg: LLMConfig) -> dict[str, Any]:
    """The in-process provider entry that runs ``cfg``'s model behind another session's. It carries the model's whole
    identity: the router fills a field left out here with the session's, whose model then ran instead (#2097). Sampling
    settings stay the session's. The fields an llm.json entry does not take go under :data:`RESOLVED_MODEL_KEY`."""
    shown = ("model", "model_base", "model_path", "n_ctx", "prompt_style", "stop")
    resolved = ("profile", "quantization", "prompt_style_omitted")
    entry = {"type": cfg.backend, **{name: getattr(cfg, name) for name in shown}}
    return {**entry, RESOLVED_MODEL_KEY: {name: getattr(cfg, name) for name in resolved}}


def require_known_prompt_styles() -> None:
    """Refuse a run whose ``MAXIM_LLM_PROMPT_STYLE`` or llm.json names a prompt style Maxim doesn't know (#2097).

    Raises :class:`~maxim.exceptions.PromptStyleUnknown`. Called by ``runtime/lane_models.py::require_valid_llm_routing``
    (every run entry point and ``maxim doctor``) and ``models/download.py::consented_router`` (a router built outside a
    lane manager). ``profiles.yml`` styles are checked when that file loads."""
    from maxim.models.language.prompt_formats import require_prompt_style

    found: list[tuple[str, Any]] = [("MAXIM_LLM_PROMPT_STYLE", os.getenv("MAXIM_LLM_PROMPT_STYLE"))]
    raw = _read_discovered_llm_config()
    found.append(("llm.json prompt_style", raw.get("prompt_style")))
    for section in ("profiles", "providers"):
        entries = raw.get(section)
        for name, entry in (entries if isinstance(entries, dict) else {}).items():
            if isinstance(entry, dict):
                found.append((f"llm.json {section}.{name}.prompt_style", entry.get("prompt_style")))
    for source, style in found:
        if style is not None and str(style).strip():
            require_prompt_style(style, source)


def load_llm_config(profile_override: str | None = None, *, backend_override: str | None = None) -> LLMConfig:
    """``backend_override`` is read instead of ``MAXIM_LLM_BACKEND`` ("" for none), for a reader that runs before a
    router build exports config.json's ``llm.backend``, or after an earlier one did (``leader_report``)."""
    default = LLMConfig()

    raw = _read_discovered_llm_config()

    profile_raw = _requested_profile(profile_override, raw)
    profile = _normalize_profile(profile_raw) or default.profile

    profiles_raw = raw.get("profiles")
    profiles = profiles_raw if isinstance(profiles_raw, dict) else {}
    profile_cfg = profiles.get(profile)
    if not isinstance(profile_cfg, dict):
        profile_cfg = profiles.get(str(profile_raw or "").strip())
    if not isinstance(profile_cfg, dict):
        profile_cfg = {}

    builtin = _BUILTIN_PROFILES.get(profile) or {}

    enabled = _explicit_llm_enabled(raw)
    if enabled is None:
        enabled = bool(default.enabled)

    cloud_enabled = cloud_switch()
    if cloud_enabled is None:
        cloud_enabled = _as_bool(raw.get("cloud_enabled"))
    if cloud_enabled is None:
        cloud_enabled = False

    backend = _resolve_backend(profile_cfg, raw, builtin, default.backend, backend_override)

    sources = (profile_cfg, raw, builtin)
    model = _first_set("MAXIM_LLM_MODEL", "model", sources) or default.model
    quantization = _quantization(_first_set("MAXIM_LLM_QUANTIZATION", "quantization", sources))
    model_base = _first_set("MAXIM_LLM_MODEL_BASE", "model_base", sources) or default.model_base

    # Get model_path - if not explicitly set, build from model_base + quantization
    explicit_path = _first_set("MAXIM_LLM_MODEL_PATH", "model_path", sources)

    if explicit_path:
        # Resolve the explicit path through the canonical model dir
        # (2026-08-03 root-cause fix): the pre-fix verbatim passthrough is
        # why EVERY session prompted to download models that were already
        # on disk. install.sh writes profiles with RELATIVE legacy paths
        # ("data/models/LLM/...") while downloads land in ~/.maxim/models/
        # LLM — the seven existence-check sites (lane ensure_available,
        # warm-up, auto-spawn, hot-swap, --list-models, doctor tiers) all
        # read this one field and all failed on the wrong root, while the
        # downloader (which resolves canonically) immediately reported
        # "Already exists". Resolution: expanduser; re-anchor a relative
        # path at model_dir() (stripping the legacy "data/models/" prefix);
        # if the result still doesn't exist, fall through to
        # build_model_path — the canonical resolver with its
        # case-insensitive filename matching.
        model_path = os.path.expanduser(str(explicit_path).strip())
        if os.path.isabs(model_path):
            # Operator-explicit ABSOLUTE pin (env var or profile). NEVER
            # substitute another file for it — a missing pin (typo,
            # not-yet-mounted volume, renamed fine-tune) must fail loudly
            # downstream, not silently load a different model. A custom
            # profile declaring ONLY model_path has model_base defaulting
            # to the stock profile default, so a silent fallback here
            # would swap a fine-tune for a different model family.
            if not os.path.exists(model_path):
                logger.warning(
                    "model_path %s does not exist — keeping the explicit pin "
                    "(no silent substitution); fix the path or remove "
                    "model_path to use the canonical resolver",
                    model_path,
                )
        elif os.path.exists(model_path):
            # Legacy checkout-resident layout (<checkout>/data/models/LLM/…)
            # launched from the repo root — the file really is at the
            # CWD-relative path the profile declared; use it.
            model_path = os.path.abspath(model_path)
        else:
            rel = model_path.replace("\\", "/")
            for prefix in ("data/models/", "models/"):
                if rel.startswith(prefix):
                    rel = rel[len(prefix) :]
                    break
            from maxim.utils.paths import model_dir

            reanchored = os.path.join(str(model_dir()), rel)
            if os.path.exists(reanchored):
                model_path = reanchored
            else:
                canonical = build_model_path(model_base, quantization)
                if os.path.exists(canonical) and os.path.basename(canonical).lower() != os.path.basename(rel).lower():
                    # The canonical resolver picked a DIFFERENT file than
                    # the profile named — say so instead of silently
                    # swapping models.
                    logger.warning(
                        "relative model_path %r not found (checked %s and %s); "
                        "substituting canonical %s built from model_base=%r",
                        str(explicit_path),
                        model_path,
                        reanchored,
                        canonical,
                        model_base,
                    )
                model_path = canonical
    else:
        # Build path from model_base and quantization
        model_path = build_model_path(model_base, quantization)

    n_ctx = _number(int, "MAXIM_LLM_N_CTX", "n_ctx", sources, default.n_ctx)
    max_tokens = _number(int, "MAXIM_LLM_MAX_TOKENS", "max_tokens", sources, default.max_tokens)
    temperature = _number(float, "MAXIM_LLM_TEMPERATURE", "temperature", sources, default.temperature)
    top_p = _number(float, "MAXIM_LLM_TOP_P", "top_p", sources, default.top_p)
    top_k = _number(int, "MAXIM_LLM_TOP_K", "top_k", sources, default.top_k)
    repeat_penalty = _number(float, "MAXIM_LLM_REPEAT_PENALTY", "repeat_penalty", sources, default.repeat_penalty)
    n_gpu_layers = _number(int, "MAXIM_LLM_N_GPU_LAYERS", "n_gpu_layers", sources, default.n_gpu_layers)
    seed = _number(int, "MAXIM_LLM_SEED", "seed", sources, default.seed)
    n_threads = _number(int, "MAXIM_LLM_N_THREADS", "n_threads", sources, None)  # None: auto-detect

    prompt_style, prompt_style_omitted = _prompt_style(sources)

    stop = default.stop
    for src in reversed(sources):
        stop = _stop_tokens(src.get("stop"), stop)

    providers = raw.get("providers") if isinstance(raw.get("providers"), dict) else {}
    routing = raw.get("routing") if isinstance(raw.get("routing"), dict) else {}
    agent_profiles = raw.get("agent_profiles") if isinstance(raw.get("agent_profiles"), dict) else {}
    prompt_profiles = raw.get("prompt_profiles") if isinstance(raw.get("prompt_profiles"), dict) else {}
    pricing = raw.get("pricing") if isinstance(raw.get("pricing"), dict) else {}
    redaction = raw.get("redaction") if isinstance(raw.get("redaction"), dict) else {}
    # Allow env var to set a default redaction policy (used by --cloud-* CLI flags)
    env_redaction_policy = os.environ.get("MAXIM_LLM_REDACTION_POLICY", "").strip()
    if env_redaction_policy and not redaction.get("policy"):
        redaction = dict(redaction)
        redaction["policy"] = env_redaction_policy
    contemplation_raw = raw.get("contemplation")
    contemplation = tuple(contemplation_raw.items()) if isinstance(contemplation_raw, dict) else ()

    # Prompt caching: profile (user > builtin) with env override. Precedence
    # mirrors the other profile-derived flags above.
    prompt_cache_env = _as_bool(os.getenv("MAXIM_LLM_PROMPT_CACHE"))
    if prompt_cache_env is not None:
        prompt_cache = prompt_cache_env
    else:
        prompt_cache = bool(profile_cfg.get("prompt_cache", builtin.get("prompt_cache", default.prompt_cache)))

    # OpenAI-compatible endpoint / key env from the profile (e.g. DeepSeek).
    base_url = str(profile_cfg.get("base_url", builtin.get("base_url", default.base_url)) or "").strip()
    api_key_env = str(profile_cfg.get("api_key_env", builtin.get("api_key_env", default.api_key_env)) or "").strip()

    return LLMConfig(
        enabled=bool(enabled),
        backend=backend or default.backend,
        cloud_enabled=bool(cloud_enabled),
        profile=str(profile),
        model=model or default.model,
        model_base=model_base or default.model_base,
        model_path=model_path or default.model_path,
        quantization=quantization,
        prompt_style=prompt_style,
        prompt_style_omitted=prompt_style_omitted,
        stop=stop or default.stop,
        n_ctx=int(n_ctx),
        max_tokens=int(max_tokens),
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k),
        repeat_penalty=float(repeat_penalty),
        n_gpu_layers=int(n_gpu_layers),
        n_threads=n_threads,
        seed=int(seed),
        providers=providers,
        routing=routing,
        agent_profiles=agent_profiles,
        prompt_profiles=prompt_profiles,
        pricing=pricing,
        redaction=redaction,
        contemplation=contemplation,
        prompt_cache=prompt_cache,
        base_url=base_url,
        api_key_env=api_key_env,
    )


# ─────────────────────────────────────────────────────────────────────────────
# L2: user-defined profiles (leader_ux_profile_management.md)
# ─────────────────────────────────────────────────────────────────────────────
#
# ``~/.config/maxim/profiles.yml`` entries are merged into ``_BUILTIN_PROFILES``, ``_PROFILE_ALIASES`` and
# ``LLM_MODELS`` on FIRST USE, through every accessor above, never at import (#1315 step 0a, V9): importing this
# module must not read ``XDG_CONFIG_HOME``/``HOME`` or parse the file, so a hostile file is never parsed before a
# caller that refuses it can run. User profiles WIN on collision (logged WARNING). A missing or empty file is a
# silent no-op (the common case). A malformed file raises ``ConfigurationError`` on EVERY access: the guard is set
# only after a successful merge, so a swallowing caller cannot turn the first failure into a silent "no user
# profiles" for the rest of the process.
_user_profiles_loaded = False
_user_profiles_lock = threading.RLock()  # re-entrant, so a nested ensure reaches the explicit refusal below
_user_profiles_merging = False


def require_valid_user_profiles() -> None:
    """A run's fail-fast check of ``profiles.yml`` (#1315 step 0a; owner decisions 2026-10-30): merge it now, or
    raise ``ConfigurationError``. The merge otherwise runs at the first profile lookup, and many lookups sit behind
    ``except Exception`` fallbacks that would turn a malformed file into a run without the model it asked for. Its
    callers are the run entry points, before anything reads a profile: ``cli._main_impl`` before its mode dispatch,
    and ``runtime/lane_backends.py::build_primary_router`` (the API, ``create``, the orchestrators and the console
    build their LLM there). ``maxim doctor`` does not call it: it reports the file instead."""
    _ensure_user_profiles()


def _ensure_user_profiles() -> None:
    """Merge the user's profiles once per process (idempotent, thread-safe). The loader validates the whole file
    before it touches any table, so a failed attempt leaves the tables unchanged and the next access retries."""
    global _user_profiles_loaded, _user_profiles_merging
    if _user_profiles_loaded:
        return
    with _user_profiles_lock:
        if _user_profiles_loaded:
            return
        if _user_profiles_merging:  # the merge looked a profile up: refuse instead of re-running it without end
            raise RuntimeError("_ensure_user_profiles re-entered during the profiles.yml merge")
        # Imported here: download.py imports this module, and the loader is only needed on the first access.
        from maxim.exceptions import ConfigDirUnreadable, ConfigurationError, UserProfilesInvalid
        from maxim.models.download import LLM_MODELS
        from maxim.models.language.profile_loader import apply_user_profiles

        _user_profiles_merging = True
        try:
            apply_user_profiles(_BUILTIN_PROFILES, _PROFILE_ALIASES, LLM_MODELS)
        except ConfigurationError as exc:
            if isinstance(exc, ConfigDirUnreadable):  # its own typed error, rendered by cli.main (#1403)
                raise
            from maxim.models.language.profile_loader import profiles_config_path

            raise UserProfilesInvalid(f"cannot load {profiles_config_path()}: {exc}") from exc
        finally:
            _user_profiles_merging = False
        _user_profiles_loaded = True
