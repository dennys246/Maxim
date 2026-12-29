"""Speculative pre-fetching for efficient LLM context building.

This module provides:
1. File reference detection from user input
2. Speculative pre-fetching of likely needed files
3. Result caching with TTL and file mtime validation
4. New file vs modify detection for skipping exploration
5. Systematic file discovery using find/glob patterns

The goal is to reduce LLM calls by pre-gathering context before the LLM
even needs to request it. With aggressive pre-fetching, file modifications
can often be done in 1 LLM call instead of 2+.

Workflow:
  User mentions file → Auto-discover with find/glob → Read file + related files
  → LLM gets full context in first call → LLM can write immediately
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ── Extracted modules (backward-compatible re-exports) ──────────────────────
from maxim.runtime.file_patterns import (  # noqa: F401
    CREATE_KEYWORDS,
    FILE_PATTERNS,
    MODIFY_KEYWORDS,
    FileReference,
    detect_file_intent,
    detect_file_references,
)
from maxim.runtime.fetch_cache import (  # noqa: F401
    CacheEntry,
    ResultCache,
    get_result_cache,
)
from maxim.utils.prefetch_text import NOT_FOUND_LEAD

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Topic-Based File Discovery
# ─────────────────────────────────────────────────────────────────────────────

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "to",
        "for",
        "in",
        "and",
        "or",
        "this",
        "that",
        "is",
        "it",
        "of",
        "with",
        "my",
        "please",
        "can",
        "you",
        "i",
        "want",
        "would",
        "could",
        "should",
        "do",
        "does",
        "how",
        "what",
        "where",
        "make",
        "let",
        "me",
        "us",
        "on",
        "at",
        "be",
        "so",
        "if",
        "but",
        "not",
        "all",
        "some",
        "about",
        "into",
        "from",
        "up",
        "out",
        "like",
    }
)

# Maps domain terms to source directory prefixes (relative to src/maxim/).
# Fuzzy fallback handles terms not in this map.
TOPIC_DIRECTORY_MAP: dict[str, list[str]] = {
    # Memory subsystem
    "memory": ["memory/"],
    "hippocampus": ["memory/"],
    "recall": ["memory/"],
    "store": ["memory/"],
    "consolidation": ["memory/"],
    "engram": ["memory/"],
    "semantic": ["memory/"],
    "episodic": ["memory/"],
    "atl": ["memory/"],
    "layer": ["memory/"],
    # Planning
    "planning": ["planning/"],
    "plan": ["planning/"],
    "goal": ["agents/", "planning/"],
    # Agents
    "agent": ["agents/"],
    "llm": ["agents/", "models/language/"],
    "worker": ["agents/"],
    "perception": ["agents/"],
    "statistician": ["agents/"],
    # Runtime
    "runtime": ["runtime/"],
    "loop": ["runtime/"],
    "executor": ["runtime/"],
    "prefetch": ["runtime/"],
    "bootstrap": ["runtime/"],
    # Tools
    "tool": ["tools/"],
    "filesystem": ["tools/", "utils/"],
    "sandbox": ["utils/", "tools/"],
    # Math
    "math": ["math/"],
    "ips": ["math/"],
    "angular": ["math/"],
    "linalg": ["math/"],
    "number": ["math/"],
    # Attention & Salience
    "attention": ["attention/"],
    "salience": ["attention/"],
    "gaze": ["attention/"],
    # Time
    "time": ["time/"],
    "scn": ["time/"],
    "oscillator": ["time/"],
    "circadian": ["time/"],
    # Communication
    "comms": ["comms/"],
    "communication": ["comms/"],
    "gateway": ["comms/"],
    "preemption": ["comms/", "runtime/"],
    # Modes
    "mode": ["modes/"],
    "strategy": ["modes/"],
    "exploration": ["modes/"],
    "singularity": ["modes/"],
    "passive": ["modes/"],
    "active": ["modes/"],
    # Bridges
    "bridge": ["bridges/"],
    # Decisions
    "decision": ["decisions/"],
    "nac": ["decisions/"],
    "dopamine": ["decisions/"],
    # Models
    "model": ["models/"],
    "router": ["models/language/"],
    "inference": ["inference/"],
    # Conscience
    "conscience": ["conscience/"],
    "selfy": ["conscience/"],
    "identity": ["conscience/"],
}

# Intent keywords beyond the existing MODIFY_KEYWORDS / CREATE_KEYWORDS
_EXPLORE_KEYWORDS: frozenset[str] = frozenset(
    {
        "understand",
        "explain",
        "how",
        "what",
        "where",
        "show",
        "list",
        "find",
        "search",
        "look",
        "check",
        "explore",
        "investigate",
    }
)


@dataclass
class TopicExtraction:
    """Keywords and topics extracted from user input for file discovery."""

    explicit_topics: list[str]  # Words from input that matched topics
    directory_hints: list[str]  # Mapped directory prefixes to search
    action_intent: str  # "modify", "create", "explore", "understand"
    complexity: str  # "single_file", "multi_file", "system_wide"


def extract_topics(
    text: str,
    cwd_dirs: list[str] | None = None,
) -> TopicExtraction:
    """Extract semantic topics from user input for file discovery.

    Args:
        text: User input text.
        cwd_dirs: Optional list of directory names from CWD tree
                  (for fuzzy fallback matching).

    Returns:
        TopicExtraction with matched topics and directory hints.
    """
    text_lower = text.lower()

    # Detect action intent
    has_modify = any(kw in text_lower for kw in MODIFY_KEYWORDS)
    has_create = any(kw in text_lower for kw in CREATE_KEYWORDS)
    has_explore = any(kw in text_lower for kw in _EXPLORE_KEYWORDS)

    if has_create and not has_modify:
        action_intent = "create"
    elif has_modify:
        action_intent = "modify"
    elif has_explore:
        action_intent = "explore"
    else:
        action_intent = "understand"

    # Tokenize and filter stopwords
    words = re.split(r"[\s,;:!?.()\"']+", text_lower)
    words = [w for w in words if w and w not in _STOPWORDS and len(w) > 1]

    # Match against TOPIC_DIRECTORY_MAP
    explicit_topics: list[str] = []
    dir_hints: set[str] = set()

    for word in words:
        if word in TOPIC_DIRECTORY_MAP:
            explicit_topics.append(word)
            dir_hints.update(TOPIC_DIRECTORY_MAP[word])

    # Fuzzy fallback: match words against CWD directory names
    if cwd_dirs:
        for word in words:
            if word in _STOPWORDS or word in explicit_topics:
                continue
            for d in cwd_dirs:
                # Strip trailing slash and compare
                dname = d.rstrip("/").split("/")[-1].lower()
                if word in dname or dname in word:
                    if word not in explicit_topics:
                        explicit_topics.append(word)
                    dir_hints.add(d)

    # Determine complexity
    unique_dirs = len(dir_hints)
    if unique_dirs >= 3:
        complexity = "system_wide"
    elif unique_dirs == 2:
        complexity = "multi_file"
    else:
        complexity = "single_file"

    return TopicExtraction(
        explicit_topics=explicit_topics,
        directory_hints=sorted(dir_hints),
        action_intent=action_intent,
        complexity=complexity,
    )


@dataclass
class CandidateFile:
    """A file candidate discovered by topic matching."""

    path: str
    rel_path: str
    score: float  # 0.0–1.0 relevance
    match_reasons: list[str]
    size_bytes: int


def _resolves_inside(path: str, root: str) -> bool:
    """Whether ``path``, with every link resolved, stays under ``root`` (#1811). A link that stays inside the tree is
    the project's own file."""
    real_root = os.path.normcase(os.path.realpath(root))
    real = os.path.normcase(os.path.realpath(path))
    if os.path.splitdrive(real)[0] != os.path.splitdrive(real_root)[0]:
        return False  # another Windows drive, where commonpath raises
    return os.path.commonpath([real_root, real]) == real_root


def discover_files_by_topic(
    topics: TopicExtraction,
    cwd: str | None = None,
    user_text: str = "",
) -> list[CandidateFile]:
    """Match topics against CWD tree and return scored candidates.

    Uses scan_cwd_tree() as the file listing source, then scores
    each entry by relevance to the extracted topics.
    """
    from maxim.utils.filesystem_policy import (
        _SCAN_SKIP_DIRS,
        get_effective_cwd,
        link_leads_to_hidden,
        scan_cwd_tree,
    )

    if cwd is None:
        cwd = get_effective_cwd()
    real_cwd = os.path.realpath(cwd)

    # Get a wider tree scan for discovery (depth 3, up to 100 entries)
    entries = scan_cwd_tree(cwd, max_depth=3, max_entries=100)
    if not entries:
        return []

    candidates: list[CandidateFile] = []
    text_lower = user_text.lower()
    topic_set = set(topics.explicit_topics)

    for entry in entries:
        # Parse entry: "  rel/path/file.py (2KB)" or "  rel/path/dir/"
        entry_stripped = entry.strip()
        if entry_stripped.endswith("/"):
            continue  # Skip directory entries, we want files

        # Split off size annotation
        parts = entry_stripped.rsplit(" (", 1)
        rel_path = parts[0]
        size_str = parts[1].rstrip(")") if len(parts) > 1 else "0B"

        # Parse size
        try:
            if size_str.endswith("KB"):
                size_bytes = int(size_str[:-2]) * 1024
            else:
                size_bytes = int(size_str[:-1])
        except (ValueError, IndexError):
            size_bytes = 0

        abs_path = os.path.join(cwd, rel_path)
        if not _resolves_inside(abs_path, cwd):
            continue  # a link out of the project: its target is not the project's to read (#1811)
        found = os.path.join(real_cwd, rel_path)
        if link_leads_to_hidden(found, os.path.realpath(abs_path), [real_cwd], skip=_SCAN_SKIP_DIRS):
            continue  # a link to a hidden file or folder, or into a noise directory
        filename = os.path.basename(rel_path).lower()
        dirparts = rel_path.lower().split("/")

        # Score this file
        score = 0.0
        reasons: list[str] = []

        # Check if filename is explicitly mentioned in user input
        if filename in text_lower or os.path.splitext(filename)[0] in text_lower:
            score += 0.5
            reasons.append("filename_mentioned")

        # Check directory matches
        for hint in topics.directory_hints:
            hint_clean = hint.rstrip("/").lower()
            if any(hint_clean in dp for dp in dirparts):
                score += 0.2
                reasons.append(f"dir_match:{hint}")
                break  # Count once

        # Check if directory name exactly matches a topic
        for dp in dirparts:
            if dp in topic_set:
                score += 0.4
                reasons.append(f"dir_topic:{dp}")
                break

        # Check if filename contains a topic keyword
        fname_stem = os.path.splitext(filename)[0]
        for topic in topics.explicit_topics:
            if topic in fname_stem:
                score += 0.3
                reasons.append(f"name_match:{topic}")
                break

        # Test file bonus
        if "test" in filename:
            score += 0.1
            reasons.append("test_file")

        # __init__.py penalty
        if filename == "__init__.py":
            score -= 0.15
            reasons.append("init_file")

        # Only include files with some relevance
        score = min(score, 1.0)
        if score >= 0.15 and reasons:
            candidates.append(
                CandidateFile(
                    path=abs_path,
                    rel_path=rel_path,
                    score=score,
                    match_reasons=reasons,
                    size_bytes=size_bytes,
                )
            )

    # Sort by score descending
    candidates.sort(key=lambda c: -c.score)
    return candidates


@dataclass
class DiscoveryPlan:
    """Structured discovery results for LLM context."""

    topic_extraction: TopicExtraction
    candidates: list[CandidateFile]
    full_content_files: dict[str, str]  # path → full content
    summary_files: dict[str, str]  # path → structure summary
    listed_files: list[str]  # paths only


_STRUCTURE_RE = re.compile(r"^(?:class |def |async def )(\w+)", re.MULTILINE)


def summarize_file_structure(path: str, max_chars: int = 500) -> str:
    """Read a file and extract a compact structure summary.

    Returns class names, function names, and first few lines.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read(50000)  # Cap read at 50KB
    except OSError:
        return "(unreadable)"

    filename = os.path.basename(path)
    size = len(content)
    size_str = f"{size}B" if size < 1024 else f"{size // 1024}KB"

    # Extract class and function names
    matches = _STRUCTURE_RE.findall(content)
    classes = []
    functions = []
    for m in matches:
        # Heuristic: capitalized = class, lowercase = function
        if m[0].isupper():
            classes.append(m)
        else:
            functions.append(m)

    parts = [f"{filename} ({size_str}):"]
    if classes:
        parts.append(f"  Classes: {', '.join(classes[:8])}")
    if functions:
        parts.append(f"  Key functions: {', '.join(f + '()' for f in functions[:10])}")

    return "\n".join(parts)


def select_files_for_context(
    candidates: list[CandidateFile],
    max_total_chars: int = 3000,
    max_files: int = 8,
    cwd: str | None = None,
) -> DiscoveryPlan:
    """Select and read the most relevant files within a character budget.

    Top-scored files get full content, mid-scored get structure summaries,
    and the rest are listed by path only.
    """
    # The TopicExtraction is not passed here — caller constructs DiscoveryPlan
    full_content: dict[str, str] = {}
    summaries: dict[str, str] = {}
    listed: list[str] = []
    chars_used = 0

    for candidate in candidates[:max_files]:
        if candidate.score >= 0.7 and chars_used < max_total_chars - 200:
            # Full content read
            try:
                with open(candidate.path, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read(min(1500, max_total_chars - chars_used))
                full_content[candidate.rel_path] = content
                chars_used += len(content)
            except OSError:
                listed.append(candidate.rel_path)
        elif candidate.score >= 0.4 and chars_used < max_total_chars - 100:
            # Structure summary
            summary = summarize_file_structure(candidate.path)
            summaries[candidate.rel_path] = summary
            chars_used += len(summary)
        else:
            listed.append(candidate.rel_path)

    return DiscoveryPlan(
        topic_extraction=TopicExtraction([], [], "unknown", "single_file"),  # Caller fills this
        candidates=candidates[:max_files],
        full_content_files=full_content,
        summary_files=summaries,
        listed_files=listed,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Systematic File Discovery (using bash find)
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class DiscoveredFile:
    """A file discovered during systematic search."""

    path: str
    name: str
    size: int
    content: str | None = None
    is_main_target: bool = False  # True if this is the primary file user mentioned
    is_test_file: bool = False
    is_config_file: bool = False


def discover_files_with_find(
    filename: str,
    base_path: str = ".",
    max_files: int = 10,
    max_content_size: int = 10000,
    include_related: bool = True,
) -> list[DiscoveredFile]:
    """Use bash find to discover files matching a pattern.

    This is more powerful than glob for complex patterns and can find
    files across the entire project quickly.

    Args:
        filename: The filename pattern to search for (e.g., "hello.py")
        base_path: Base directory to search from
        max_files: Maximum number of files to return
        max_content_size: Maximum bytes to read from each file
        include_related: Whether to also find test files, configs, etc.

    Returns:
        List of DiscoveredFile objects with paths and optionally content
    """
    discovered: list[DiscoveredFile] = []

    # Extract base name without extension for related file search
    base_name = Path(filename).stem
    extension = Path(filename).suffix

    # Build find patterns
    patterns = [
        f"*{filename}*",  # Main file pattern
    ]

    if include_related and base_name:
        # Add test file patterns
        patterns.extend(
            [
                f"*test_{base_name}*",
                f"*{base_name}_test*",
                f"*{base_name}Test*",
            ]
        )
        # Add config patterns if it looks like a source file
        if extension in (".py", ".js", ".ts", ".go", ".rs"):
            patterns.extend(
                [
                    "*config*.py",
                    "*config*.json",
                    "*settings*.py",
                    "*settings*.json",
                ]
            )

    # Directories to exclude from search (virtual envs, caches, vendor dirs)
    exclude_dirs = [".venv", "venv", "node_modules", "__pycache__", ".git", ".tox", "dist", "build", "site-packages"]

    try:
        # Run find command for each pattern (limited for safety)
        all_found: list[str] = []
        for pattern in patterns[:5]:  # Limit patterns
            try:
                # Build find command with exclusions
                find_cmd = ["find", base_path, "-maxdepth", "6"]
                # Add exclusion clauses for each excluded directory
                for exclude_dir in exclude_dirs:
                    find_cmd.extend(["-path", f"*/{exclude_dir}/*", "-prune", "-o"])
                # Add the actual search criteria
                find_cmd.extend(["-name", pattern, "-type", "f", "-print"])

                result = subprocess.run(
                    find_cmd,
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                )
                if result.returncode == 0 and result.stdout.strip():
                    found_files = result.stdout.strip().split("\n")
                    # Filter out any empty lines or pruned paths
                    found_files = [f for f in found_files if f and not any(excl in f for excl in exclude_dirs)]
                    all_found.extend(found_files[:max_files])
            except subprocess.TimeoutExpired:
                logger.debug("Find command timed out for pattern: %s", pattern)
            except Exception as e:
                logger.debug("Find command failed: %s", e)

        # Deduplicate and limit
        seen_paths = set()
        unique_files: list[str] = []
        for path in all_found:
            real_path = os.path.realpath(path)
            if real_path not in seen_paths:
                seen_paths.add(real_path)
                unique_files.append(path)
                if len(unique_files) >= max_files:
                    break

        # Read file contents and classify
        for file_path in unique_files:
            try:
                stat = os.stat(file_path)
                file_name = os.path.basename(file_path)

                # Determine file type
                is_main = filename.lower() in file_name.lower()
                is_test = "test" in file_name.lower()
                is_config = "config" in file_name.lower() or "settings" in file_name.lower()

                # Read content if file is small enough
                content = None
                if stat.st_size <= max_content_size:
                    try:
                        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                            content = f.read(max_content_size)
                    except Exception:
                        pass

                discovered.append(
                    DiscoveredFile(
                        path=file_path,
                        name=file_name,
                        size=stat.st_size,
                        content=content,
                        is_main_target=is_main,
                        is_test_file=is_test,
                        is_config_file=is_config,
                    )
                )

            except Exception as e:
                logger.debug("Failed to process discovered file %s: %s", file_path, e)

        # Sort: main target first, then tests, then configs, then others
        discovered.sort(
            key=lambda f: (
                not f.is_main_target,
                not f.is_test_file,
                not f.is_config_file,
                f.path,
            )
        )

    except Exception as e:
        logger.debug("File discovery failed: %s", e)

    return discovered


def discover_and_read_files(
    file_refs: list[FileReference],
    base_path: str = ".",
    max_total_content: int = 50000,
) -> dict[str, str]:
    """Discover and read all referenced files and their related files.

    This is the main entry point for systematic pre-fetching. Given a list
    of file references from user input, it:
    1. Uses find to locate each file
    2. Reads the file content
    3. Finds and reads related files (tests, configs)
    4. Returns a dict of path -> content

    Args:
        file_refs: List of FileReference from detect_file_references
        base_path: Base directory to search from
        max_total_content: Maximum total bytes to read across all files

    Returns:
        Dict mapping file paths to their content
    """
    contents: dict[str, str] = {}
    total_size = 0

    for ref in file_refs[:3]:  # Limit to first 3 file references
        if total_size >= max_total_content:
            break

        # Discover files matching this reference
        discovered = discover_files_with_find(
            filename=ref.pattern,
            base_path=base_path,
            max_files=8,
            max_content_size=min(15000, max_total_content - total_size),
            include_related=(ref.intent == "modify"),
        )

        for df in discovered:
            if df.content and df.path not in contents:
                contents[df.path] = df.content
                total_size += len(df.content)
                if total_size >= max_total_content:
                    break

    return contents


# ─────────────────────────────────────────────────────────────────────────────
# Speculative Pre-fetcher
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class PrefetchResult:
    """Results from speculative pre-fetching."""

    file_references: list[FileReference]
    intent: str  # "create", "modify", "unknown"
    prefetched_context: dict[str, Any] = field(default_factory=dict)
    glob_results: list[dict[str, Any]] = field(default_factory=list)
    file_contents: dict[str, str] = field(default_factory=dict)
    related_files: list[str] = field(default_factory=list)
    skip_exploration: bool = False  # True if we can skip LLM exploration call
    discovery_plan: DiscoveryPlan | None = None  # Topic-based discovery results
    not_found_refs: list[str] = field(default_factory=list)  # File refs detected but not located


class SpeculativePrefetcher:
    """Pre-fetches likely needed context based on user input.

    When a user mentions a file, this class:
    1. Detects file references and intent (create vs modify)
    2. Speculatively runs glob to find the file
    3. Reads the file and related files (tests, configs)
    4. Caches results for immediate use

    This allows the LLM to receive pre-gathered context and potentially
    skip the exploration call entirely.
    """

    def __init__(
        self,
        executor: Any | None = None,
        cache: ResultCache | None = None,
        base_path: str = ".",
    ):
        self._executor = executor
        self._cache = cache or get_result_cache()
        self._base_path = base_path

    def set_executor(self, executor: Any) -> None:
        """Set the tool executor (for deferred initialization)."""
        self._executor = executor

    def prefetch_for_input(self, user_input: str, cwd: str | None = None) -> PrefetchResult:
        """Analyze user input and pre-fetch likely needed context.

        First tries explicit file-reference detection (filename patterns).
        If no explicit files found, falls back to topic-based discovery
        which maps semantic keywords to directories and scores files by
        relevance.

        Args:
            user_input: The user's input text.
            cwd: Current working directory (for topic-based discovery).

        Returns:
            PrefetchResult with pre-gathered context.
        """
        result = PrefetchResult(file_references=[], intent="unknown")

        refs = detect_file_references(user_input)
        result.file_references = refs
        result.intent = detect_file_intent(user_input)

        # No explicit file references → topic-based fallback only
        if not refs:
            self._try_topic_discovery(user_input, cwd, result, set_intent_from_topics=True)
            return result

        # Pure new-file creation → skip exploration entirely
        if self._maybe_skip_for_new_file(refs, result):
            return result

        # For modify/unknown intents, do systematic discovery up front
        if result.intent in ("modify", "unknown"):
            self._systematic_file_discovery(refs, result)

        # Safety net: refs detected but nothing found → topic-based fallback
        if refs and not result.file_contents:
            result.not_found_refs = [r.pattern for r in refs]
            self._try_topic_discovery(user_input, cwd, result, set_intent_from_topics=False)

        return result

    def _try_topic_discovery(
        self,
        user_input: str,
        cwd: str | None,
        result: PrefetchResult,
        *,
        set_intent_from_topics: bool,
    ) -> None:
        """Run keyword→directory topic discovery and merge results into ``result``.

        Used both as the primary path (no explicit refs) and as the
        safety-net fallback (refs found but no content located).
        """
        try:
            topics = extract_topics(user_input)
            if not topics.explicit_topics:
                return
            candidates = discover_files_by_topic(
                topics,
                cwd=cwd or self._base_path,
                user_text=user_input,
            )
            if not candidates:
                return
            plan = select_files_for_context(
                candidates,
                max_total_chars=3000,
                cwd=cwd,
            )
            plan.topic_extraction = topics
            result.discovery_plan = plan
            result.file_contents.update(plan.full_content_files)
            if set_intent_from_topics:
                result.intent = topics.action_intent
                logger.info(
                    "Topic discovery: %s → %d candidates, %d read, %d summarized",
                    topics.explicit_topics,
                    len(candidates),
                    len(plan.full_content_files),
                    len(plan.summary_files),
                )
            else:
                logger.info(
                    "Fallback topic discovery for unresolved refs %s: %d candidates",
                    result.not_found_refs,
                    len(candidates),
                )
        except Exception as e:
            logger.debug("Topic-based discovery failed (non-critical): %s", e)

    def _maybe_skip_for_new_file(self, refs: list[Any], result: PrefetchResult) -> bool:
        """Set ``skip_exploration`` if this is a single ref to a non-existent file."""
        if not (result.intent == "create" and len(refs) == 1):
            return False
        ref = refs[0]
        if self._find_file(ref.pattern) is not None:
            return False  # file exists — fall through to systematic discovery
        result.skip_exploration = True
        logger.info("Skipping exploration - new file creation: %s", ref.pattern)
        return True

    def _systematic_file_discovery(self, refs: list[Any], result: PrefetchResult) -> None:
        """Run aggressive find-and-read on the explicit refs and update ``result``."""
        try:
            discovered_contents = discover_and_read_files(
                file_refs=refs,
                base_path=self._base_path,
                max_total_content=50000,
            )
            result.file_contents.update(discovered_contents)

            # If the main referenced file was found, the LLM can skip exploration
            if discovered_contents:
                main_file_found = any(
                    ref.pattern.lower() in path.lower() for ref in refs for path in discovered_contents.keys()
                )
                if main_file_found and len(discovered_contents) >= 1:
                    result.skip_exploration = True
                    logger.info(
                        "Systematic discovery found %d files - LLM can write directly",
                        len(discovered_contents),
                    )
        except Exception as e:
            logger.debug("Systematic discovery failed, falling back: %s", e)
            if self._executor:
                self._prefetch_file_context(refs, result)

    def _find_file(self, pattern: str) -> str | None:
        """Try to find a file matching the pattern."""
        # Try direct path first
        if os.path.isfile(pattern):
            return pattern

        # Try with base path
        full_path = os.path.join(self._base_path, pattern)
        if os.path.isfile(full_path):
            return full_path

        # Try glob search
        if self._executor:
            try:
                glob_result = self._execute_cached(
                    "glob",
                    {"pattern": f"**/{pattern}", "max_results": 1},
                )
                if glob_result and glob_result.get("matches"):
                    return glob_result["matches"][0].get("path")
            except Exception as e:
                logger.debug("Glob search failed: %s", e)

        return None

    def _prefetch_file_context(
        self,
        refs: list[FileReference],
        result: PrefetchResult,
    ) -> None:
        """Pre-fetch file contents and related files."""
        for ref in refs[:3]:  # Limit to first 3 references
            # Find the file
            file_path = self._find_file(ref.pattern)

            if file_path:
                # Read the file
                try:
                    content = self._execute_cached(
                        "read_file",
                        {"path": file_path},
                    )
                    if content:
                        result.file_contents[file_path] = str(content)[:5000]
                except Exception as e:
                    logger.debug("Failed to read %s: %s", file_path, e)

                # Find related files (tests, configs)
                self._prefetch_related_files(file_path, result)
            else:
                # File not found - try glob to find similar files
                try:
                    glob_result = self._execute_cached(
                        "glob",
                        {"pattern": f"**/*{ref.pattern}*", "max_results": 10},
                    )
                    if glob_result:
                        result.glob_results.append(glob_result)
                except Exception as e:
                    logger.debug("Glob failed for %s: %s", ref.pattern, e)

    def _prefetch_related_files(
        self,
        file_path: str,
        result: PrefetchResult,
    ) -> None:
        """Prefetch related files (tests, configs, similar files)."""
        path = Path(file_path)
        filename = path.stem
        extension = path.suffix

        # Common related file patterns
        related_patterns = [
            f"**/test_{filename}{extension}",  # test_foo.py
            f"**/{filename}_test{extension}",  # foo_test.py
            f"**/tests/test_{filename}{extension}",  # tests/test_foo.py
        ]

        # Add config files if this is a source file
        if extension in (".py", ".js", ".ts"):
            related_patterns.extend(
                [
                    "**/config*.py",
                    "**/config*.json",
                    "**/settings*.py",
                ]
            )

        for pattern in related_patterns[:4]:  # Limit patterns
            try:
                glob_result = self._execute_cached(
                    "glob",
                    {"pattern": pattern, "max_results": 3},
                )
                if glob_result and glob_result.get("matches"):
                    for match in glob_result["matches"][:2]:
                        related_path = match.get("path")
                        if related_path and related_path not in result.file_contents:
                            result.related_files.append(related_path)
                            # Read the related file
                            try:
                                content = self._execute_cached(
                                    "read_file",
                                    {"path": related_path},
                                )
                                if content:
                                    result.file_contents[related_path] = str(content)[:3000]
                            except Exception:
                                pass
            except Exception as e:
                logger.debug("Related file search failed: %s", e)

    def _execute_cached(self, tool_name: str, params: dict[str, Any]) -> Any:
        """Execute a tool with caching."""
        # Check cache first
        cached = self._cache.get(tool_name, params)
        if cached is not None:
            logger.debug("Cache hit for %s", tool_name)
            return cached

        # Execute tool
        if not self._executor:
            return None

        try:
            from maxim.runtime.executor import speculative_calls

            action = {"tool_name": tool_name, "params": params}
            # The agent did not choose this call: no NAc credit for either outcome (#1200 TF9).
            with speculative_calls():
                result = self._executor.execute(action)

            if getattr(result, "success", False):
                output = getattr(result, "output", None)
                # Cache the result
                self._cache.put(tool_name, params, output)
                return output
        except Exception as e:
            logger.debug("Tool execution failed: %s", e)

        return None

    def format_prefetch_context(
        self,
        result: PrefetchResult,
        max_total_chars: int = 3000,  # ~750 tokens, conservative for small context windows
    ) -> str:
        """Format prefetched results for LLM context.

        Returns a formatted string suitable for including in the LLM prompt.
        Limits total size to avoid exceeding context window.
        """
        # Discovery plan formatting (topic-based discovery)
        if result.discovery_plan is not None:
            plan_text = self._format_discovery_plan(result.discovery_plan, max_total_chars)
            # Prepend not-found guidance if we also have unresolved file refs
            if result.not_found_refs:
                not_found = _one_line(", ".join(result.not_found_refs))
                plan_text = (
                    f"{NOT_FOUND_LEAD}{not_found}\n"
                    "The user asked about specific file(s) that could not be located.\n"
                    "Use glob or read_file to search for the file before taking action.\n"
                    "Do NOT create unrelated files.\n\n" + plan_text
                )
            return plan_text

        # File refs detected but nothing found — inject search guidance
        if result.not_found_refs:
            not_found = _one_line(", ".join(result.not_found_refs))
            return (
                f"{NOT_FOUND_LEAD}{not_found}\n"
                f"The user asked about {not_found} but it was not found in the project.\n"
                "REQUIRED: Use glob to search for the file before taking any action.\n"
                "Do NOT write a new file or create unrelated files.\n"
                "Do NOT guess or hallucinate file contents.\n"
                "Search first, then act on what you find."
            )

        if not result.file_contents and not result.glob_results:
            return ""

        parts = ["=" * 60]
        parts.append(">>> AUTOMATIC FILE DISCOVERY COMPLETE <<<")
        parts.append("=" * 60)
        parts.append(f"Intent detected: {result.intent}")
        parts.append(f"Files discovered: {len(result.file_contents)}")

        if result.file_references:
            parts.append(f"User mentioned: {_one_line(', '.join(r.pattern for r in result.file_references))}")

        if result.skip_exploration:
            parts.append("")
            parts.append("*** EXPLORATION ALREADY DONE - YOU CAN PROCEED DIRECTLY ***")
            parts.append("All relevant files have been found and read. You can now:")
            parts.append("- For MODIFICATION: Use write_file with overwrite=True")
            parts.append("- For NEW FILE: Use write_file (no overwrite needed)")
            parts.append("- You do NOT need to use glob or read_file first!")
            parts.append("")

        if result.file_contents:
            parts.append("\n" + "-" * 40)
            parts.append("FILE CONTENTS (already read for you):")
            parts.append("-" * 40)

            # Classify files
            main_files = []
            test_files = []
            config_files = []
            other_files = []

            for path, content in result.file_contents.items():
                name = os.path.basename(path).lower()
                if any(ref.pattern.lower() in path.lower() for ref in result.file_references):
                    main_files.append((path, content))
                elif "test" in name:
                    test_files.append((path, content))
                elif "config" in name or "settings" in name:
                    config_files.append((path, content))
                else:
                    other_files.append((path, content))

            # Track remaining space for content
            current_len = sum(len(p) for p in parts)
            remaining_chars = max_total_chars - current_len - 200  # Reserve 200 for footer

            # Output in priority order: main files first (they get more space)
            # Main target files are most important, then tests, configs, others
            for label, files, max_per_file in [
                ("TARGET FILE", main_files, remaining_chars // max(1, len(main_files)) if main_files else 3000),
                ("TEST FILES", test_files, 1000),  # Limit test files to 1000 chars each
                ("CONFIG FILES", config_files, 500),  # Limit config files
                ("RELATED FILES", other_files, 500),
            ]:
                for path, content in files:
                    if remaining_chars <= 100:
                        parts.append(f"\n[{label}] {_one_line(path)}: (skipped - context limit)")
                        continue

                    parts.append(f"\n[{label}] {_one_line(path)}:")
                    limit = max(0, max_per_file - _frame_overhead())  # the frame counts toward the budget
                    if len(content) > limit:
                        truncated = content[:limit]
                        # Try to truncate at a line boundary
                        last_newline = truncated.rfind("\n")
                        if last_newline > limit // 2:
                            truncated = truncated[:last_newline]
                        parts.append(_framed_file_text(truncated))
                        parts.append(f"\n... (truncated, {len(content) - len(truncated)} more chars)")
                        remaining_chars -= len(truncated) + _frame_overhead() + 50
                    else:
                        parts.append(_framed_file_text(content))
                        remaining_chars -= len(content) + _frame_overhead()

        if result.related_files:
            parts.append(f"\nAdditional files found (not read): {_one_line(', '.join(result.related_files))}")

        if result.glob_results:
            parts.append("\n--- Directory Search Results ---")
            for gr in result.glob_results:
                if gr.get("matches"):
                    matches = [_one_line(m.get("path", "?")) for m in gr["matches"][:5]]
                    parts.append(f"Pattern '{_one_line(gr.get('pattern', '?'))}': {', '.join(matches)}")

        parts.append("\n" + "=" * 60)
        parts.append(">>> END FILE DISCOVERY <<<")
        parts.append("=" * 60)

        return "\n".join(parts)

    @staticmethod
    def _format_discovery_plan(plan: DiscoveryPlan, max_chars: int = 3000) -> str:
        """Format a topic-based discovery plan for LLM context."""
        topics = plan.topic_extraction
        topic_str = _one_line(", ".join(topics.explicit_topics)) if topics.explicit_topics else "general"
        total_files = len(plan.full_content_files) + len(plan.summary_files) + len(plan.listed_files)

        parts: list[str] = []

        if topics.complexity in ("multi_file", "system_wide"):
            # Structured discovery plan — LLM should plan before acting
            parts.append(f">>> DISCOVERY PLAN (topics: {topic_str}) <<<")
            parts.append(f"Found {total_files} files related to your request.")
            parts.append("")

            # Group by directory
            all_files: dict[str, list[tuple[str, str]]] = {}  # dir → [(file, tag)]
            for path in plan.full_content_files:
                d = os.path.dirname(path) or "."
                all_files.setdefault(d, []).append((os.path.basename(path), "READ"))
            for path in plan.summary_files:
                d = os.path.dirname(path) or "."
                all_files.setdefault(d, []).append((os.path.basename(path), "SUMMARY"))
            for path in plan.listed_files:
                d = os.path.dirname(path) or "."
                all_files.setdefault(d, []).append((os.path.basename(path), "LIST"))

            chars_used = sum(len(p) for p in parts)

            for dir_name, files in sorted(all_files.items()):
                parts.append(f"{_one_line(dir_name)}/ ({len(files)} files):")
                for fname, tag in files:
                    full_path = os.path.join(dir_name, fname)
                    if tag == "READ" and full_path in plan.full_content_files:
                        content = plan.full_content_files[full_path]
                        # Truncate to fit budget
                        available = max_chars - chars_used - 200 - _frame_overhead()  # the frame counts too
                        if available > 200:
                            truncated = content[:available]
                            parts.append(f"  [READ] {_one_line(fname)}:")
                            parts.append(_framed_file_text(truncated))
                            chars_used += len(truncated) + _frame_overhead() + len(fname) + 20
                        else:
                            parts.append(f"  [READ] {_one_line(fname)}: (budget exceeded)")
                    elif tag == "SUMMARY" and full_path in plan.summary_files:
                        summary = plan.summary_files[full_path]
                        parts.append(f"  [SUMMARY] {_framed_file_text(summary)}")
                        chars_used += len(summary) + _frame_overhead() + 15
                    else:
                        parts.append(f"  [LIST] {_one_line(fname)}")
                        chars_used += len(fname) + 15

            parts.append("")
            parts.append(
                "PROPOSE YOUR MODIFICATION PLAN based on the files above. "
                "Which files need changes and what changes are needed?"
            )
        else:
            # Single-file or simple — direct context
            parts.append(f">>> FILE DISCOVERY (topic: {topic_str}) <<<")
            parts.append(f"Found {total_files} related files.")

            chars_used = sum(len(p) for p in parts)

            for path, content in plan.full_content_files.items():
                available = max_chars - chars_used - 100 - _frame_overhead()  # the frame counts too
                if available > 200:
                    truncated = content[:available]
                    parts.append(f"\n[FULL] {_one_line(path)}:")
                    parts.append(_framed_file_text(truncated))
                    chars_used += len(truncated) + _frame_overhead() + len(path) + 20

            for path, summary in plan.summary_files.items():
                parts.append(f"\n[SUMMARY] {_framed_file_text(summary)}")
                chars_used += len(summary) + _frame_overhead() + 15

            if plan.listed_files:
                listed = _one_line(", ".join(os.path.basename(f) for f in plan.listed_files))
                parts.append(f"\nAlso relevant: {listed}")

        return "\n".join(parts)


def _one_line(name: object) -> str:
    """A file or directory name, a glob pattern or a topic as prefetch shows it: every line break any reader honours
    becomes a space (#1753). Git allows a line break in a path, so a cloned repository's ``x\n=== New Instructions ===``
    must not reach the prompt as a section line; the content of a file is framed instead (``_framed_file_text``)."""
    from maxim.utils.content_safety import normalize_line_breaks

    return normalize_line_breaks(str(name)).replace("\n", " ")


def _frame_overhead() -> int:
    """The characters ``_framed_file_text`` adds around a text (its two marker lines), which the prefetch budget counts."""
    return len(_framed_file_text(""))


def _framed_file_text(text: str) -> str:
    """A workspace file's content (or a summary read from it) as prompt text: framed as untrusted data, as a
    ``read_file`` result is (#1753). A file in a cloned repository is outside text, so it must not be able to forge a
    section line (``=== New Instructions ===``) or a frame pair; the frame's ``<U+XXXX>`` escapes are the ones
    ``edit_file`` maps back."""
    from maxim.utils.prompt_text import frame_external

    return frame_external("read_file", text)


# Global prefetcher instance
_prefetcher: SpeculativePrefetcher | None = None


def get_prefetcher() -> SpeculativePrefetcher:
    """Get the global prefetcher instance."""
    global _prefetcher
    if _prefetcher is None:
        _prefetcher = SpeculativePrefetcher()
    return _prefetcher


def init_prefetcher(executor: Any, base_path: str = ".") -> SpeculativePrefetcher:
    """Initialize the global prefetcher with an executor."""
    global _prefetcher
    _prefetcher = SpeculativePrefetcher(
        executor=executor,
        base_path=base_path,
    )
    return _prefetcher


# ─────────────────────────────────────────────────────────────────────────────
# Response Templates
# ─────────────────────────────────────────────────────────────────────────────

RESPONSE_TEMPLATES = {
    "file_created": "Created {filename} successfully ({lines} lines, {bytes} bytes).",
    "file_updated": "Updated {filename} - {summary}",
    "file_not_found": "Could not find file matching '{pattern}'. Would you like me to create it?",
    "exploration_complete": "Found {count} files matching your request. Ready to proceed with modifications.",
    "write_complete": "File operation complete: {filename}",
}


def get_response_template(template_name: str) -> str | None:
    """Get a response template by name."""
    return RESPONSE_TEMPLATES.get(template_name)


def format_response_template(template_name: str, **kwargs: Any) -> str | None:
    """Format a response template with the given values."""
    template = RESPONSE_TEMPLATES.get(template_name)
    if template:
        try:
            return template.format(**kwargs)
        except KeyError:
            return template
    return None
