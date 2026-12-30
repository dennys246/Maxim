"""Code-aware tools for searching and analyzing source code."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from maxim.tools.base import NOT_RUN, Effect, Tool, ToolErrorKind, ToolOutput, contained_path
from maxim.utils.filesystem_policy import link_leads_to_hidden
from maxim.utils.net import redact_urls
from maxim.utils.gpu_compat import env_flag as _env_flag


class CodeSearchTool(Tool):
    """Search file contents with regex support."""

    name = "search_code"
    effect = Effect.READ
    untrusted_output = True  # a repository's text: framed external (#2057)
    description = "Search file contents with regex support"
    input_schema = {
        "pattern": str,
        "path": (str, "."),
        "file_pattern": (str, None),
        "max_results": (int, 20),
        "context_lines": (int, 3),
    }

    def __init__(self, allowed_dirs: list[str] | None = None) -> None:
        super().__init__()
        self._allowed_dirs = [os.path.realpath(d) for d in allowed_dirs] if allowed_dirs else None

    def execute(self, **kwargs) -> ToolOutput:
        pattern = kwargs["pattern"]
        search_path = kwargs.get("path", ".")
        file_pattern = kwargs.get("file_pattern")
        max_results = kwargs.get("max_results", 20)
        context_lines = kwargs.get("context_lines", 3)

        try:
            regex = re.compile(pattern)
        except re.error as e:
            return ToolOutput(success=False, error=f"Invalid regex: {e}", error_kind=ToolErrorKind.INVALID_INPUT)

        search_root = Path(search_path).resolve()
        if not search_root.exists():
            return ToolOutput(
                success=False, error=f"Path not found: {search_path}", error_kind=ToolErrorKind.FILE_NOT_FOUND
            )

        # Validate against allowed_dirs
        if self._allowed_dirs:
            real_path = str(search_root)
            if not any(real_path.startswith(d + os.sep) or real_path == d for d in self._allowed_dirs):
                return ToolOutput(
                    success=False, error="Path outside allowed directories", error_kind=ToolErrorKind.PERMISSION_DENIED
                )

        results = []
        files_searched = 0

        # Walk directory tree
        if search_root.is_file():
            files_to_search = [search_root]
        else:
            glob_pattern = file_pattern or "*"
            files_to_search = sorted(search_root.rglob(glob_pattern))

        for file_path in files_to_search:
            # Skip binary files and hidden directories
            if any(part.startswith(".") for part in file_path.relative_to(search_root).parts):
                continue
            # A hit is judged by the file it resolves to, and that is the file read. A search root that is a file was
            # resolved above.
            try:
                if not file_path.is_file():  # raises when the target's directory may not be entered
                    continue
                real = file_path.resolve()
            except (OSError, RuntimeError):  # a link loop raises RuntimeError before Python 3.13
                continue
            homes = [str(search_root), *(self._allowed_dirs or [])]
            if contained_path(str(real), self._allowed_dirs) is None or link_leads_to_hidden(
                str(file_path), str(real), homes
            ):
                continue
            try:
                content = real.read_text(encoding="utf-8", errors="ignore")
            except (PermissionError, OSError):
                continue

            files_searched += 1
            lines = content.splitlines()

            for i, line in enumerate(lines):
                if regex.search(line):
                    # Extract context
                    start = max(0, i - context_lines)
                    end = min(len(lines), i + context_lines + 1)
                    context = []
                    for j in range(start, end):
                        prefix = ">>>" if j == i else "   "
                        context.append(f"{prefix} {j + 1}: {lines[j]}")

                    results.append(
                        {
                            "file": str(file_path.relative_to(search_root)),
                            "line": i + 1,
                            "match": line.strip(),
                            "context": "\n".join(context),
                        }
                    )

                    if len(results) >= max_results:
                        break
            if len(results) >= max_results:
                break

        return ToolOutput(
            success=True,
            output=f"Found {len(results)} matches in {files_searched} files",
            metadata={"results": results, "files_searched": files_searched},
            prompt_evidence={
                "stopped_at_max": len(results) >= max_results,
                # ``file`` is relative to the search root, which a file searched alone turns into ".".
                "root": str(search_root.parent if search_root.is_file() else search_root),
                "only_file": search_root.name if search_root.is_file() else None,
            },
        )


class RunTestsTool(Tool):
    """Run a test command; the model sees its exit code, stdout and stderr (counts are not parsed).

    ``output`` is the last 2,000 characters of stdout; the return code goes to ``metadata`` and the stderr tail to
    ``error`` (on failure only). Learning and memory read those; the follow-up prompt reads the whole streams from
    ``prompt_evidence`` (#2057, ``turn/tool_evidence.py``).

    Contained (#949): it runs in ``tool_workdir(allowed_dirs)`` -- the project when it lies inside the
    mode's ``allowed_dirs``, else ``allowed_dirs[0]`` -- ``test_path`` must resolve inside ``allowed_dirs``,
    and the environment is the host-tool allowlist, so the parent's environment secrets never reach it.
    The command itself is still a model-chosen argv run on the host (paths inside it are not checked):
    a contained host tool, not a sandbox.
    """

    name = "run_tests"
    effect = Effect.ALL  # spawns a model-chosen argv
    untrusted_output = True  # a command's text: framed external (#2057)
    description = (
        # Its words seed ``LearnedToolIndex``: a dropped one stops a request from finding this tool.
        "Run a test command; returns its exit code, stderr and stdout, where pytest prints its pass/fail summary in "
        "the last part. Counts are not parsed, and the middle of a long stream is not shown"
    )
    timeout = 300.0  # 5 minutes for test suites
    input_schema = {
        "command": (str, "python -m pytest"),
        "test_path": (str, None),
        "timeout": (int, 120),
    }

    def __init__(self, allowed_dirs: list[str] | None = None) -> None:
        super().__init__()
        self._allowed_dirs = [os.path.realpath(d) for d in allowed_dirs] if allowed_dirs else None

    def execute(self, **kwargs) -> ToolOutput:
        # Opt-in like BashTool: ``command`` is an arbitrary model-supplied
        # argv run with no allowed_dirs and no dangerous-pattern filter, so
        # "run the tests" was an ungated shell primitive.
        if not _env_flag("MAXIM_ALLOW_RUN_TESTS", False):
            return ToolOutput(
                success=False,
                error="RunTestsTool disabled. Set MAXIM_ALLOW_RUN_TESTS=1 to enable.",
                prompt_evidence=NOT_RUN,
                error_kind=ToolErrorKind.PERMISSION_DENIED,
            )

        command = kwargs.get("command", "python -m pytest")
        test_path = kwargs.get("test_path")
        timeout = kwargs.get("timeout", 120)

        from maxim.tools.base import host_tool_env, tool_workdir

        workdir = tool_workdir(self._allowed_dirs)
        cmd_parts = command.split()
        if test_path:
            contained = contained_path(test_path, self._allowed_dirs, base=workdir)
            if contained is None:
                return ToolOutput(
                    success=False,
                    error=f"test_path {test_path!r} is outside the allowed directories",
                    error_kind=ToolErrorKind.PERMISSION_DENIED,
                )
            cmd_parts.append(contained)

        try:
            result = subprocess.run(
                cmd_parts,
                capture_output=True,
                text=True,
                timeout=timeout,
                shell=False,
                cwd=workdir,
                env=host_tool_env(),
            )
        except subprocess.TimeoutExpired:
            return ToolOutput(
                success=False, error=f"Tests timed out after {timeout}s", error_kind=ToolErrorKind.TIMEOUT
            )
        except FileNotFoundError:
            return ToolOutput(
                success=False, error=f"Command not found: {cmd_parts[0]}", error_kind=ToolErrorKind.FILE_NOT_FOUND
            )

        success = result.returncode == 0
        # Reduce, then cut (#1801 F2): a tail cut can drop a URL's scheme, so no URL is seen after it.
        stdout_text, stderr_text = redact_urls(result.stdout), redact_urls(result.stderr)
        output_text = stdout_text[-2000:] if len(stdout_text) > 2000 else stdout_text
        error_text = stderr_text[-1000:] if len(stderr_text) > 1000 else stderr_text

        return ToolOutput(
            success=success,
            output=output_text,
            error=error_text if not success else None,
            error_kind=ToolErrorKind.EXTERNAL_FAILURE if not success else None,
            metadata={"returncode": result.returncode, "command": " ".join(cmd_parts)},
            prompt_evidence={"returncode": result.returncode, "stdout": stdout_text, "stderr": stderr_text},
        )
