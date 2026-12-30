"""#2057: what the prompt shows of a repository tool's result (``turn/tool_evidence.py``), from REAL tool runs.

Each test runs the tool itself, so a renderer that reads a field the tool does not set fails here.
"""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from maxim.tools.base import ToolOutput
from maxim.tools.code_tools import CodeSearchTool, RunTestsTool
from maxim.tools.filesystem import BashTool, ReadFileTool
from maxim.turn.tool_evidence import EVIDENCE_TOOLS, clip, ran_nothing, tool_evidence

LIMITS = (3000, 2000)  # a single action's and a batched action's


@pytest.fixture(autouse=True)
def _tools_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAXIM_ALLOW_BASH", "1")
    monkeypatch.setenv("MAXIM_ALLOW_RUN_TESTS", "1")


def _bash(command: str) -> ToolOutput:
    return BashTool().execute(command=command)


def _script(tmp_path: Path, body: str) -> ToolOutput:
    """``run_tests`` on a script that prints *body*'s output: the real subprocess, no pytest start-up."""
    path = tmp_path / "fake_tests.py"
    path.write_text(body, encoding="utf-8")
    return RunTestsTool(allowed_dirs=[str(tmp_path)]).execute(command=f"{sys.executable} {path}")


# ── bash ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("limit", LIMITS)
def test_bash_long_stdout_hides_neither_the_exit_code_nor_stderr(limit: int) -> None:
    result = _bash("echo FIRST; seq 1 5000; echo LAST; echo the-reason >&2; exit 3")
    assert "the-reason" not in str(result.output)[:limit]  # what the prompt got before
    text = tool_evidence("bash", result, limit)
    assert text is not None and len(text) <= limit
    assert text.startswith("The command finished. Exit code: 3 (non-zero).")
    assert all(part in text for part in ("FIRST", "LAST", "the-reason", "characters omitted"))


def test_bash_that_prints_nothing_says_so() -> None:
    assert tool_evidence("bash", _bash("true"), 3000) == (
        "The command finished. Exit code: 0 (success).\nIt printed no visible text."
    )


def test_a_command_ended_by_a_signal_did_not_finish() -> None:
    text = tool_evidence("bash", _bash("kill -TERM $$"), 3000)
    assert text is not None and text.startswith("The command was ended by signal 15.")


# ── run_tests ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("limit", LIMITS)
def test_run_tests_shows_the_start_the_end_stderr_and_the_exit_code(tmp_path: Path, limit: int) -> None:
    result = _script(
        tmp_path,
        "import sys\nprint('E   assert 41 == 42')\nprint('x' * 9000)\nprint('1 failed')\n"
        "print('a warning', file=sys.stderr)\nsys.exit(1)\n",
    )
    assert "assert 41 == 42" not in str(result.output)  # the tool's own output keeps only the end
    text = tool_evidence("run_tests", result, limit)
    assert text is not None and len(text) <= limit
    assert text.startswith("The test command finished. Exit code: 1 (not success")
    assert all(part in text for part in ("assert 41 == 42", "1 failed", "a warning"))


def test_run_tests_stderr_is_shown_on_success_too(tmp_path: Path) -> None:
    text = tool_evidence("run_tests", _script(tmp_path, "import sys; print('w', file=sys.stderr)"), 3000)
    assert text == "The test command finished. Exit code: 0 (success).\nstderr:\nw\n"


def test_the_extra_text_stays_out_of_what_learning_and_memory_read(tmp_path: Path) -> None:
    """``metadata`` goes into a failure's pain signal, and ``str(ToolOutput)`` is stored by the Hippocampus."""
    result = _script(tmp_path, "print('EARLY')\nprint('x' * 9000)\nraise SystemExit(1)\n")
    assert "EARLY" in result.prompt_evidence["stdout"]
    assert set(result.metadata) == {"returncode", "command"}
    assert "EARLY" not in str(result) and "prompt_evidence" not in str(result)
    assert result.output == ("EARLY\n" + "x" * 9000 + "\n")[-2000:]


# ── read_file ─────────────────────────────────────────────────────────────────


def test_a_file_that_fits_is_unchanged(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    result = ReadFileTool().run(path=str(tmp_path / "a.py"))
    assert tool_evidence("read_file", result, 3000) == "x = 1\n"


@pytest.mark.parametrize("limit", LIMITS)
def test_a_cut_file_says_so_and_keeps_both_ends(tmp_path: Path, limit: int) -> None:
    body = "TOP\n" + "y = 2\n" * 2000 + "BOTTOM\n"
    (tmp_path / "a.py").write_text(body)
    text = tool_evidence("read_file", ReadFileTool().run(path=str(tmp_path / "a.py")), limit)
    assert text is not None and len(text) <= limit
    assert text.startswith(f"[Too long to show whole: {len(body)} characters.")
    assert "TOP" in text and "BOTTOM" in text and "characters omitted" in text


def test_an_empty_file_is_not_silence(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("")
    assert "empty" in (tool_evidence("read_file", ReadFileTool().run(path=str(tmp_path / "a.py")), 3000) or "")


# ── search_code ───────────────────────────────────────────────────────────────


def _search(tmp_path: Path, files: int, **params: Any) -> ToolOutput:
    for i in range(files):
        (tmp_path / f"mod_{i:03}.py").write_text(f"before = {i}\ndef target_{i}():\n    return {i}\n")
    return CodeSearchTool().execute(pattern="def target", path=str(tmp_path), **params)


def test_a_search_shows_file_line_match_and_context(tmp_path: Path) -> None:
    text = tool_evidence("search_code", _search(tmp_path, 1), 3000)
    assert text == (
        f"Found 1 matches in 1 files. Paths are relative to {tmp_path.resolve()}\n"
        "mod_000.py:2\n    1: before = 0\n>>> 2: def target_0():\n    3:     return 0"
    )


def test_a_file_searched_alone_is_named(tmp_path: Path) -> None:
    _search(tmp_path, 1)
    result = CodeSearchTool().execute(pattern="def target", path=str(tmp_path / "mod_000.py"))
    text = tool_evidence("search_code", result, 3000) or ""
    assert f"relative to {tmp_path.resolve()}\nmod_000.py:2\n" in text


def _at_repo(result: ToolOutput) -> ToolOutput:
    """The result with a fixed root, so no limit below depends on how long this machine's temp path is."""
    return dataclasses.replace(result, prompt_evidence={**(result.prompt_evidence or {}), "root": "/repo"})


def test_when_contexts_do_not_fit_every_match_still_has_its_line(tmp_path: Path) -> None:
    limit = 1200
    text = tool_evidence("search_code", _at_repo(_search(tmp_path, 20)), limit)
    assert text is not None and len(text) <= limit
    with_context = text.count(">>> 2:")
    assert 0 < with_context < 20 and f"[Context omitted for {20 - with_context} matches" in text
    assert all(f"mod_{i:03}.py:2" in text for i in range(20))
    assert "stopped at max_results" in text  # 20 is the default cap


def test_when_the_lines_do_not_fit_the_missing_matches_are_counted(tmp_path: Path) -> None:
    limit = 1000
    text = tool_evidence("search_code", _at_repo(_search(tmp_path, 60, max_results=100)), limit)
    assert text is not None and len(text) <= limit
    shown = text.count(".py:2:")
    assert 0 < shown < 60 and f"[Context omitted. {60 - shown} more matches not shown" in text
    assert "stopped at max_results" not in text


def test_a_very_long_search_root_does_not_crowd_out_the_matches() -> None:
    match = {"file": "a.py", "line": 2, "match": "def t():", "context": ">>> 2: def t():"}
    result = ToolOutput(
        success=True,
        output="Found 1 matches in 1 files",
        metadata={"results": [match]},
        prompt_evidence={"root": "/r" * 2000},
    )
    text = tool_evidence("search_code", result, 3000) or ""
    assert "relative to the search path\na.py:2\n>>> 2: def t():" in text


def test_a_file_searched_alone_under_a_very_long_root_is_not_called_relative() -> None:
    match = {"file": ".", "line": 2, "match": "def t():", "context": ">>> 2: def t():"}
    result = ToolOutput(
        success=True,
        output="Found 1 matches in 1 files",
        metadata={"results": [match]},
        prompt_evidence={"root": "/r" * 2000, "only_file": "a.py"},
    )
    text = tool_evidence("search_code", result, 3000) or ""
    assert "a.py:2" in text and "elative to" not in text


def test_only_a_result_with_no_output_can_say_it_ran_nothing() -> None:
    from maxim.tools.base import NOT_RUN
    from maxim.turn.tool_evidence import ran_nothing

    assert ran_nothing(ToolOutput(success=False, error="disabled", prompt_evidence=NOT_RUN))
    assert not ran_nothing(ToolOutput(success=True, output="REAL OUTPUT", prompt_evidence=NOT_RUN))
    assert not ran_nothing(ToolOutput(success=False, error="disabled"))


@pytest.mark.parametrize("limit", [0, 10, 60, 120, 200, 400])
def test_a_search_stays_inside_any_limit(tmp_path: Path, limit: int) -> None:
    assert len(tool_evidence("search_code", _search(tmp_path, 20), limit) or "") <= limit


def test_one_huge_context_does_not_cost_the_later_matches_theirs(tmp_path: Path) -> None:
    _search(tmp_path, 4)
    (tmp_path / "a_first.py").write_text("z" * 9000 + "\ndef target_first():\n")
    text = tool_evidence("search_code", CodeSearchTool().execute(pattern="def target", path=str(tmp_path)), 2000) or ""
    assert "a_first.py:2: def target_first():" in text and "[Context omitted for 1 matches" in text
    assert text.count(">>> 2: def target_") == 4


def test_one_huge_matched_line_does_not_crowd_out_the_others(tmp_path: Path) -> None:
    (tmp_path / "a.min.js").write_text("target" + "z" * 50_000)
    (tmp_path / "b.py").write_text("target = 1\n")
    text = tool_evidence("search_code", CodeSearchTool().execute(pattern="target", path=str(tmp_path)), 2000)
    assert text is not None and len(text) <= 2000 and "[line cut]" in text and "b.py:1" in text


def test_no_match_is_stated(tmp_path: Path) -> None:
    result = CodeSearchTool().execute(pattern="absent", path=str(tmp_path))
    assert tool_evidence("search_code", result, 3000) == "Found 0 matches in 0 files."


# ── what is left to the caller ────────────────────────────────────────────────


def test_any_other_tool_or_a_result_without_output_is_the_callers() -> None:
    assert EVIDENCE_TOOLS == {"bash", "read_file", "run_tests", "search_code"}
    assert tool_evidence("glob", ToolOutput(success=True, output=["a"]), 3000) is None
    for tool in EVIDENCE_TOOLS:
        assert tool_evidence(tool, ToolOutput(success=False, error="refused"), 3000) is None
        assert tool_evidence(tool, None, 3000) is None


@pytest.mark.parametrize("size", [0, 1, 50, 99, 100, 101, 500, 10_000])
@pytest.mark.parametrize("limit", [0, 1, 10, 40, 100])
def test_clip_never_exceeds_its_limit(size: int, limit: int) -> None:
    text = "a" * size
    assert len(clip(text, limit)) <= limit
    if size <= limit:
        assert clip(text, limit) == text


_ODD: list[tuple[str, dict[str, Any]]] = [
    ("search_code", {"metadata": {"results": ["a.py:3 foo"]}}),
    ("search_code", {"metadata": {"results": [{"path": "a.py"}]}}),
    ("search_code", {"metadata": {"results": "a.py"}}),
    ("run_tests", {"prompt_evidence": {"stdout": "x"}}),
    ("run_tests", {}),
    ("bash", {}),
]


@pytest.mark.parametrize("tool,extra", _ODD)
def test_a_replacement_tools_other_shape_is_the_callers(tool: str, extra: dict[str, Any]) -> None:
    assert tool_evidence(tool, ToolOutput(success=True, output="text", **extra), 3000) is None
    assert tool_evidence("read_file", ToolOutput(success=True, output={"a": 1}), 3000) is None


def test_only_the_renderer_reads_prompt_evidence() -> None:
    """It may hold a command's whole output, so nothing that learns, stores or logs may touch it."""
    src = Path(__file__).resolve().parents[2] / "src" / "maxim"
    readers = {str(p.relative_to(src)) for p in src.rglob("*.py") if "prompt_evidence" in p.read_text(encoding="utf-8")}
    assert readers == {"tools/base.py", "tools/code_tools.py", "tools/filesystem.py", "turn/tool_evidence.py"}


def test_a_switched_off_command_tool_says_it_ran_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from maxim.tools.filesystem import ExecuteFileTool

    for var in ("BASH", "RUN_TESTS", "EXECUTE_FILE"):
        monkeypatch.setenv(f"MAXIM_ALLOW_{var}", "0")
    off = [_bash("echo x"), RunTestsTool().execute(), ExecuteFileTool().execute(path=str(tmp_path / "a.py"))]
    assert all(ran_nothing(result) and "disabled" in (result.error or "") for result in off)
    assert not ran_nothing(ToolOutput(success=False, error="BashTool disabled.")) and not ran_nothing(None)


def test_the_test_runner_is_still_found_by_the_words_people_use() -> None:
    from maxim.tools.learned_index import LearnedToolIndex

    words = LearnedToolIndex()._extract_keywords(RunTestsTool())
    assert {"pytest", "pass", "fail", "summary", "last", "part", "prints", "shown", "stderr", "exit"} <= words


def test_each_tool_rendered_here_declares_its_output_untrusted() -> None:
    declared = {tool.name for tool in (BashTool, CodeSearchTool, ReadFileTool, RunTestsTool) if tool.untrusted_output}
    assert declared == EVIDENCE_TOOLS


def test_the_module_loads_no_bio_module() -> None:
    code = (
        "import sys, maxim.turn.tool_evidence\n"
        "print([m for m in sys.modules if m.startswith(('maxim.memory', 'maxim.decisions', 'numpy'))])"
    )
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "[]"
