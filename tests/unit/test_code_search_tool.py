"""Unit tests for CodeSearchTool (Phase 2, #11b)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from maxim.agents.bus import ToolErrorKind
from maxim.tools.code_tools import CodeSearchTool


def _make_files(tmp_path: Path) -> Path:
    """Create a small project tree with searchable content."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "main.py").write_text(
        "import os\ndef main():\n    print('hello')\n    return 0\n",
        encoding="utf-8",
    )
    (src / "utils.py").write_text(
        "def helper():\n    return 42\n\ndef another():\n    return 99\n",
        encoding="utf-8",
    )
    (src / "notes.txt").write_text(
        "This is a note.\nreturn value docs\n",
        encoding="utf-8",
    )
    return src


class TestCodeSearchTool:
    """Tests for CodeSearchTool."""

    def test_basic_regex_search(self, tmp_path: Path) -> None:
        """Find matches with correct line numbers."""
        src = _make_files(tmp_path)
        tool = CodeSearchTool()

        result = tool.execute(pattern=r"def \w+", path=str(src))

        assert result.success is True
        matches = result.metadata["results"]
        assert len(matches) >= 3  # main, helper, another
        # Verify line numbers are ints > 0
        for m in matches:
            assert isinstance(m["line"], int)
            assert m["line"] > 0

    def test_context_lines(self, tmp_path: Path) -> None:
        """context_lines=2 returns surrounding lines with >>> marker."""
        src = _make_files(tmp_path)
        tool = CodeSearchTool()

        result = tool.execute(
            pattern="return 42",
            path=str(src),
            context_lines=2,
        )

        assert result.success is True
        matches = result.metadata["results"]
        assert len(matches) >= 1
        ctx = matches[0]["context"]
        assert ">>>" in ctx  # match line marker
        assert "return 42" in ctx

    def test_file_pattern_filter(self, tmp_path: Path) -> None:
        """file_pattern='*.py' excludes .txt files."""
        src = _make_files(tmp_path)
        tool = CodeSearchTool()

        result = tool.execute(
            pattern="return",
            path=str(src),
            file_pattern="*.py",
        )

        assert result.success is True
        files_matched = {m["file"] for m in result.metadata["results"]}
        for f in files_matched:
            assert f.endswith(".py"), f"Non-.py file in results: {f}"

    def test_invalid_regex(self, tmp_path: Path) -> None:
        """Bad regex returns INVALID_INPUT error."""
        src = _make_files(tmp_path)
        tool = CodeSearchTool()

        result = tool.execute(pattern="[unclosed", path=str(src))

        assert result.success is False
        assert result.error_kind is ToolErrorKind.INVALID_INPUT
        assert "regex" in result.error.lower() or "Invalid" in result.error

    def test_no_matches(self, tmp_path: Path) -> None:
        """Pattern with no matches returns success with 0 results."""
        src = _make_files(tmp_path)
        tool = CodeSearchTool()

        result = tool.execute(
            pattern="zzz_nonexistent_pattern_zzz",
            path=str(src),
        )

        assert result.success is True
        assert len(result.metadata["results"]) == 0

    def test_max_results_limit(self, tmp_path: Path) -> None:
        """max_results caps the number of returned matches."""
        src = tmp_path / "many"
        src.mkdir()
        # Create a file with many matching lines
        lines = [f"item_{i} = value" for i in range(50)]
        (src / "big.py").write_text("\n".join(lines), encoding="utf-8")

        tool = CodeSearchTool()
        result = tool.execute(
            pattern="item_",
            path=str(src),
            max_results=3,
        )

        assert result.success is True
        assert len(result.metadata["results"]) == 3

    def test_path_not_found(self, tmp_path: Path) -> None:
        """Searching a nonexistent directory returns FILE_NOT_FOUND."""
        tool = CodeSearchTool()
        result = tool.execute(
            pattern="anything",
            path=str(tmp_path / "no_such_dir"),
        )

        assert result.success is False
        assert result.error_kind is ToolErrorKind.FILE_NOT_FOUND


class TestLinksOutOfTheProject:
    """Every hit is judged by the file it resolves to."""

    def _found(self, root: Path, allowed: list[Path] | None, **kwargs) -> list[str]:
        tool = CodeSearchTool(allowed_dirs=[str(d) for d in allowed] if allowed else None)
        result = tool.execute(pattern="CANARY", path=str(root), **kwargs)
        assert result.success is True
        assert result.metadata["files_searched"] >= 1, "the project's own file was searched"
        return [match["file"] for match in result.metadata["results"]]

    def _project(self, tmp_path: Path) -> tuple[Path, Path]:
        project, outside = tmp_path / "project", tmp_path / "outside"
        project.mkdir()
        outside.mkdir()
        (project / "own.py").write_text("CANARY own\n", encoding="utf-8")
        (outside / "secret.py").write_text("CANARY secret\n", encoding="utf-8")
        return project, outside

    def test_a_linked_file_outside_is_not_read(self, tmp_path: Path) -> None:
        project, outside = self._project(tmp_path)
        (project / "conf.py").symlink_to(outside / "secret.py")
        assert self._found(project, [project]) == ["own.py"]

    def test_a_linked_folder_outside_is_not_read(self, tmp_path: Path) -> None:
        project, outside = self._project(tmp_path)
        (project / "vendor").symlink_to(outside, target_is_directory=True)
        assert self._found(project, [project]) == ["own.py"]
        # a file pattern that names the link walks through it
        (project / "vendor2").mkdir()
        (project / "vendor2" / "own.py").write_text("CANARY\n", encoding="utf-8")
        assert self._found(project, [project], file_pattern="vendor*/*.py") == ["vendor2/own.py"]

    def test_a_linked_single_file_outside_is_refused(self, tmp_path: Path) -> None:
        project, outside = self._project(tmp_path)
        (project / "conf.py").symlink_to(outside / "secret.py")
        result = CodeSearchTool(allowed_dirs=[str(project)]).execute(pattern="CANARY", path=str(project / "conf.py"))
        assert result.success is False and result.error_kind == ToolErrorKind.PERMISSION_DENIED

    def test_a_link_into_a_hidden_folder_is_skipped_like_the_folder(self, tmp_path: Path) -> None:
        project, _ = self._project(tmp_path)
        (project / ".git").mkdir()
        (project / ".git" / "config").write_text("CANARY token\n", encoding="utf-8")
        (project / "settings.txt").symlink_to(project / ".git" / "config")
        assert self._found(project, [project]) == ["own.py"]

    def test_a_link_inside_the_project_is_still_searched(self, tmp_path: Path) -> None:
        """Also when the project itself sits under a hidden directory, and with no allowed directories set."""
        base = tmp_path / ".worktrees"
        base.mkdir()
        project, outside = self._project(base)
        (project / "alias.py").symlink_to(project / "own.py")
        assert self._found(project, [project]) == ["alias.py", "own.py"]
        assert self._found(project, None) == ["alias.py", "own.py"]
        (tmp_path / "open").mkdir()
        free, elsewhere = self._project(tmp_path / "open")
        (free / "conf.py").symlink_to(elsewhere / "secret.py")
        assert self._found(free, None) == ["conf.py", "own.py"]

    def test_a_link_to_a_sibling_folder_is_found_below_a_hidden_parent(self, tmp_path: Path) -> None:
        """The search starts in ``src/`` and the link leads to ``lib/``: judged below the directory they share."""
        project = tmp_path / ".worktrees" / "p"
        (project / "src").mkdir(parents=True)
        (project / "lib").mkdir()
        (project / "src" / "own.py").write_text("CANARY\n", encoding="utf-8")
        (project / "lib" / "b.py").write_text("CANARY\n", encoding="utf-8")
        (project / "src" / "link.py").symlink_to(project / "lib" / "b.py")
        for allowed in (None, [tmp_path], [tmp_path, project], [project]):
            assert self._found(project / "src", allowed) == ["link.py", "own.py"], allowed

    def test_an_allowed_hidden_folder_can_be_linked_to(self, tmp_path: Path) -> None:
        project, _ = self._project(tmp_path)
        notes = tmp_path / ".notes"
        notes.mkdir()
        (notes / "n.py").write_text("CANARY\n", encoding="utf-8")
        (project / "n.py").symlink_to(notes / "n.py")
        assert self._found(project, [project, notes]) == ["n.py", "own.py"]
        assert self._found(project, [tmp_path]) == ["own.py"]

    @pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root may enter any directory")
    def test_a_link_that_cannot_be_followed_does_not_end_the_search(self, tmp_path: Path) -> None:
        project, _ = self._project(tmp_path)
        closed = tmp_path / "closed"
        closed.mkdir()
        (closed / "x.py").write_text("CANARY\n", encoding="utf-8")
        (project / "a.py").symlink_to(closed / "x.py")
        closed.chmod(0)
        try:
            assert self._found(project, [project]) == ["own.py"]
        finally:
            closed.chmod(0o700)
