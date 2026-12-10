"""#1806 PR 2-i review A1: only the operator verbs may name the robots.yaml writer, by an AST rule (no grep).

``utils/audit.py::robots_writer_violations`` is the C2 guard for robots.yaml: the writer lives in ``hardware/``,
which runtime, tools and agents may import, so this rule is what keeps them from writing the operator's registry.
"""

from __future__ import annotations

import pytest

from maxim.utils.audit import ROBOTS_WRITER_ALLOWED, robots_writer_violations


def test_the_tree_names_the_writer_only_where_allowed() -> None:
    from pathlib import Path

    import maxim

    assert robots_writer_violations() == []
    scripts = Path(maxim.__file__).resolve().parents[2] / "scripts"  # as the CI grep it replaced also covered
    if scripts.is_dir():
        assert robots_writer_violations(scripts) == []
    assert ROBOTS_WRITER_ALLOWED == {"devices/_write.py", "utils/audit.py"}


SPELLINGS = [
    "from maxim.hardware.config import write_robots_config\nwrite_robots_config(lambda d: None)\n",
    "from maxim.hardware import config as c\nc.write_robots_config (lambda d: None)\n",  # a space before (
    "from maxim.hardware.config import (\n    load_robots_config,\n    write_robots_config as w,\n)\n",
    "from maxim.hardware import config as c\nf = c.write_robots_config\n",
    "import functools\nfrom maxim.hardware import config\np = functools.partial(config.write_robots_config)\n",
    "from maxim.hardware import config\ngetattr(config, 'write_robots_config')(None)\n",
    "from ..hardware.config import write_robots_config\n",
]


@pytest.mark.parametrize("source", SPELLINGS)
def test_every_spelling_is_caught_anywhere_in_src(tmp_path, source) -> None:
    for where in ("runtime/agent_thing.py", "cli_extra.py", "tools/deep/nested.py"):
        path = tmp_path / where
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    hits = {v.file for v in robots_writer_violations(tmp_path)}
    assert hits == {"runtime/agent_thing.py", "cli_extra.py", "tools/deep/nested.py"}


def test_the_definition_file_is_audited_too(tmp_path) -> None:
    """Review 2-i delta D1: select_robot lives beside the writer, so a call there is caught; the def is not."""
    (tmp_path / "hardware").mkdir()
    config = tmp_path / "hardware" / "config.py"
    config.write_text("def write_robots_config(edit):\n    return edit({})\n")
    assert robots_writer_violations(tmp_path) == []
    config.write_text(config.read_text() + "\ndef _select_explicit():\n    write_robots_config(lambda d: None)\n")
    assert [v.file for v in robots_writer_violations(tmp_path)] == ["hardware/config.py"]


def test_docstrings_and_allowed_files_are_not_references(tmp_path) -> None:
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "doc.py").write_text('"""Mentions write_robots_config in prose."""\n')
    (tmp_path / "devices").mkdir()
    (tmp_path / "devices" / "_write.py").write_text("from maxim.hardware.config import write_robots_config\n")
    assert robots_writer_violations(tmp_path) == []


def test_an_unparseable_module_is_reported_not_skipped(tmp_path) -> None:
    (tmp_path / "broken.py").write_text("def (:\n")
    (violation,) = robots_writer_violations(tmp_path)
    assert violation.file == "broken.py" and "unaudited" in violation.rule
