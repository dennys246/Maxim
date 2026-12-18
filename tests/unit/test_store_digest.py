"""The data-home stores digest (#1944 PR B): ``src/maxim/utils/store_digest.py`` and its by-path loader for scripts.

The B4 fence compares a resumed run's boot digest with its prior's end digest, and the harness digests its copy of the
home with the same function, so the digest must survive a ``copytree`` and must count everything the exclusion list
does not name (docs/plans/run_evidence_stamps_approach.md §Final stamp names).
"""

from __future__ import annotations

import ast
import os
import shutil
import sys
from pathlib import Path

import pytest

from maxim.utils import store_digest as sd

REPO = Path(__file__).resolve().parents[2]


def _home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    (home / "components").mkdir(parents=True)
    (home / "components" / "spec.yaml").write_text("name: x\n")
    (home / "sim_reports" / "s1").mkdir(parents=True)
    (home / "sim_reports" / "s1" / "aut_hippocampus.json").write_text("{}")
    (home / "sim_reports" / "s1" / "report.json").write_text('{"llm_summary": "a"}')
    (home / "util").mkdir()
    (home / "util" / "cost_state.json").write_text("{}")
    (home / "util" / "config.json.lock").write_text("")
    (home / "run" / "llm_server").mkdir(parents=True)
    (home / "run" / "llm_server" / "8100.json").write_text("{}")
    (home / "harness_logs").mkdir()
    (home / "harness_logs" / "h.log").write_text("x")
    gguf = tmp_path / "gguf_cache"
    gguf.mkdir()
    (gguf / "m.gguf").write_bytes(b"weights")
    (home / "models").symlink_to(gguf, target_is_directory=True)
    return home


def test_the_exclusion_list_is_pinned() -> None:
    assert sd.STORES_DIGEST_EXCLUDES == (
        "models",
        "harness_logs",
        "sim_reports/*/report.json",
        "util/cost_state.json",
        "run/llm_server",
        "last_runs.json",  # #1944 PR B5: the CLI's own pre-boot writes, found by the dry boot
        "util/active_llm_model.solo.txt",
    )


@pytest.mark.parametrize(
    ("rel", "want"),
    [
        ("models", True),
        ("x/models", False),
        ("harness_logs", True),
        ("sim_reports/s1/report.json", True),
        ("sim_reports/s1/sub/report.json", False),
        ("sim_reports/report.json", False),
        ("util/cost_state.json", True),
        ("util/config.json.lock", False),
        ("run/llm_server", True),
        ("run/llm_server_pids.json", False),
        ("components/spec.yaml", False),
        ("last_runs.json", True),
        ("x/last_runs.json", False),
        ("util/active_llm_model.solo.txt", True),
        # Another role's file stays counted (B4 pins MAXIM_ROLE=solo), and so does the legacy unsuffixed one.
        ("util/active_llm_model.leader.txt", False),
        ("util/active_llm_model.peer.txt", False),
        ("util/active_llm_model.txt", False),
    ],
)
def test_exclusions_match_an_exact_depth(rel: str, want: bool) -> None:
    assert sd.excluded(rel) is want


def test_a_full_copy_keeps_the_digest(tmp_path: Path) -> None:
    home = _home(tmp_path)
    copy = tmp_path / "copy"
    shutil.copytree(home, copy, symlinks=True)
    assert sd.stores_digest(home) == sd.stores_digest(copy)


def test_excluded_paths_never_change_the_digest(tmp_path: Path) -> None:
    home = _home(tmp_path)
    before = sd.stores_digest(home)
    (home / "sim_reports" / "s1" / "report.json").write_text('{"llm_summary": "b"}')
    (home / "util" / "cost_state.json").write_text('{"spent": 1}')
    (home / "run" / "llm_server" / "8101.json").write_text("{}")
    (home / "harness_logs" / "h2.log").write_text("y")
    (tmp_path / "gguf_cache" / "m.gguf").write_bytes(b"other weights")  # behind the models link, never followed
    assert sd.stores_digest(home) == before


@pytest.mark.parametrize(
    "change",
    [
        lambda h: (h / "components" / "spec.yaml").write_text("name: y\n"),
        lambda h: (h / "sim_reports" / "s1" / "aut_hippocampus.json").write_text("{ }"),
        lambda h: (h / "util" / "config.json.lock").unlink(),  # a lock file is counted like any other file
        lambda h: (h / "skills").mkdir() or (h / "skills" / "new.json").write_text("{}"),  # a store nobody listed
        lambda h: (h / "components" / "spec.yaml").rename(h / "components" / "renamed.yaml"),
        lambda h: (h / "link").symlink_to(h / "components"),
    ],
)
def test_anything_not_excluded_changes_the_digest(tmp_path: Path, change) -> None:
    home = _home(tmp_path)
    before = sd.stores_digest(home)
    change(home)
    assert sd.stores_digest(home) != before


def test_empty_directories_and_modes_add_nothing(tmp_path: Path) -> None:
    home = _home(tmp_path)
    before = sd.stores_digest(home)
    (home / "memory" / "deep").mkdir(parents=True)
    os.chmod(home / "components" / "spec.yaml", 0o600)
    os.utime(home / "components" / "spec.yaml", (1, 1))
    assert sd.stores_digest(home) == before


def test_a_symlink_inside_the_home_is_recorded_by_its_target_text_and_never_followed(tmp_path: Path) -> None:
    home = _home(tmp_path)
    (home / "components" / "alias").symlink_to("spec.yaml")
    (home / "skills").symlink_to(home / "components", target_is_directory=True)
    entries = sd.stores_entries(home)
    assert ("symlink", "components/alias", "spec.yaml") in entries
    assert ("symlink", "skills", str(home / "components")) in entries
    assert not any(rel.startswith("skills/") for _, rel, _ in entries)


@pytest.mark.parametrize("target", ["outside_dir", "outside_file", "dangling_outside", "relative_escape"])
def test_a_symlink_that_leaves_the_home_refuses_the_digest(tmp_path: Path, target: str) -> None:
    """A copy keeps a link's text, so it would still read bytes outside the copied home that no digest binds."""
    home = _home(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "f.txt").write_text("a")
    link = home / "components" / "out"
    if target == "outside_dir":
        link.symlink_to(outside, target_is_directory=True)
    elif target == "outside_file":
        link.symlink_to(outside / "f.txt")
    elif target == "dangling_outside":
        link.symlink_to(tmp_path / "nowhere")
    else:
        link.symlink_to("../../outside/f.txt")
    with pytest.raises(OSError, match="outside the data home"):
        sd.stores_digest(home)


def test_the_excluded_models_link_may_leave_the_home(tmp_path: Path) -> None:
    home = _home(tmp_path)  # models -> tmp_path/gguf_cache, outside the home
    assert isinstance(sd.stores_digest(home), str)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
def test_a_fifo_is_digested_by_path_and_kind(tmp_path: Path) -> None:
    home = _home(tmp_path)
    before = sd.stores_digest(home)
    os.mkfifo(home / "components" / "pipe")
    assert ("other", "components/pipe", "") in sd.stores_entries(home)
    assert sd.stores_digest(home) != before


def test_a_deep_tree_is_walked_without_recursion(tmp_path: Path) -> None:
    home = _home(tmp_path)
    deep = home / "deep"
    for _ in range(60):
        deep = deep / "d"
    deep.mkdir(parents=True)
    (deep / "leaf.txt").write_text("x")
    import sys as _sys

    limit = _sys.getrecursionlimit()
    _sys.setrecursionlimit(50)  # a recursive walk of 60 levels would raise RecursionError here
    try:
        entries = sd.stores_entries(home)
    finally:
        _sys.setrecursionlimit(limit)
    assert any(rel.endswith("/leaf.txt") for _, rel, _ in entries)


def test_a_missing_root_has_no_entries(tmp_path: Path) -> None:
    assert sd.stores_entries(tmp_path / "absent") == []
    assert sd.stores_digest(tmp_path / "absent") == sd.digest_entries([])


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX permissions and a non-root user")
def test_an_unreadable_store_raises_rather_than_reading_as_absent(tmp_path: Path) -> None:
    home = _home(tmp_path)
    secret = home / "components" / "spec.yaml"
    os.chmod(secret, 0)
    try:
        with pytest.raises(OSError):
            sd.stores_digest(home)
    finally:
        os.chmod(secret, 0o644)


def test_the_module_is_stdlib_only() -> None:
    tree = ast.parse((REPO / "src" / "maxim" / "utils" / "store_digest.py").read_text())
    imported: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imported |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            imported.add((n.module or "").split(".")[0])
    assert "maxim" not in imported
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}


def test_scripts_load_the_same_definition_by_path(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import _store_digest
    finally:
        sys.path.remove(str(REPO / "scripts"))
    assert Path(_store_digest._SOURCE) == REPO / "src" / "maxim" / "utils" / "store_digest.py"
    assert _store_digest.STORES_DIGEST_EXCLUDES == sd.STORES_DIGEST_EXCLUDES
    home = _home(tmp_path)
    assert _store_digest.stores_digest(home) == sd.stores_digest(home)
    assert "maxim" not in _store_digest._module.__dict__
