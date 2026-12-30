"""#1811: a file-tool containment root that is a symbolic link is refused before anything is created through it.

Maxim's own reads and writes under the workspace never follow a link either, and topic prefetch keeps to the project.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from maxim.exceptions import SECURITY_REFUSALS, ContainmentRootRefused
from maxim.utils import filesystem_policy as fp


@pytest.fixture(autouse=True)
def _restore_effective_cwd(monkeypatch: pytest.MonkeyPatch):
    """Reset the tracked working directory only after the chdir is undone: a reset while still inside a test's
    linked repository leaves it there, and every later test reading the workspace is then refused."""
    yield
    monkeypatch.undo()
    fp.reset_effective_cwd()


@pytest.fixture
def linked_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """``repo/.maxim_workspace -> victim/``, with ``victim/id_key`` holding a secret; the repo is the CWD."""
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "id_key").write_text("secret")
    repo = tmp_path / "repo"
    repo.mkdir()
    os.symlink(victim, repo / fp.WORKSPACE_FOLDER_NAME)
    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path / "data_home"))
    monkeypatch.chdir(repo)
    fp.reset_effective_cwd()
    yield repo, victim
    fp.reset_effective_cwd()


def _build(**kw):
    from maxim.runtime.bootstrap import build_tool_registry

    return build_tool_registry(internet_launch_enabled=False, approval_exempt=False, **kw)


@pytest.mark.parametrize("mode", ["passive", "active", "singularity"])
def test_a_linked_workspace_refuses_the_registry_and_creates_nothing_in_its_target(
    linked_repo: tuple[Path, Path], mode: str
) -> None:
    _repo, victim = linked_repo
    with pytest.raises(ContainmentRootRefused, match="workspace folder"):
        _build(operational_mode=mode)
    assert sorted(p.name for p in victim.iterdir()) == ["id_key"]


def test_a_linked_override_root_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "target"
    target.mkdir()
    root = tmp_path / "root"
    os.symlink(target, root)
    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path / "data_home"))
    cwd = tmp_path / "cwd"  # a plain working directory, so only the override root can be refused
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    fp.reset_effective_cwd()
    try:
        with pytest.raises(ContainmentRootRefused, match="containment root"):
            _build(operational_mode="active", allowed_dirs_override=[str(root)])
    finally:
        fp.reset_effective_cwd()
    assert list(target.iterdir()) == []


def test_maxim_run_workspace_refuses_a_linked_workspace_under_its_home(tmp_path: Path) -> None:
    """``maxim.run()`` roots its tools at ``<home>/.maxim_workspace`` (api.py::_run_workspace)."""
    from maxim.api import _run_workspace

    target = tmp_path / "target"
    target.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    os.symlink(target, home / fp.WORKSPACE_FOLDER_NAME)
    with pytest.raises(ContainmentRootRefused):
        _run_workspace(home)
    assert list(target.iterdir()) == []


def test_every_workspace_reader_is_refused(linked_repo: tuple[Path, Path]) -> None:
    """The plan dashboard/logger, the memory agent and the prompt builder all take the path from here."""
    repo, _victim = linked_repo
    with pytest.raises(ContainmentRootRefused):
        fp.get_workspace_path(str(repo))
    with pytest.raises(ContainmentRootRefused):
        fp.ensure_workspace_exists(str(repo))


def test_a_broad_except_must_re_raise_the_refusal() -> None:
    assert ContainmentRootRefused in SECURITY_REFUSALS


def test_a_real_workspace_builds_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Positive control: a real directory (also under a linked PARENT, which the operator chose) is accepted."""
    real_parent = tmp_path / "real"
    (real_parent / "repo").mkdir(parents=True)
    linked_parent = tmp_path / "via_link"
    os.symlink(real_parent, linked_parent)
    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path / "data_home"))
    monkeypatch.chdir(linked_parent / "repo")
    fp.reset_effective_cwd()
    try:
        registry = _build(operational_mode="passive")
    finally:
        fp.reset_effective_cwd()
    assert registry.get("read_file") is not None
    assert (real_parent / "repo" / fp.WORKSPACE_FOLDER_NAME / "drafts").is_dir()


def test_a_dangling_workspace_link_is_refused_too(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    os.symlink(tmp_path / "missing", repo / fp.WORKSPACE_FOLDER_NAME)
    with pytest.raises(ContainmentRootRefused):
        fp.get_workspace_path(str(repo))
    assert not (tmp_path / "missing").exists()


@pytest.mark.parametrize("subdir", ["drafts", "notes", "plans", "scratch"])
def test_a_linked_workspace_subfolder_is_refused(tmp_path: Path, subdir: str) -> None:
    """The workspace folder is real, one of its subfolders is a link."""
    victim = tmp_path / "victim"
    victim.mkdir()
    workspace = tmp_path / "repo" / fp.WORKSPACE_FOLDER_NAME
    workspace.mkdir(parents=True)
    os.symlink(victim, workspace / subdir)
    with pytest.raises(ContainmentRootRefused, match="subfolder"):
        fp.ensure_workspace_exists(str(tmp_path / "repo"))
    assert list(victim.iterdir()) == []


def test_the_memory_agent_never_reads_working_notes_through_a_link(tmp_path: Path) -> None:
    """A linked notes/context.md is not read."""
    from maxim.agents.memory_agent import MemoryAgent

    secret = tmp_path / "other.txt"
    secret.write_text("TOP-SECRET")
    workspace = tmp_path / fp.WORKSPACE_FOLDER_NAME
    (workspace / "notes").mkdir(parents=True)
    os.symlink(secret, workspace / "notes" / "context.md")
    agent = MemoryAgent.__new__(MemoryAgent)
    agent._workspace_path = str(workspace)
    assert agent._read_working_notes() == ""
    (workspace / "notes" / "context.md").unlink()
    (workspace / "notes" / "context.md").write_text("my notes")
    assert agent._read_working_notes() == "my notes"  # positive control


def test_the_plan_writers_never_write_through_a_link(tmp_path: Path) -> None:
    """The plan logger appends to plans/history.md; the dashboard writes plans/ACTIVE_PLAN.md via a .tmp file."""
    target = tmp_path / "other.txt"
    target.write_text("original\n")
    workspace = tmp_path / fp.WORKSPACE_FOLDER_NAME
    (workspace / "plans").mkdir(parents=True)
    for name, mode in (("history.md", "a"), ("ACTIVE_PLAN.md.tmp", "w")):
        link = workspace / "plans" / name
        os.symlink(target, link)
        with pytest.raises(OSError):
            fp.open_no_follow(str(link), mode, base=str(workspace))
        link.unlink()
    (workspace / "plans" / "history_archive").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(OSError):  # a linked directory on the way down
        fp.open_no_follow(str(workspace / "plans" / "history_archive" / "h.md"), "w", base=str(workspace))
    assert target.read_text() == "original\n"
    with fp.open_no_follow(str(workspace / "plans" / "history.md"), "a", base=str(workspace)) as f:
        f.write("ok\n")  # positive control
    assert (workspace / "plans" / "history.md").read_text() == "ok\n"


def test_the_plan_logger_uses_the_no_follow_open(tmp_path: Path) -> None:
    """The real writer, not only the helper: a linked history.md is left untouched by a roll."""
    from maxim.planning.plan_logger import PlanLogger

    target = tmp_path / "other.txt"
    target.write_text("".join(f"line {i}\n" for i in range(5000)))
    workspace = tmp_path / fp.WORKSPACE_FOLDER_NAME
    (workspace / "plans").mkdir(parents=True)
    os.symlink(target, workspace / "plans" / "history.md")
    logger_ = PlanLogger.__new__(PlanLogger)
    logger_._workspace_path = str(workspace)
    logger_._maybe_roll(str(workspace / "plans" / "history.md"))
    assert target.read_text().count("\n") == 5000
    assert not (workspace / "plans" / PlanLogger.ARCHIVE_DIR).exists()


def test_a_refused_directory_change_leaves_the_working_directory_where_it_was(
    linked_repo: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from maxim.tools.filesystem import RequestDirectoryChangeTool

    repo, victim = linked_repo
    home = tmp_path / "home_dir"
    home.mkdir()
    monkeypatch.chdir(home)
    fp.reset_effective_cwd()
    before = fp.get_effective_cwd()
    result = RequestDirectoryChangeTool(can_change=True).execute(path=str(repo), reason="test")
    assert not result.success
    assert fp.get_effective_cwd() == before
    assert sorted(p.name for p in victim.iterdir()) == ["id_key"]


def test_the_embodied_startup_guard_re_raises_the_refusal() -> None:
    """media_loop's `warn_unless_refusal` would otherwise log and carry on with no agent."""
    from maxim.utils.logging import warn_unless_refusal

    with pytest.raises(ContainmentRootRefused):
        warn_unless_refusal("agentic start failed", ContainmentRootRefused("x"))


def _plans(tmp_path: Path) -> Path:
    workspace = tmp_path / fp.WORKSPACE_FOLDER_NAME
    (workspace / "plans").mkdir(parents=True)
    return workspace


def test_the_plan_logger_append_never_follows_a_linked_history(tmp_path: Path) -> None:
    """The real writer loop, run in this thread: one queued line, then the stop sentinel."""
    import queue

    from maxim.planning.plan_logger import PlanLogger

    target = tmp_path / "other.txt"
    target.write_text("original\n")
    workspace = _plans(tmp_path)
    os.symlink(target, workspace / "plans" / "history.md")
    plan_logger = PlanLogger.__new__(PlanLogger)
    plan_logger._workspace_path = str(workspace)
    plan_logger._queue = queue.Queue()
    plan_logger._queue.put("[plan] injected\n")
    plan_logger._queue.put(None)
    plan_logger._writer_loop()
    assert target.read_text() == "original\n"


@pytest.mark.parametrize("linked", ["history.md.tmp", "history_archive"])
def test_the_plan_logger_roll_never_writes_through_a_link(tmp_path: Path, linked: str) -> None:
    from maxim.planning.plan_logger import PlanLogger

    victim_file = tmp_path / "other.txt"
    victim_file.write_text("original\n")
    victim_dir = tmp_path / "victim_dir"
    victim_dir.mkdir()
    workspace = _plans(tmp_path)
    history = workspace / "plans" / "history.md"
    history.write_text("".join(f"line {i}\n" for i in range(PlanLogger.MAX_LINES + 50)))
    target = victim_dir if linked == "history_archive" else victim_file
    os.symlink(target, workspace / "plans" / linked)
    plan_logger = PlanLogger.__new__(PlanLogger)
    plan_logger._workspace_path = str(workspace)
    plan_logger._maybe_roll(str(history))
    assert victim_file.read_text() == "original\n"
    assert list(victim_dir.iterdir()) == []


def test_the_plan_dashboard_never_writes_through_a_linked_tmp(tmp_path: Path) -> None:
    """The real writer loop, one final pass (stopping), with a pending render."""
    import threading

    from maxim.planning.plan_dashboard import PlanDashboard

    target = tmp_path / "other.txt"
    target.write_text("original\n")
    workspace = _plans(tmp_path)
    dashboard = PlanDashboard.__new__(PlanDashboard)
    os.symlink(target, workspace / "plans" / (PlanDashboard.FILENAME + ".tmp"))
    dashboard._workspace_path = str(workspace)
    dashboard._lock = threading.Lock()
    dashboard._write_pending = threading.Event()
    dashboard._write_pending.set()
    dashboard._stopping = True
    dashboard._dirty = True
    dashboard._clear_pending = False
    dashboard._plan_id = "p1"
    dashboard._render = lambda: "# injected\n"  # type: ignore[method-assign]
    dashboard._writer_loop()
    assert target.read_text() == "original\n"
    assert not (workspace / "plans" / PlanDashboard.FILENAME).exists()


# ── Review folds (1.3.7 combined review) ─────────────────────────────────────


@pytest.mark.parametrize("suffix", ["/", "/.", "//"])
def test_a_trailing_slash_does_not_hide_a_linked_root(tmp_path: Path, suffix: str) -> None:
    """``os.path.islink`` follows a link when a slash or ``/.`` trails it: ``root/`` must be refused like ``root``."""
    target = tmp_path / "target"
    target.mkdir()
    root = tmp_path / "root"
    os.symlink(target, root)
    with pytest.raises(ContainmentRootRefused):
        fp.refuse_linked_root(str(root) + suffix, what="The containment root")
    fp.refuse_linked_root(str(target) + suffix, what="The containment root")  # a real folder passes


def test_a_dotdot_through_a_link_is_judged_where_the_kernel_lands(tmp_path: Path) -> None:
    """``a/../b`` with ``a`` a link: the kernel resolves ``..`` from the link's target, so a textual normalisation would
    check the wrong ``b``."""
    victim = tmp_path / "victim"
    victim.mkdir()
    (tmp_path / "x" / "y").mkdir(parents=True)
    os.symlink(tmp_path / "x" / "y", tmp_path / "a")
    os.symlink(victim, tmp_path / "x" / "b")
    with pytest.raises(ContainmentRootRefused):
        fp.refuse_linked_root(str(tmp_path / "a" / ".." / "b"), what="The containment root")


@pytest.mark.parametrize("subdir", ["drafts", "notes", "plans", "scratch"])
def test_singularity_refuses_a_linked_workspace_subfolder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subdir: str
) -> None:
    """Singularity creates no scaffold, but the plan writers still use ``plans/``: every mode checks the subfolders."""
    victim = tmp_path / "victim"
    victim.mkdir()
    repo = tmp_path / "repo"
    (repo / fp.WORKSPACE_FOLDER_NAME).mkdir(parents=True)
    os.symlink(victim, repo / fp.WORKSPACE_FOLDER_NAME / subdir)
    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path / "data_home"))
    monkeypatch.chdir(repo)
    fp.reset_effective_cwd()
    try:
        with pytest.raises(ContainmentRootRefused, match="subfolder"):
            _build(operational_mode="singularity")
    finally:
        fp.reset_effective_cwd()
    assert list(victim.iterdir()) == []


def test_the_plan_dashboard_clear_never_removes_through_a_linked_folder(tmp_path: Path) -> None:
    """The clear branch removed ``plans/ACTIVE_PLAN.md`` through a linked ``plans/``, deleting the target's file."""
    import threading

    from maxim.planning.plan_dashboard import PlanDashboard

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / PlanDashboard.FILENAME).write_text("someone else's plan\n")
    workspace = tmp_path / fp.WORKSPACE_FOLDER_NAME
    workspace.mkdir()
    os.symlink(elsewhere, workspace / "plans")

    def _clear(ws: Path) -> None:
        dashboard = PlanDashboard.__new__(PlanDashboard)
        dashboard._workspace_path = str(ws)
        dashboard._lock = threading.Lock()
        dashboard._write_pending = threading.Event()
        dashboard._write_pending.set()
        dashboard._stopping = True
        dashboard._dirty = True
        dashboard._clear_pending = True
        dashboard._plan_id = None
        dashboard._writer_loop()

    _clear(workspace)
    assert (elsewhere / PlanDashboard.FILENAME).read_text() == "someone else's plan\n"
    real = _plans(tmp_path / "real")
    (real / "plans" / PlanDashboard.FILENAME).write_text("done\n")
    _clear(real)
    assert not (real / "plans" / PlanDashboard.FILENAME).exists()  # positive control: a real one is cleared


def test_topic_prefetch_skips_a_link_into_what_the_scan_skips(tmp_path: Path) -> None:
    """As ``search_code`` does; also when the project itself sits under a hidden directory."""
    from maxim.runtime.prefetch import TopicExtraction, discover_files_by_topic

    project = tmp_path / ".worktrees" / "project"
    for folder in (".git", "node_modules", "docs"):
        (project / folder).mkdir(parents=True)
        (project / folder / "config").write_text("text", encoding="utf-8")
        (project / f"memory_{folder.strip('.')}.md").symlink_to(project / folder / "config")
    (project / ".env").write_text("text", encoding="utf-8")
    (project / "memory_env.md").symlink_to(project / ".env")
    topics = TopicExtraction(["memory"], [], "explain", "simple")
    found = discover_files_by_topic(topics, cwd=str(project), user_text="memory")
    assert [c.rel_path for c in found if c.rel_path.startswith("memory_")] == ["memory_docs.md"]


def test_topic_prefetch_treats_another_windows_drive_as_outside(monkeypatch: pytest.MonkeyPatch) -> None:
    """``commonpath`` raises for two drives; the answer must be "outside", and drive letters compare without case."""
    import ntpath
    from types import SimpleNamespace

    from maxim.runtime import prefetch

    monkeypatch.setattr(prefetch, "os", SimpleNamespace(path=ntpath))
    assert prefetch._resolves_inside("D:\\elsewhere\\notes.md", "C:\\project") is False
    assert prefetch._resolves_inside("c:\\project\\notes.md", "C:\\project") is True
    assert prefetch._resolves_inside("C:\\other\\notes.md", "C:\\project") is False


def test_topic_prefetch_never_reads_through_a_link_out_of_the_project(tmp_path: Path) -> None:
    """Topic discovery reads the best matches into the prompt with no tool's check: a repo link must not carry it out."""
    from maxim.runtime.prefetch import TopicExtraction, discover_files_by_topic, select_files_for_context

    secret = tmp_path / "secret.md"
    secret.write_text("TOP-SECRET")
    repo = tmp_path / "repo"
    repo.mkdir()
    os.symlink(secret, repo / "memory_notes.md")
    (repo / "memory_plan.md").write_text("the project's own plan")
    topics = TopicExtraction(["memory"], [], "explore", "single_file")
    candidates = discover_files_by_topic(topics, cwd=str(repo), user_text="read memory_notes.md and memory_plan.md")
    names = {c.rel_path for c in candidates}
    assert "memory_notes.md" not in names
    assert "memory_plan.md" in names  # positive control
    plan = select_files_for_context(candidates, cwd=str(repo))
    assert "TOP-SECRET" not in "".join([*plan.full_content_files.values(), *plan.summary_files.values()])


def test_a_refused_directory_change_is_a_permission_refusal_and_does_not_move(
    linked_repo: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal carries its kind, and a move whose scaffold cannot be made does not happen."""
    from maxim.tools.base import ToolErrorKind
    from maxim.tools.filesystem import RequestDirectoryChangeTool

    repo, _victim = linked_repo
    result = RequestDirectoryChangeTool(can_change=True).execute(path=str(repo), reason="test")
    assert result.error_kind == ToolErrorKind.PERMISSION_DENIED
    before = fp.get_effective_cwd()
    if os.geteuid() == 0:
        pytest.skip("root ignores the read-only mode below")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)  # the scaffold cannot be created here
    try:
        result = RequestDirectoryChangeTool(can_change=True).execute(path=str(locked), reason="test")
    finally:
        locked.chmod(0o755)
    assert not result.success
    assert fp.get_effective_cwd() == before  # a failed scaffold leaves the working directory where it was


def test_the_no_follow_helpers_refuse_a_path_outside_their_base(tmp_path: Path) -> None:
    """``open_no_follow`` and ``remove_no_follow`` act only under ``base``: ``..`` or another tree is refused."""
    import errno

    workspace = tmp_path / fp.WORKSPACE_FOLDER_NAME
    workspace.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("original\n")
    for path in (str(outside), str(workspace / ".." / "outside.md")):
        with pytest.raises(OSError) as raised:
            fp.open_no_follow(path, "w", base=str(workspace))
        assert raised.value.errno == errno.EINVAL
        with pytest.raises(OSError):
            fp.remove_no_follow(path, base=str(workspace))
    assert outside.read_text() == "original\n"


def test_removing_a_file_that_is_not_there_is_fine(tmp_path: Path) -> None:
    fp.remove_no_follow(str(tmp_path / "plans" / "ACTIVE_PLAN.md"), base=str(tmp_path))


def test_the_hidden_link_check_on_windows_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Another drive, and a directory whose spelling differs in case only."""
    import ntpath
    from types import SimpleNamespace

    monkeypatch.setattr(fp, "os", SimpleNamespace(path=ntpath, sep="\\"))
    leads = fp.link_leads_to_hidden
    assert leads("C:\\p\\a.txt", "D:\\.keys\\k", ["C:\\p"]) is True
    assert leads("C:\\p\\a.txt", "D:\\data\\k", ["C:\\p"]) is False
    assert leads("C:\\Proj\\a", "C:\\proj\\lib\\b", []) is False
    assert leads("C:\\Proj\\a", "C:\\proj\\.git\\b", []) is True
    assert leads("C:\\p\\a", "C:\\p\\NODE_MODULES\\b", ["C:\\p"], skip=frozenset({"node_modules"})) is True
