"""#1806 PR 2-i: ``hardware/config.py::write_robots_config``, the one robots.yaml writer (approach note §7, D5).

It edits the raw mapping under a lock, refuses a broken or newer file, never writes a file that will not load,
writes ``_format_version`` and an explicit ``hardware_id:`` on every entry, and backs a hand-written file up once.
"""

from __future__ import annotations

import os
import stat

import pytest
import yaml

from maxim.exceptions import RobotsConfigError
from maxim.hardware.config import ROBOTS_YAML_BAK, RobotsConfig, write_robots_config

HAND_WRITTEN = """# my robots
robots:
  rosie:
    type: reachy_mini
    primary: true
    hardware_id: "1234567890123456"  # all digits: must stay a quoted string
    config:
      host: 192.0.2.10
      media_backend: no_media
    launch:
      mode: exploration
  bob:
    type: reachy_mini
    config: {robot_name: bob}
"""


@pytest.fixture
def data_home(tmp_path, monkeypatch):
    from maxim.utils.paths import _reset_caches

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    _reset_caches()
    yield tmp_path
    _reset_caches()


def _load(home):
    return yaml.safe_load((home / "robots.yaml").read_text())


def test_a_noop_edit_round_trips_every_key_and_marks_the_file_managed(data_home) -> None:
    (data_home / "robots.yaml").write_text(HAND_WRITTEN)
    assert write_robots_config(lambda data: "result") == "result"
    data = _load(data_home)
    assert data["_format_version"] == "1.0"
    rosie, bob = data["robots"]["rosie"], data["robots"]["bob"]
    assert rosie == {
        "type": "reachy_mini",
        "primary": True,
        "hardware_id": "1234567890123456",
        "config": {"host": "192.0.2.10", "media_backend": "no_media"},
        "launch": {"mode": "exploration"},
    }
    assert bob["hardware_id"] == "unpinned"  # a managed file needs the key on every entry (§4.1)
    assert list(data["robots"]) == ["rosie", "bob"]
    loaded = RobotsConfig.from_yaml(data_home / "robots.yaml")  # and it loads as a writer-managed registry
    assert loaded.get("rosie").hardware_id.hardware_id == "1234567890123456"


def test_a_hand_written_file_is_backed_up_once_with_its_comments(data_home) -> None:
    (data_home / "robots.yaml").write_text(HAND_WRITTEN)
    write_robots_config(lambda data: None)
    backup = data_home / ROBOTS_YAML_BAK
    assert backup.read_text() == HAND_WRITTEN
    assert stat.S_IMODE(os.stat(backup).st_mode) == 0o600
    assert "# my robots" not in (data_home / "robots.yaml").read_text()  # comments do not survive a rewrite
    backup.write_text("older backup")
    (data_home / "robots.yaml").write_text(HAND_WRITTEN)  # hand-written again
    write_robots_config(lambda data: None)
    assert backup.read_text() == "older backup"  # never overwritten


def test_no_backup_for_a_new_or_managed_file(data_home) -> None:
    write_robots_config(lambda data: data.setdefault("robots", {}).update({"sim": {"type": "simulated"}}))
    write_robots_config(lambda data: None)
    assert not (data_home / ROBOTS_YAML_BAK).exists()
    assert _load(data_home)["robots"]["sim"] == {"type": "simulated", "hardware_id": "unpinned"}


@pytest.mark.parametrize(
    "text",
    [
        'robots: {}\n_format_version: "9.0"\n',  # newer
        "robots:\n  x:\n    bogus: 1\n",  # unknown key
        "robots: [1, 2]\n",  # not a mapping
        "robots:\n  a: {type: reachy_mini}\n  a: {type: reachy_mini}\n",  # duplicate key
        "robots: {\n",  # parse error
    ],
)
def test_a_broken_or_newer_file_is_never_rewritten(data_home, text) -> None:
    (data_home / "robots.yaml").write_text(text)
    with pytest.raises(RobotsConfigError):
        write_robots_config(lambda data: None)
    assert (data_home / "robots.yaml").read_text() == text
    assert not (data_home / ROBOTS_YAML_BAK).exists()


def test_an_edit_that_would_break_the_file_writes_nothing(data_home) -> None:
    (data_home / "robots.yaml").write_text(HAND_WRITTEN)

    def two_primaries(data):
        data["robots"]["bob"]["primary"] = True

    with pytest.raises(RobotsConfigError, match="would leave it invalid"):
        write_robots_config(two_primaries)
    assert (data_home / "robots.yaml").read_text() == HAND_WRITTEN
    assert not (data_home / ROBOTS_YAML_BAK).exists()


def test_an_edit_that_raises_writes_nothing(data_home) -> None:
    (data_home / "robots.yaml").write_text(HAND_WRITTEN)

    def fail(data):
        data["robots"].clear()
        raise ValueError("no")

    with pytest.raises(ValueError):
        write_robots_config(fail)
    assert (data_home / "robots.yaml").read_text() == HAND_WRITTEN


def test_the_file_mode_is_kept(data_home) -> None:
    target = data_home / "robots.yaml"
    target.write_text(HAND_WRITTEN)
    os.chmod(target, 0o640)
    write_robots_config(lambda data: None)
    assert stat.S_IMODE(os.stat(target).st_mode) == 0o640


def test_a_held_lock_times_out_as_a_typed_error(data_home, monkeypatch) -> None:
    from filelock import FileLock

    import maxim.hardware.config as config

    monkeypatch.setattr(config, "_WRITE_LOCK_TIMEOUT_S", 0.05)
    with FileLock(str(data_home / "robots.yaml") + ".lock"):
        with pytest.raises(RobotsConfigError, match="locked by another writer"):
            write_robots_config(lambda data: None)


def test_a_relative_data_home_is_refused(monkeypatch) -> None:
    from maxim.utils.paths import _reset_caches

    monkeypatch.setenv("MAXIM_DATA_HOME", "relative/dir")
    _reset_caches()
    try:
        with pytest.raises(RobotsConfigError, match="relative"):
            write_robots_config(lambda data: None)
    finally:
        _reset_caches()


# ── review 2-i (Executor) ────────────────────────────────────────────────────────────────────────


def test_a_non_utf8_file_is_a_typed_refusal(data_home) -> None:
    (data_home / "robots.yaml").write_bytes(b"robots:\n  x: {type: \xff}\n")
    with pytest.raises(RobotsConfigError, match="cannot read robot config"):
        write_robots_config(lambda data: None)


def test_an_unwritable_target_is_a_typed_refusal(data_home, monkeypatch) -> None:
    import maxim.utils.atomic_io as atomic_io

    def boom(*_a, **_k):
        raise PermissionError("read-only")

    monkeypatch.setattr(atomic_io, "atomic_write_text", boom)
    with pytest.raises(RobotsConfigError, match="cannot write"):
        write_robots_config(lambda data: None)


def test_a_second_hand_written_file_warns_that_its_comments_are_not_kept(data_home, caplog) -> None:
    (data_home / "robots.yaml").write_text(HAND_WRITTEN)
    write_robots_config(lambda data: None)
    (data_home / "robots.yaml").write_text("# newer comments\n" + HAND_WRITTEN)
    with caplog.at_level("WARNING"):
        write_robots_config(lambda data: None)
    assert "already holds an earlier copy" in caplog.text


def test_yaml_aliases_are_unshared_so_an_edit_reaches_one_entry(data_home) -> None:
    (data_home / "robots.yaml").write_text(
        "robots:\n  a: &shared\n    type: reachy_mini\n    config: {host: 192.0.2.10}\n  b: *shared\n"
    )

    def mark_a(data):
        data["robots"]["a"]["primary"] = True

    write_robots_config(mark_a)
    text = (data_home / "robots.yaml").read_text()
    assert "&" not in text and "*" not in text
    robots = _load(data_home)["robots"]
    assert robots["a"].get("primary") is True and "primary" not in robots["b"]


def test_hardware_id_shaped_strings_are_always_quoted(data_home) -> None:
    (data_home / "robots.yaml").write_text(
        'robots:\n  x:\n    type: reachy_mini\n    hardware_id: "1e10000000000000"\n'
    )
    write_robots_config(lambda data: None)
    assert "hardware_id: '1e10000000000000'" in (data_home / "robots.yaml").read_text()


def test_the_file_header_points_at_the_backup(data_home) -> None:
    write_robots_config(lambda data: None)
    assert (data_home / "robots.yaml").read_text().startswith("# Maxim robot registry")


def test_format_version_comes_first_and_the_header_mentions_a_backup_only_when_one_exists(data_home) -> None:
    write_robots_config(lambda data: None)
    text = (data_home / "robots.yaml").read_text()
    assert "robots.yaml.bak" not in text
    assert [line for line in text.splitlines() if not line.startswith("#")][0].startswith("_format_version")
    (data_home / "robots.yaml").write_text(HAND_WRITTEN)
    write_robots_config(lambda data: None)
    assert "robots.yaml.bak holds the first hand-written version" in (data_home / "robots.yaml").read_text()


def test_a_recursive_alias_is_a_typed_refusal(data_home) -> None:
    text = "robots:\n  x:\n    type: reachy_mini\n    config: &c {me: [*c]}\n"
    (data_home / "robots.yaml").write_text(text)
    with pytest.raises(RobotsConfigError):
        write_robots_config(lambda data: None)
    assert (data_home / "robots.yaml").read_text() == text
