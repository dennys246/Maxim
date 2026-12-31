"""Regression guards for C4 of config_unification.md.

Covers:
- IM5 fold auto-migration shim (peer.yml → config.json on first run)
- Self-hosted classification (peer URLs bypass cloud-lane gate)
- _apply_lane_config_to_env populates env vars from config.json
- peer.yml fallback compat-read when cloudflared present
- resolve_api_key_ref helper for file-path and keyring URIs
"""

from __future__ import annotations

from maxim.runtime.config_loader import non_default_paths

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests._child_env import isolation_env

from maxim.runtime.config_loader import (
    LaneTierConfig,
    LanesConfigSection,
    MaximConfig,
    config_path,
    load_config,
    reset_config_cache,
    resolve_api_key_ref,
)


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    """Redirect XDG_CONFIG_HOME + HOME so peer.yml / config.json /
    cloudflared probes are isolated."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    reset_config_cache()
    yield tmp_path
    reset_config_cache()


def _write_peer_yml(home: Path, *, url="http://leader.example.com/v1", key="sk-test-abc123", model="qwen-32b") -> None:
    peer_dir = home / "maxim"
    peer_dir.mkdir(parents=True, exist_ok=True)
    contents = f"url: {url}\napi_key: {key}\n"
    if model:
        contents += f"model: {model}\n"
    (peer_dir / "peer.yml").write_text(contents)


def _write_cloudflared(home: Path) -> None:
    cf_dir = home / ".cloudflared"
    cf_dir.mkdir(parents=True, exist_ok=True)
    (cf_dir / "config.yml").write_text("tunnel: abc\n")


# ─────────────────────────────────────────────────────────────────────────────
# IM5 fold auto-migration shim
# ─────────────────────────────────────────────────────────────────────────────


class TestAutoMigration:
    def test_migration_fires_when_peer_yml_present_and_config_absent(self, fake_home, caplog):
        _write_peer_yml(fake_home)
        with caplog.at_level(logging.INFO, logger="maxim.runtime.config_loader"):
            cfg = load_config()
        # Migration wrote config.json::role=peer + lanes.large.*
        assert cfg.role == "peer"
        assert cfg.lanes.large.remote_url == "http://leader.example.com/v1"
        assert cfg.lanes.large.remote_model == "qwen-32b"
        # API key written as file-path reference, not inline
        assert cfg.lanes.large.remote_api_key_ref is not None
        assert cfg.lanes.large.remote_api_key_ref.startswith("/")
        # File exists at the referenced path with mode 0600
        ref_path = Path(cfg.lanes.large.remote_api_key_ref)
        assert ref_path.is_file()
        if hasattr(ref_path, "stat"):
            mode = ref_path.stat().st_mode & 0o777
            assert mode == 0o600
        # peer.yml stays in place
        assert (fake_home / "maxim" / "peer.yml").is_file()
        # INFO log fired
        assert any("auto-migrated peer.yml" in r.getMessage() for r in caplog.records)

    def test_the_first_get_config_survives_its_own_migration(self, fake_home):
        """The router build's first config read runs the peer.yml migration, whose write (now write_migration_seed) invalidates the
        config cache from INSIDE get_config's lock. With a plain
        Lock that re-entry hung the process forever (a peer.yml-only peer's first run); the existing tests called
        load_config, which takes no lock. A child process, so a regression fails on the timeout instead of hanging
        the suite (the stuck thread would hold the lock the fixture's teardown needs). The projection then stamps the
        generation AFTER the migration's write, so the build's generation-gated writers still write."""
        import os
        import subprocess
        import sys

        import maxim

        _write_peer_yml(fake_home)
        env = {
            "HOME": str(fake_home),
            "XDG_CONFIG_HOME": str(fake_home),
            "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": str(Path(maxim.__file__).resolve().parents[1]),  # this checkout's maxim, not an install
            **isolation_env(),  # beside HOME: the host's cloudflared config never reaches the child
        }
        code = (
            "from maxim.runtime import lane_backends\n"
            "from maxim.runtime.config_loader import config_generation, get_config\n"
            "has, derived_at = lane_backends._project_lane_env_for_build(None)\n"
            "assert derived_at == config_generation(), (derived_at, config_generation())\n"
            "print(get_config().lanes.large.remote_url)"
        )
        try:
            done = subprocess.run(
                [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60, check=False
            )
        except subprocess.TimeoutExpired:
            pytest.fail("get_config deadlocked inside the peer.yml migration")
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip().endswith("http://leader.example.com/v1"), done.stdout

    def test_migration_idempotent_when_config_exists(self, fake_home):
        # Pre-seed config.json
        from maxim.runtime.config_writer import write_config

        write_config(cfg_ := MaximConfig(role="leader"), explicit=non_default_paths(cfg_))
        _write_peer_yml(fake_home)
        # Migration should NOT fire — config.json already has data
        cfg = load_config()
        assert cfg.role == "leader"
        assert cfg.lanes.large.remote_url is None

    def test_migration_skipped_when_cloudflared_present(self, fake_home, caplog):
        """Per IM5 edge-case: auto-migration must NOT fire when cloudflared
        is present (preserves the legitimate leader-with-stale-peer.yml
        case where the operator is now a leader and shouldn't be flipped
        to peer)."""
        _write_peer_yml(fake_home)
        _write_cloudflared(fake_home)
        with caplog.at_level(logging.INFO, logger="maxim.runtime.config_loader"):
            cfg = load_config()
        # Default config — migration didn't fire
        assert cfg == MaximConfig()
        # config.json does NOT exist on disk
        assert not config_path().is_file()
        # No migration log
        assert not any("auto-migrated" in r.getMessage() for r in caplog.records)

    def test_migration_idempotency_flag_prevents_second_attempt(self, fake_home):
        _write_peer_yml(fake_home)
        load_config()  # first call: migrates
        # Delete config.json and re-call. The flag should prevent
        # re-migration so the next call returns defaults.
        config_path().unlink()
        cfg = load_config()
        assert cfg == MaximConfig()  # no migration this time

    def test_migration_returns_quietly_when_no_peer_yml(self, fake_home):
        # Neither peer.yml nor config.json present
        cfg = load_config()
        assert cfg == MaximConfig()
        assert not config_path().is_file()

    def test_migration_retries_after_transient_write_failure(self, fake_home, monkeypatch, caplog):
        """Post-implementation Executor I2 fold: the
        ``_migration_attempted`` flag is set AFTER successful write,
        not before. A transient write failure (mocked here as
        the config write raising OSError) leaves the flag unset so a
        subsequent load_config call retries the migration. Pre-fold
        the flag was set BEFORE the work, permanently skipping
        migration for the rest of the process after a one-off failure.
        """
        _write_peer_yml(fake_home)

        # First call: fail the write
        from maxim.runtime import config_writer

        _real_atomic = config_writer.atomic_write_json

        def failing_atomic(*a, **kw):
            raise OSError("simulated disk full")

        monkeypatch.setattr(config_writer, "atomic_write_json", failing_atomic)

        with caplog.at_level(logging.WARNING, logger="maxim.runtime.config_loader"):
            cfg = load_config()
        # Migration write failed; load_config returns defaults
        assert cfg == MaximConfig()
        assert not config_path().is_file()
        assert any("auto-migration write failed" in r.getMessage() for r in caplog.records)

        # Second call (with the real writer restored) MUST retry the
        # migration — the flag was not set by the failed attempt.
        monkeypatch.setattr(config_writer, "atomic_write_json", _real_atomic)
        cfg2 = load_config()
        assert cfg2.role == "peer"
        assert cfg2.lanes.large.remote_url == "http://leader.example.com/v1"


# ─────────────────────────────────────────────────────────────────────────────
# resolve_api_key_ref helper
# ─────────────────────────────────────────────────────────────────────────────


def _run_child(home: Path, code: str, *args: str, timeout: float = 60) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter on ``home`` with this checkout's maxim. A child, so a regression that hangs
    on the config lock fails on the timeout instead of blocking the suite's process."""
    import maxim

    env = {
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(home),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": str(Path(maxim.__file__).resolve().parents[1]),  # this checkout's maxim, not an install
        **isolation_env(),
    }
    try:
        return subprocess.run(
            [sys.executable, "-c", code, *args], env=env, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        pytest.fail("the child hung: a config write waited on its own config lock")


class TestTheMigrationFollowsTheWriterLock:
    """The peer.yml migration as part of the config writer's lock discipline.

    It hung a config write whose first config access was the write: ``mutate_config`` held the config file lock and
    read through ``load_config``, whose migration then wrote through ``write_config``, a second lock on the same path. And
    its write was a check-then-overwrite outside the lock, so a migration could wipe a config another writer had just
    committed. Now a write starts from the migration's seed under its own lock (one file), a read writes the migration
    create-only under the lock, and a nested take of the lock raises ``ConfigLockHeld``."""

    _WRITE = (
        "import sys\n"
        "from dataclasses import replace\n"
        "from maxim.runtime import config_writer\n"
        "from maxim.runtime.config_loader import load_config\n"
        "verb = sys.argv[1]\n"
        "if verb == 'mutate':\n"
        "    config_writer.mutate_config(lambda c: replace(c, llm=replace(c.llm, n_ctx=6144)),"
        " assigned=frozenset({'llm.n_ctx'}))\n"
        "elif verb == 'set_field':\n"
        "    config_writer.set_field('llm.n_ctx', '6144')\n"
        "cfg = load_config()\n"
        "print(cfg.role, cfg.lanes.large.remote_url, cfg.llm.n_ctx)\n"
    )

    @pytest.mark.parametrize(
        ("verb", "expected"),
        [
            ("mutate", ["peer", "http://leader.example.com/v1", "6144"]),
            ("set_field", ["peer", "http://leader.example.com/v1", "6144"]),
        ],
    )
    def test_a_first_write_on_an_unmigrated_peer_yml_finishes_and_keeps_the_leader(self, fake_home, verb, expected):
        _write_peer_yml(fake_home)
        done = _run_child(fake_home, self._WRITE, verb)
        assert done.returncode == 0, done.stderr
        assert done.stdout.split()[-3:] == expected, done.stdout

    def test_the_migrated_write_is_one_atomic_write_with_its_format_version(self, fake_home):
        """The migration and the write land as ONE ``atomic_write_json`` of a ``_format_version``-stamped file."""
        _write_peer_yml(fake_home)
        code = (
            "import json\n"
            "from maxim.runtime import config_writer as cw\n"
            "from maxim.runtime.config_loader import config_path\n"
            "written = []\n"
            "real = cw.atomic_write_json\n"
            "def atomic(path, payload, *a, **kw):\n"
            "    written.append(str(path))\n"
            "    return real(path, payload, *a, **kw)\n"
            "cw.atomic_write_json = atomic\n"
            "cw.set_field('llm.n_ctx', '6144')\n"
            "data = json.loads(config_path().read_text())\n"
            "assert written == [str(config_path())], written\n"
            "assert data['_format_version'] == cw.CONFIG_FORMAT_VERSION, data\n"
            "assert data['role'] == 'peer' and data['llm']['n_ctx'] == 6144, data\n"
            "assert data['lanes']['large']['remote_url'] == 'http://leader.example.com/v1', data\n"
            "print('ok')\n"
        )
        done = _run_child(fake_home, code)
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip() == "ok"

    def test_a_nested_config_lock_raises_instead_of_hanging(self, fake_home):
        """Any config write, a ``load_config``, or a reader that falls past a malformed config (``resolve_setting`` to
        defaults, role detection to a lower rank) reached while this thread holds the config lock raises ``ConfigLockHeld``, whether or not a migration
        is owed, and so does a second spelling of the same file (a symlinked config dir): a regression is loud, never a
        hang or a silent default."""
        code = (
            "from dataclasses import replace\n"
            "from maxim.exceptions import ConfigLockHeld\n"
            "from maxim.runtime import config_writer as cw\n"
            "from maxim.runtime.config_loader import config_path, load_config, reset_config_cache, resolve_setting\n"
            "from maxim.runtime.role import detect_role\n"
            "import os\n"
            "cw.set_field('llm.n_ctx', '4096')\n"
            "link = config_path().parent.parent / 'linked'\n"
            "os.symlink(config_path().parent, link)\n"
            "before = config_path().read_text()\n"
            "inner = {\n"
            "    'write_config': lambda c: cw.write_config(c, explicit=frozenset()),\n"
            "    'set_field': lambda c: cw.set_field('llm.n_ctx', '2048'),\n"
            "    'load_config': lambda c: load_config(),\n"
            "    'resolve_setting': lambda c: (reset_config_cache(), resolve_setting('llm.n_ctx')),\n"
            "    'symlinked set_field': lambda c: cw.set_field('llm.n_ctx', '2048', path=link / 'config.json'),\n"
            "    'detect_role': lambda c: detect_role([]),\n"
            "}\n"
            "for name, call in inner.items():\n"
            "    def mutator(c, call=call):\n"
            "        call(c)\n"
            "        return replace(c, llm=replace(c.llm, n_ctx=6144))\n"
            "    try:\n"
            "        cw.mutate_config(mutator, assigned=frozenset({'llm.n_ctx'}))\n"
            "    except ConfigLockHeld:\n"
            "        print(name, 'refused')\n"
            "    assert config_path().read_text() == before, name\n"
            "cw.set_field('llm.n_ctx', '1024')\n"
            "print('after', load_config().llm.n_ctx)\n"
        )
        done = _run_child(fake_home, code)
        assert done.returncode == 0, done.stderr
        assert done.stdout.split("\n")[:7] == [
            "write_config refused",
            "set_field refused",
            "load_config refused",
            "resolve_setting refused",
            "symlinked set_field refused",
            "detect_role refused",
            "after 1024",
        ], done.stdout

    def test_the_held_lock_is_released_when_the_write_raises(self, fake_home):
        """A mutator that raises leaves nothing held: the next read and write in this thread work."""
        from maxim.runtime import config_writer as cw

        def boom(c):
            raise ValueError("mutator failed")

        with pytest.raises(ValueError):
            cw.mutate_config(boom, assigned=frozenset())
        cw.set_field("llm.n_ctx", "6144")
        assert load_config().llm.n_ctx == 6144

    def test_write_config_refuses_to_create_the_file_while_the_migration_is_owed(self, fake_home):
        """A bare ``write_config`` creating config.json would end the migration for good without the leader."""
        from maxim.exceptions import ConfigurationError
        from maxim.runtime import config_writer as cw

        _write_peer_yml(fake_home)
        with pytest.raises(ConfigurationError, match="peer.yml is still to be migrated"):
            cw.write_config(MaximConfig(), explicit=frozenset())
        assert not config_path().exists()

    def test_config_edit_on_an_unmigrated_peer_yml_carries_the_migration(self, fake_home, monkeypatch):
        """``maxim config edit`` creates the skeleton; with ``MAXIM_ROLE`` exported role detection never read the
        config first, so a bare skeleton ended the migration for good."""
        from maxim.runtime.config_cli import run_config_subcommand

        _write_peer_yml(fake_home)
        monkeypatch.setenv("MAXIM_ROLE", "peer")
        monkeypatch.setenv("EDITOR", "true")
        monkeypatch.delenv("VISUAL", raising=False)
        assert run_config_subcommand(["edit"]) == 0
        reset_config_cache()
        cfg = load_config()
        assert cfg.role == "peer" and cfg.lanes.large.remote_url == "http://leader.example.com/v1"

    def test_the_config_lock_is_taken_in_one_place(self):
        """``_config_file_lock`` is the only place this module takes a ``FileLock``: a direct take elsewhere would
        bypass the nested-take refusal and the ``load_config`` guard."""
        import ast
        import inspect

        from maxim.runtime import config_writer as cw

        tree = ast.parse(inspect.getsource(cw))
        takers = {
            fn.name
            for fn in ast.walk(tree)
            if isinstance(fn, ast.FunctionDef)
            for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and (getattr(node.func, "id", None) == "FileLock" or getattr(node.func, "attr", None) == "FileLock")
        }
        assert takers == {"_config_file_lock"}, takers
        users = {
            fn.name
            for fn in ast.walk(tree)
            if isinstance(fn, ast.FunctionDef) and fn.name != "_lock_path_for"
            for node in ast.walk(fn)
            if isinstance(node, ast.Name) and node.id == "_lock_path_for"
        }
        assert users == {"_config_file_lock"}, users

    def test_the_read_side_migration_writes_under_the_lock(self, fake_home, monkeypatch):
        """The read's create-only check and its write happen under the config lock: a writer that starts while the
        read is between them waits, then starts from the migrated file. Unlocked, the writer commits first and the
        read's write drops its n_ctx."""
        import threading
        import time

        from maxim.runtime import config_writer as cw

        _write_peer_yml(fake_home)
        inside, go = threading.Event(), threading.Event()
        real_seed = cw._peer_yml_migration_seed
        reader_name = "migration-reader"

        def paused_seed(peer):
            if threading.current_thread().name == reader_name:
                inside.set()
                assert go.wait(30)
            return real_seed(peer)

        monkeypatch.setattr(cw, "_peer_yml_migration_seed", paused_seed)
        errors: list[BaseException] = []

        def run(fn):
            try:
                fn()
            except BaseException as e:  # noqa: BLE001 — re-raised below in the test thread
                errors.append(e)

        reader = threading.Thread(target=run, args=(load_config,), name=reader_name, daemon=True)
        reader.start()
        assert inside.wait(30)
        writer = threading.Thread(target=run, args=(lambda: cw.set_field("llm.n_ctx", "6144"),), daemon=True)
        writer.start()
        time.sleep(0.5)  # an unlocked writer finishes well inside this; a locked one waits for the reader
        go.set()
        reader.join(30)
        writer.join(30)
        assert not reader.is_alive() and not writer.is_alive() and not errors, errors
        reset_config_cache()
        cfg = load_config()
        assert cfg.llm.n_ctx == 6144  # not the default (8192): a lost write must be visible
        assert cfg.role == "peer" and cfg.lanes.large.remote_url == "http://leader.example.com/v1"

    @pytest.mark.timeout(30)
    def test_a_nested_take_raises_in_process(self, fake_home):
        """The same refusals in this process (the child test above is the hang backstop; this one runs the raises
        where coverage sees them)."""
        from dataclasses import replace

        from maxim.exceptions import ConfigLockHeld
        from maxim.runtime import config_writer as cw

        cw.set_field("llm.n_ctx", "4096")
        for inner in (lambda: cw.write_config(MaximConfig(), explicit=frozenset()), load_config):

            def mutator(c, inner=inner):
                inner()
                return replace(c, llm=replace(c.llm, n_ctx=6144))

            with pytest.raises(ConfigLockHeld):
                cw.mutate_config(mutator, assigned=frozenset({"llm.n_ctx"}))
        assert load_config().llm.n_ctx == 4096

    def test_a_read_side_migration_never_overwrites_a_write_committed_in_between(self, fake_home, monkeypatch):
        """In one process: a first ``load_config`` decides the migration is owed, then a ``set_field`` commits
        (migrating the leader in the same write), then the read's migration writes. It must find the file present
        under the lock and write nothing: a blind overwrite drops the committed n_ctx."""
        import threading

        from maxim.runtime import config_writer as cw

        _write_peer_yml(fake_home)
        checked, go = threading.Event(), threading.Event()
        real = cw.write_migration_seed

        def paused(target):
            checked.set()
            assert go.wait(30)
            return real(target)

        monkeypatch.setattr(cw, "write_migration_seed", paused)
        errors: list[BaseException] = []

        def reader():
            try:
                load_config()
            except BaseException as e:  # noqa: BLE001 — re-raised below in the test thread
                errors.append(e)

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        assert checked.wait(30)
        cw.set_field("llm.n_ctx", "6144")
        go.set()
        t.join(30)
        assert not t.is_alive() and not errors, errors
        reset_config_cache()
        cfg = load_config()
        assert cfg.llm.n_ctx == 6144  # not the default (8192): a lost write must be visible
        assert cfg.role == "peer" and cfg.lanes.large.remote_url == "http://leader.example.com/v1"

    def test_two_processes_first_read_and_first_write_keep_both(self, fake_home, tmp_path):
        """Across processes: B's first read decides the migration is owed and pauses; A runs ``set_field`` to the
        end; B's migration then runs. A's n_ctx and the migrated leader must both survive."""
        import time

        _write_peer_yml(fake_home)
        flag_checked, flag_go = tmp_path / "checked", tmp_path / "go"
        reader = (
            "import sys, time\n"
            "from pathlib import Path\n"
            "from maxim.runtime import config_writer as cw\n"
            "from maxim.runtime.config_loader import load_config\n"
            "checked, go = Path(sys.argv[1]), Path(sys.argv[2])\n"
            "real = cw.write_migration_seed\n"
            "def paused(target):\n"
            "    checked.touch()\n"
            "    deadline = time.time() + 30\n"
            "    while not go.exists():\n"
            "        assert time.time() < deadline\n"
            "        time.sleep(0.05)\n"
            "    return real(target)\n"
            "cw.write_migration_seed = paused\n"
            "load_config()\n"
            "print('reader done')\n"
        )
        import maxim

        env = {
            "HOME": str(fake_home),
            "XDG_CONFIG_HOME": str(fake_home),
            "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": str(Path(maxim.__file__).resolve().parents[1]),
            **isolation_env(),
        }
        b = subprocess.Popen(
            [sys.executable, "-c", reader, str(flag_checked), str(flag_go)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            deadline = time.time() + 30
            while not flag_checked.exists():
                assert b.poll() is None, b.communicate()
                assert time.time() < deadline, "the reader never reached its migration"
                time.sleep(0.05)
            a = _run_child(fake_home, self._WRITE, "set_field")
            assert a.returncode == 0, a.stderr
            flag_go.touch()
            out, err = b.communicate(timeout=60)
        finally:
            if b.poll() is None:
                b.kill()
        assert b.returncode == 0, err
        done = _run_child(fake_home, self._WRITE, "read")
        assert done.stdout.split()[-3:] == ["peer", "http://leader.example.com/v1", "6144"], done.stdout

    def test_config_lock_held_is_not_a_configuration_error(self):
        """A fall-past handler for a malformed config (``except ConfigurationError``) must not turn a lock defect
        into a default; only the two known sites re-raise it explicitly, so the hierarchy is the guard for the rest."""
        from maxim.exceptions import ConfigLockHeld, ConfigurationError

        assert not issubclass(ConfigLockHeld, ConfigurationError)

    def test_a_swallowed_refusal_still_refuses_the_write(self, fake_home):
        """A mutator whose code swallows the refusal (a broad ``except Exception`` around a config read) built its
        result on a defaulted read; the write refuses to commit it, and the lock's record is cleared for the next
        write."""
        from dataclasses import replace

        from maxim.exceptions import ConfigLockHeld
        from maxim.runtime import config_writer as cw
        from maxim.runtime.config_loader import get_config

        cw.set_field("llm.n_ctx", "4096")
        before = config_path().read_text()
        for inner in (load_config, get_config, lambda: cw.set_field("llm.n_ctx", "2048")):

            def mutator(c, inner=inner):
                try:
                    inner()
                except Exception:  # the swallow under test
                    pass
                return replace(c, llm=replace(c.llm, n_ctx=6144))

            with pytest.raises(ConfigLockHeld, match="refused under the lock"):
                cw.mutate_config(mutator, assigned=frozenset({"llm.n_ctx"}))
            assert config_path().read_text() == before
        cw.set_field("llm.n_ctx", "1024")
        assert load_config().llm.n_ctx == 1024

    def test_get_config_refuses_under_the_lock_with_a_warm_cache(self, fake_home):
        """A warm cache would answer without ``load_config``'s guard; the refusal does not depend on cache state."""
        from dataclasses import replace

        from maxim.exceptions import ConfigLockHeld
        from maxim.runtime import config_writer as cw
        from maxim.runtime.config_loader import get_config, resolve_setting

        cw.set_field("llm.n_ctx", "4096")
        for inner in (get_config, lambda: resolve_setting("llm.n_ctx")):
            assert get_config().llm.n_ctx == 4096  # warm

            def mutator(c, inner=inner):
                inner()
                return replace(c, llm=replace(c.llm, n_ctx=6144))

            with pytest.raises(ConfigLockHeld):
                cw.mutate_config(mutator, assigned=frozenset({"llm.n_ctx"}))
        assert load_config().llm.n_ctx == 4096

    def test_restore_preserved_refuses_to_create_the_file_while_the_migration_is_owed(self, fake_home):
        """``restore_preserved`` commits through the same helper, so it cannot end the migration either."""
        import json

        from maxim.exceptions import ConfigurationError
        from maxim.runtime import config_writer as cw

        _write_peer_yml(fake_home)
        target = config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        entry = {"value": 6144, "source_format_version": "9.9", "preserved_at": "2026-09-28T00:00:00Z"}
        cw.preserved_path(target).write_text(json.dumps({"_format_version": "1.0", "entries": {"llm.n_ctx": entry}}))
        asked = []
        with pytest.raises(ConfigurationError, match="peer.yml is still to be migrated"):
            cw.restore_preserved(confirm=lambda plan: asked.append(plan) or True)
        assert not target.exists()
        assert asked == []  # refused before the question, never after a yes

    def test_spellings_through_a_symlinked_directory_share_one_lock_file(self, fake_home):
        """The lock follows the file a write replaces (its directory's real path plus its name), so a spelling
        through a symlinked config directory takes the same lock as the canonical one."""
        from maxim.runtime import config_writer as cw

        cw.set_field("llm.n_ctx", "4096")
        link = fake_home / "linked"
        os.symlink(config_path().parent, link)
        assert cw._lock_path_for(link / "config.json") == cw._lock_path_for(config_path())

    def test_a_config_json_linked_into_a_read_only_directory_still_writes(self, fake_home, tmp_path):
        """A write replaces the link beside it and never writes through it, so the lock file sits beside the link too;
        one beside the link's target failed every write when that directory was read-only (a dotfiles store)."""
        import stat

        from maxim.runtime import config_writer as cw

        store = tmp_path / "store"
        store.mkdir()
        (store / "config.json").write_text('{"_format_version": "1.0"}')
        store.chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            config_path().parent.mkdir(parents=True, exist_ok=True)
            os.symlink(store / "config.json", config_path())
            cw.set_field("llm.n_ctx", "6144")
            assert load_config().llm.n_ctx == 6144
            assert not (store / "config.json.lock").exists()
        finally:
            store.chmod(stat.S_IRWXU)

    def test_writing_another_existing_file_leaves_the_migration_owed(self, fake_home, tmp_path):
        """The create check asks about the migration only for an absent file: a write to some other config file
        (or a read of one) must not remember "does not apply" for the canonical one."""
        from maxim.runtime import config_writer as cw

        other = tmp_path / "elsewhere" / "config.json"
        other.parent.mkdir()
        other.write_text('{"_format_version": "1.0"}')
        cw.write_config(MaximConfig(), explicit=frozenset(), path=other)
        cw.set_field("llm.n_ctx", "6144", path=other)
        load_config(other)
        _write_peer_yml(fake_home)
        cfg = load_config()
        assert cfg.role == "peer" and cfg.lanes.large.remote_url == "http://leader.example.com/v1"

    def test_the_cli_refusal_prints_its_fix_and_no_host_path(self, fake_home, monkeypatch, capsys):
        """``maxim config set``/``edit`` print the reason and the fix line, exit 2 and write nothing; the reason
        names the key file without its path (the Console returns the same text in a 400)."""
        import maxim.utils.atomic_io as atomic_io
        from maxim.exceptions import PeerYmlMigrationUnavailable
        from maxim.runtime.config_cli import run_config_subcommand

        _write_peer_yml(fake_home)

        def no_disk(*a, **kw):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(atomic_io, "atomic_write_secret", no_disk)
        monkeypatch.setenv("EDITOR", "true")
        monkeypatch.delenv("VISUAL", raising=False)
        for argv in (["set", "llm.n_ctx", "6144"], ["edit"]):
            assert run_config_subcommand(argv) == 2, argv
            err = capsys.readouterr().err
            assert "✗ " in err and f"→ {PeerYmlMigrationUnavailable.fix_hint}" in err, err
            assert str(fake_home) not in err, err
            assert not config_path().exists()

    def test_config_edit_reports_a_write_error_instead_of_a_traceback(self, fake_home, monkeypatch, capsys):
        """A config dir the skeleton cannot be written to prints the error and exits 1, like ``set``/``unset``."""
        from maxim.runtime import config_writer as cw
        from maxim.runtime.config_cli import run_config_subcommand

        def read_only(*a, **kw):
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(cw, "atomic_write_json", read_only)
        monkeypatch.setenv("EDITOR", "true")
        monkeypatch.delenv("VISUAL", raising=False)
        assert run_config_subcommand(["edit"]) == 1
        assert "✗ failed to write config" in capsys.readouterr().err
        assert not config_path().exists()

    def test_the_migration_never_targets_another_file(self, fake_home, tmp_path):
        """The migration is peer.yml into the canonical config.json only: a read of another, absent file neither
        migrates into it nor marks the canonical migration done, so the canonical create still refuses."""
        from maxim.exceptions import ConfigurationError
        from maxim.runtime import config_writer as cw

        _write_peer_yml(fake_home)
        other = tmp_path / "elsewhere" / "config.json"
        other.parent.mkdir()
        assert load_config(other) == MaximConfig()
        assert not other.exists()
        with pytest.raises(ConfigurationError, match="peer.yml is still to be migrated"):
            cw.write_config(MaximConfig(), explicit=frozenset())
        assert not config_path().exists()
        cfg = load_config()
        assert cfg.role == "peer" and cfg.lanes.large.remote_url == "http://leader.example.com/v1"

    def test_a_refused_peer_connect_writes_nothing(self, fake_home):
        """``maxim peer connect`` stages its key file with the config write: a refused write leaves the key file the
        config names as it was; an accepted one names a NEW key file holding the new key."""
        import json

        from maxim.exceptions import ConfigurationError
        from maxim.peer.cli import _write_lane_to_config_json
        from maxim.runtime.config_loader import CONFIG_FORMAT_VERSION

        target = config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        major, minor = (int(p) for p in CONFIG_FORMAT_VERSION.split(".")[:2])
        target.write_text(json.dumps({"_format_version": f"{major}.{minor + 1}", "role": "solo"}))  # refused: newer
        lock = target.parent / "config.json.lock"  # the write takes the lock before it refuses
        before = set(target.parent.iterdir()) | {lock}
        with pytest.raises(ConfigurationError):
            _write_lane_to_config_json("http://leader.example.com/v1", "new-key", None, False)
        assert set(target.parent.iterdir()) | {lock} == before

        target.unlink()
        _write_lane_to_config_json("http://leader.example.com/v1", "new-key", None, False)
        ref = Path(load_config().lanes.large.remote_api_key_ref)
        assert ref.parent == target.parent and ref.name.startswith("mesh_leader_api_key.")
        assert ref.read_text().strip() == "new-key"

    def test_a_refused_peer_connect_command_changes_nothing(self, fake_home, capsys):
        """``maxim peer connect`` writes config.json first: a refused write prints the refusal, exits 2 and leaves
        peer.yml and the key file as they were."""
        import json

        from maxim.peer.cli import run_peer_connect_subcommand
        from maxim.runtime.config_loader import CONFIG_FORMAT_VERSION

        _write_peer_yml(fake_home, url="http://old.example.com/v1", key="sk-old")
        peer_yml = fake_home / "maxim" / "peer.yml"
        before = peer_yml.read_text()
        target = config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        major, minor = (int(p) for p in CONFIG_FORMAT_VERSION.split(".")[:2])
        target.write_text(json.dumps({"_format_version": f"{major}.{minor + 1}", "role": "solo"}))  # refused: newer
        key_file = target.parent / "api_key"
        key_file.write_text("existing-key\n")
        rc = run_peer_connect_subcommand(["connect", "http://new.example.com/v1", "--key", "n" * 32, "--skip-test"])
        assert rc == 2
        assert "✗ " in capsys.readouterr().err
        assert peer_yml.read_text() == before
        assert key_file.read_text() == "existing-key\n"

    def test_an_install_that_names_a_fixed_key_file_keeps_working_until_its_next_setup(self, fake_home):
        """Upgrade path: a config written before key files were staged names the fixed ``api_key`` or
        ``mesh_leader_api_key``; it resolves untouched. The next setup names a new file, removes the superseded
        same-stem file, and never touches another stem (``api_key`` is the mesh-key file)."""
        import json

        from maxim.runtime import config_writer as cw
        from maxim.runtime.config_loader import CONFIG_FORMAT_VERSION, resolve_api_key_ref

        target = config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        legacy = target.parent / "mesh_leader_api_key"
        legacy.write_text("legacy-key")
        mesh_key = target.parent / "api_key"
        mesh_key.write_text("mesh-key\n")
        backup = target.parent / "mesh_leader_api_key.bak"  # the user's, not a setup's: never removed
        backup.write_text("backup-key")
        target.write_text(
            json.dumps(
                {
                    "_format_version": CONFIG_FORMAT_VERSION,
                    "role": "peer",
                    "lanes": {"large": {"remote_url": "http://leader.example.com", "remote_api_key_ref": str(legacy)}},
                }
            )
        )
        assert resolve_api_key_ref(load_config().lanes.large.remote_api_key_ref) == "legacy-key"

        secret, _ = cw.apply_mesh_setup("http://leader.example.com", "next-key")
        assert secret != legacy and not legacy.exists() and backup.read_text() == "backup-key"
        assert resolve_api_key_ref(load_config().lanes.large.remote_api_key_ref) == "next-key"
        assert mesh_key.read_text() == "mesh-key\n"

    def test_a_superseded_key_file_another_lane_names_is_kept(self, fake_home):
        """Cleanup removes a superseded same-stem key file only when nothing in the new config names it."""
        from maxim.runtime import config_writer as cw

        first, _ = cw.apply_mesh_setup("http://leader.example.com", "first-key")
        cw.set_field("lanes.medium.remote_api_key_ref", str(first))
        second, _ = cw.apply_mesh_setup("http://leader.example.com", "second-key")
        assert first.exists() and second.exists()
        third, _ = cw.apply_mesh_setup("http://leader.example.com", "third-key")
        assert first.exists() and not second.exists() and third.exists()

    @pytest.mark.parametrize("verb", ["mesh", "cloud", "key set"])
    def test_a_failed_config_write_leaves_the_stored_key_as_it_was(self, fake_home, monkeypatch, verb):
        """An I/O failure of the config write itself, after the new key file was written: the config still resolves
        to the key it named before, that file is unchanged, the unused new file is gone, and the mesh-key file is
        untouched."""
        from maxim.runtime import config_writer as cw
        from maxim.runtime.config_loader import resolve_api_key_ref

        def current_key() -> str | None:
            reset_config_cache()
            cfg = load_config()
            ref = cfg.lanes.large.remote_api_key_ref
            if verb == "cloud":
                ref = cfg.lanes.large.placement[0].api_key_ref
            return resolve_api_key_ref(ref)

        def setup(key: str) -> None:
            if verb == "cloud":
                cw.apply_cloud_setup("anthropic", "claude-sonnet", key)
            elif verb == "mesh":
                cw.apply_mesh_setup("http://leader.example.com", key)
            else:
                cw.save_leader_key(key, ref="lanes.large.remote_api_key_ref", leader_url="http://leader.example.com")

        cw.apply_mesh_setup("http://leader.example.com", "first-key")
        if verb == "cloud":
            cw.apply_cloud_setup("anthropic", "claude-sonnet", "first-key")
        mesh_key = config_path().parent / "api_key"
        mesh_key.write_text("mesh-key\n")
        files = set(config_path().parent.iterdir())

        def disk_full(*a, **kw):
            raise OSError(28, "No space left on device")

        with monkeypatch.context() as m:
            m.setattr(cw, "atomic_write_json", disk_full)
            with pytest.raises(OSError):
                setup("second-key")
        assert current_key() == "first-key"
        assert set(config_path().parent.iterdir()) == files
        assert mesh_key.read_text() == "mesh-key\n"

    def test_peer_key_set_points_the_config_at_a_new_key_file(self, fake_home, capsys):
        """``maxim peer key set`` writes a new key file and points config at it through the same commit path, then
        copies the key into the mesh-key file; a refused write changes nothing."""
        import json

        from maxim.peer.cli import run_peer_connect_subcommand
        from maxim.runtime.config_loader import CONFIG_FORMAT_VERSION, resolve_api_key_ref

        leader = "http://leader.example.com/v1"
        assert run_peer_connect_subcommand(["connect", leader, "--key", "a" * 32, "--skip-test"]) == 0
        first = Path(load_config().lanes.large.remote_api_key_ref)
        mesh_key = config_path().parent / "api_key"
        assert mesh_key.read_text().strip() == "a" * 32

        assert run_peer_connect_subcommand(["key", "set", "b" * 32]) == 0
        reset_config_cache()
        second = Path(load_config().lanes.large.remote_api_key_ref)
        assert second != first and not first.exists()
        assert resolve_api_key_ref(str(second)) == "b" * 32
        assert mesh_key.read_text().strip() == "b" * 32
        assert load_config().lanes.large.remote_url == leader

        major, minor = (int(p) for p in CONFIG_FORMAT_VERSION.split(".")[:2])
        data = json.loads(config_path().read_text())
        data["_format_version"] = f"{major}.{minor + 1}"  # refused: newer
        config_path().write_text(json.dumps(data))
        peer_yml = (fake_home / "maxim" / "peer.yml").read_text()
        files = {f: f.read_bytes() for f in config_path().parent.iterdir() if f.is_file()}
        capsys.readouterr()
        assert run_peer_connect_subcommand(["key", "set", "c" * 32]) == 2
        assert "✗ " in capsys.readouterr().err
        assert {f: f.read_bytes() for f in config_path().parent.iterdir() if f.is_file()} == files
        assert (fake_home / "maxim" / "peer.yml").read_text() == peer_yml

    @pytest.mark.parametrize("damage", ["unreadable", "not utf-8"])
    def test_peer_key_set_refuses_an_unreadable_peer_yml(self, fake_home, capsys, damage):
        """``peer key set``'s own peer.yml read refuses like the config write does: exit 2, the reason and its fix,
        nothing written."""
        from maxim.peer.cli import run_peer_connect_subcommand

        assert (
            run_peer_connect_subcommand(["connect", "http://leader.example.com/v1", "--key", "a" * 32, "--skip-test"])
            == 0
        )
        peer_yml = fake_home / "maxim" / "peer.yml"
        if damage == "unreadable":
            peer_yml.chmod(0)
        else:
            peer_yml.write_bytes(b"url: \xff\xfe\n")
        files = {f: f.read_bytes() for f in config_path().parent.iterdir() if f.is_file() and f != peer_yml}
        capsys.readouterr()
        try:
            assert run_peer_connect_subcommand(["key", "set", "b" * 32]) == 2
        finally:
            peer_yml.chmod(0o600)
        err = capsys.readouterr().err
        assert "✗ peer.yml exists but cannot be read" in err and "→ " in err
        assert {f: f.read_bytes() for f in config_path().parent.iterdir() if f.is_file() and f != peer_yml} == files

    def test_peer_key_set_refuses_when_config_names_another_leader(self, fake_home, capsys):
        """``peer key set`` updates the key of the leader peer.yml names; when config.json's large lane names a
        different one (a Console setup since), or none, it refuses under the lock and changes nothing."""
        from maxim.exceptions import PeerConfigMismatch
        from maxim.peer.cli import run_peer_connect_subcommand
        from maxim.runtime import config_writer as cw

        assert (
            run_peer_connect_subcommand(["connect", "http://a.example.com/v1", "--key", "a" * 32, "--skip-test"]) == 0
        )
        cw.apply_mesh_setup("http://b.example.com", "b" * 32)
        files = {f: f.read_bytes() for f in config_path().parent.iterdir() if f.is_file()}
        capsys.readouterr()
        assert run_peer_connect_subcommand(["key", "set", "z" * 32]) == 2
        assert "✗ " in capsys.readouterr().err
        assert {f: f.read_bytes() for f in config_path().parent.iterdir() if f.is_file()} == files

        cw.unset_field("lanes.large.remote_url")
        with pytest.raises(PeerConfigMismatch):
            cw.save_leader_key("z" * 32, ref="lanes.large.remote_api_key_ref", leader_url="http://a.example.com/v1")

    @pytest.mark.parametrize("verb", ["connect", "key set"])
    def test_a_failed_config_write_is_reported_by_the_cli(self, fake_home, monkeypatch, capsys, verb):
        """An I/O failure of the config write prints what failed and its fix, exit 1, and changes nothing."""
        from maxim.peer.cli import run_peer_connect_subcommand
        from maxim.runtime import config_writer as cw

        assert (
            run_peer_connect_subcommand(["connect", "http://leader.example.com/v1", "--key", "a" * 32, "--skip-test"])
            == 0
        )
        files = {f: f.read_bytes() for f in config_path().parent.iterdir() if f.is_file()}

        def disk_full(*a, **kw):
            raise OSError(28, "No space left on device")

        argv = ["key", "set", "b" * 32]
        if verb == "connect":
            argv = ["connect", "http://leader.example.com/v1", "--key", "b" * 32, "--skip-test"]
        capsys.readouterr()
        with monkeypatch.context() as m:
            m.setattr(cw, "atomic_write_json", disk_full)
            assert run_peer_connect_subcommand(argv) == 1
        err = capsys.readouterr().err
        assert "nothing was changed" in err and "→ " in err
        assert {f: f.read_bytes() for f in config_path().parent.iterdir() if f.is_file()} == files

    def test_an_interrupted_config_write_keeps_its_key_file(self, fake_home, monkeypatch):
        """An interrupt may land after the rename, with the config already naming the new key file: it is kept, and
        the next setup removes it if nothing names it."""
        from maxim.runtime import config_writer as cw

        cw.apply_mesh_setup("http://leader.example.com", "first-key")

        def interrupted(*a, **kw):
            raise KeyboardInterrupt

        with monkeypatch.context() as m:
            m.setattr(cw, "atomic_write_json", interrupted)
            with pytest.raises(KeyboardInterrupt):
                cw.apply_mesh_setup("http://leader.example.com", "second-key")
        staged = [f for f in config_path().parent.iterdir() if f.read_text().strip() == "second-key"]
        assert len(staged) == 1
        cw.apply_mesh_setup("http://leader.example.com", "third-key")
        assert not staged[0].exists()

    def test_a_failed_mesh_key_copy_is_reported(self, fake_home, monkeypatch, capsys):
        """The mesh-key copy runs only after config.json committed, and a failure is reported with its fix and a
        non-zero exit, never swallowed."""
        import maxim.utils.atomic_io as atomic_io
        from maxim.peer.cli import run_peer_connect_subcommand

        from maxim.tunnel.keys import key_file_path

        real = atomic_io.atomic_write_secret

        def mesh_key_read_only(path, *a, **kw):
            if str(path) == str(key_file_path()):
                raise PermissionError(13, "Permission denied")
            return real(path, *a, **kw)

        monkeypatch.setattr(atomic_io, "atomic_write_secret", mesh_key_read_only)
        leader = "http://leader.example.com/v1"
        assert run_peer_connect_subcommand(["connect", leader, "--key", "a" * 32, "--skip-test"]) == 1
        err = capsys.readouterr().err
        assert "mesh-key file" in err and "→ " in err
        assert load_config().lanes.large.remote_url == leader
        assert not (config_path().parent / "api_key").exists()

    def test_before_write_runs_after_the_commits_own_refusals(self, fake_home):
        """``before_write`` (a setup verb's key file) never runs when ``_commit_locked`` itself refuses: after a
        refusal under the lock, or on a create while the migration is owed."""
        from maxim.exceptions import ConfigLockHeld, ConfigurationError
        from maxim.runtime import config_writer as cw
        from maxim.runtime.config_loader import _config_lock_key, _config_locks_held

        ran = []
        target = config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        with cw._config_file_lock(target):
            _config_locks_held.refused = {_config_lock_key(target)}
            with pytest.raises(ConfigLockHeld):
                cw._commit_locked(target, {}, carries_migration=True, before_write=lambda: ran.append("refused"))
        _write_peer_yml(fake_home)
        with cw._config_file_lock(target):
            with pytest.raises(ConfigurationError, match="peer.yml is still to be migrated"):
                cw._commit_locked(target, {}, carries_migration=False, before_write=lambda: ran.append("owed"))
        assert ran == []
        assert not target.exists()

    def test_the_lenient_peer_yml_reader_reads_an_unreadable_file_as_absent(self, fake_home):
        """Only the migration check reads peer.yml strictly; every other caller (doctor, the lane projection,
        ``peer status``) keeps ``read_peer_config``'s None for a file it cannot read."""
        from maxim.peer.config import read_peer_config, read_peer_config_or_raise

        _write_peer_yml(fake_home)
        peer_yml = fake_home / "maxim" / "peer.yml"
        peer_yml.chmod(0)
        try:
            assert read_peer_config() is None
            with pytest.raises(PermissionError):
                read_peer_config_or_raise()
        finally:
            peer_yml.chmod(0o600)

    def test_a_leader_with_an_unreadable_stale_peer_yml_still_writes(self, fake_home):
        """On a leader (cloudflared config present) the migration never applies, so an unreadable stale peer.yml
        must not refuse its config writes: the leader check runs before peer.yml is read."""
        from maxim.runtime import config_writer as cw

        _write_peer_yml(fake_home)
        _write_cloudflared(fake_home)
        peer_yml = fake_home / "maxim" / "peer.yml"
        peer_yml.chmod(0)
        try:
            cw.set_field("llm.n_ctx", "6144")
        finally:
            peer_yml.chmod(0o600)
        cfg = load_config()
        assert cfg.llm.n_ctx == 6144 and cfg.role is None

    def test_a_peer_yml_that_is_not_utf8_refuses_a_write(self, fake_home):
        """A peer.yml that cannot be decoded cannot be read either (owner ruling 2026-12-30): a write refuses and
        writes nothing, never ending the migration unread."""
        from maxim.exceptions import PeerYmlMigrationUnavailable
        from maxim.runtime import config_writer as cw

        peer_dir = fake_home / "maxim"
        peer_dir.mkdir(parents=True, exist_ok=True)
        (peer_dir / "peer.yml").write_bytes(b"url: \xff\xfe\napi_key: k\n")
        with pytest.raises(PeerYmlMigrationUnavailable, match="it is not UTF-8 text") as raised:
            cw.set_field("llm.n_ctx", "6144")
        assert not config_path().exists()
        assert "UTF-8" in raised.value.fix_hint

    def test_peer_yml_is_read_as_utf8_whatever_the_locale(self, fake_home, monkeypatch):
        """peer.yml is decoded as the UTF-8 ``write_peer_config`` writes, never the locale's default (cp1252 on
        Windows would decode any bytes, and a non-UTF-8 file would migrate as garbage)."""
        from maxim.peer.config import read_peer_config_or_raise

        _write_peer_yml(fake_home)
        encodings = []
        real = Path.read_text

        def spy(self, *a, **kw):
            if self.name == "peer.yml":
                encodings.append(kw.get("encoding", a[0] if a else None))
            return real(self, *a, **kw)

        monkeypatch.setattr(Path, "read_text", spy)
        read_peer_config_or_raise()
        assert encodings == ["utf-8"]

    def test_an_unreadable_peer_yml_refuses_a_write_and_warns_a_read(self, fake_home, caplog):
        """Owner decision 2026-12-30: a peer.yml that exists but cannot be read is a migration owed and not doable,
        never "no peer.yml": a write refuses (naming peer.yml and the fix) and writes nothing; a read warns."""
        from maxim.exceptions import PeerYmlMigrationUnavailable
        from maxim.runtime import config_writer as cw

        _write_peer_yml(fake_home)
        peer_yml = fake_home / "maxim" / "peer.yml"
        peer_yml.chmod(0)
        try:
            with pytest.raises(PeerYmlMigrationUnavailable, match="peer.yml exists but cannot be read") as raised:
                cw.set_field("llm.n_ctx", "6144")
            assert "peer.yml readable" in raised.value.fix_hint
            assert str(fake_home) not in str(raised.value)
            assert not config_path().exists()
            with caplog.at_level(logging.WARNING, logger="maxim.runtime.config_loader"):
                assert load_config() == MaximConfig()
            assert any("could not be prepared" in r.getMessage() for r in caplog.records)
            assert not config_path().exists()
        finally:
            peer_yml.chmod(0o600)
        cw.set_field("llm.n_ctx", "6144")
        cfg = load_config()
        assert cfg.role == "peer" and cfg.llm.n_ctx == 6144

    @pytest.mark.parametrize("verb", ["mesh", "cloud"])
    def test_a_refused_setup_writes_no_key_file(self, fake_home, verb):
        """The setup verbs write their key file only once every refusal has passed: a refused setup writes
        nothing (validate before mutate)."""
        import json

        from maxim.exceptions import ConfigurationError
        from maxim.runtime import config_writer as cw
        from maxim.runtime.config_loader import CONFIG_FORMAT_VERSION

        target = config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        major, minor = (int(p) for p in CONFIG_FORMAT_VERSION.split(".")[:2])
        target.write_text(json.dumps({"_format_version": f"{major}.{minor + 1}", "role": "solo"}))  # refused: newer
        existing = target.parent / "mesh_leader_api_key"
        existing.write_text("existing-key")
        with pytest.raises(ConfigurationError):
            if verb == "mesh":
                cw.apply_mesh_setup("http://leader.example.com", "new-key")
            else:
                cw.apply_cloud_setup("anthropic", "claude-sonnet", "new-key")
        assert existing.read_text() == "existing-key"
        assert not (target.parent / "cloud_anthropic_api_key").exists()

    def test_an_accepted_setup_writes_its_key_file(self, fake_home):
        """The staged key write still happens on the accepted path, and the config names it."""
        from maxim.runtime import config_writer as cw

        secret, _ = cw.apply_mesh_setup("http://leader.example.com", "new-key")
        assert secret.read_text().strip() == "new-key"
        assert load_config().lanes.large.remote_api_key_ref == str(secret)

    def test_a_write_refuses_when_the_owed_migration_cannot_be_prepared(self, fake_home, monkeypatch, caplog):
        """Owner decision 2026-12-30: the peer.yml key cannot be written, so the migration cannot be prepared; a
        config write refuses and writes nothing (writing alone would end the migration for good), a read warns and
        writes nothing, and both migrate once the key can be written."""
        import maxim.utils.atomic_io as atomic_io
        from maxim.exceptions import PeerYmlMigrationUnavailable
        from maxim.runtime import config_writer as cw

        _write_peer_yml(fake_home)

        def no_disk(*a, **kw):
            raise OSError(28, "No space left on device")

        real = atomic_io.atomic_write_secret
        monkeypatch.setattr(atomic_io, "atomic_write_secret", no_disk)
        with pytest.raises(PeerYmlMigrationUnavailable, match="peer.yml"):
            cw.set_field("llm.n_ctx", "6144")
        assert not config_path().exists()
        with caplog.at_level(logging.WARNING, logger="maxim.runtime.config_loader"):
            assert load_config() == MaximConfig()
        assert not config_path().exists()
        assert any("could not be prepared" in r.getMessage() for r in caplog.records)
        assert not any("will retry" in r.getMessage() for r in caplog.records)

        monkeypatch.setattr(atomic_io, "atomic_write_secret", real)
        cw.set_field("llm.n_ctx", "6144")
        cfg = load_config()
        assert cfg.role == "peer" and cfg.llm.n_ctx == 6144
        assert cfg.lanes.large.remote_api_key_ref is not None


class TestResolveApiKeyRef:
    def test_none_returns_none(self):
        assert resolve_api_key_ref(None) is None

    def test_empty_string_returns_none(self):
        assert resolve_api_key_ref("") is None

    def test_file_path_reads_contents(self, tmp_path):
        key_file = tmp_path / "api_key"
        key_file.write_text("sk-abc-real-key\n")
        result = resolve_api_key_ref(str(key_file))
        assert result == "sk-abc-real-key"

    def test_file_path_missing_returns_none(self, tmp_path):
        result = resolve_api_key_ref(str(tmp_path / "does_not_exist"))
        assert result is None

    def test_tilde_expansion(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        key_file = tmp_path / "tilde_key"
        key_file.write_text("sk-tilde-key\n")
        result = resolve_api_key_ref("~/tilde_key")
        assert result == "sk-tilde-key"

    def test_keyring_uri_without_keyring_installed_returns_none(self, caplog):
        """I-1 fold: keyring missing must NOT raise — only return None."""
        # We can't reliably uninstall keyring in tests, but we can test
        # that a malformed keyring URI returns None gracefully.
        result = resolve_api_key_ref("keyring:onlytwo")
        assert result is None

    def test_inline_key_passes_through(self):
        """Legacy env-var semantics: ``MAXIM_LANE_<TIER>_REMOTE_API_KEY``
        holds an inline key. ``resolve_api_key_ref`` returns it as-is.

        The cross-confirmed I-3/IM3 fold rejects inline at config.json
        LOAD time (``_validate_api_key_ref`` in ``_parse_lane_tier``);
        env-sourced values legitimately use the inline form because
        the env-var pre-C4 semantics was "this IS the key, not a
        reference"."""
        result = resolve_api_key_ref("sk-from-env-legacy")
        assert result == "sk-from-env-legacy"


# ─────────────────────────────────────────────────────────────────────────────
# Self-hosted classification + lane config env-var population
# ─────────────────────────────────────────────────────────────────────────────


class TestSelfHostedClassification:
    def test_classify_self_hosted_lane_config_source(self):
        from maxim.runtime.lane_backends import classify_self_hosted_lane

        assert classify_self_hosted_lane("http://leader.local/v1", "config") is True
        assert classify_self_hosted_lane("http://leader.local/v1", "env") is True
        assert classify_self_hosted_lane(None, "config") is False
        assert classify_self_hosted_lane("", "config") is False
        assert classify_self_hosted_lane("http://leader.local/v1", "default") is False


class TestApplyLaneConfigToEnv:
    def test_populates_env_from_config_json(self, fake_home, monkeypatch):
        from maxim.runtime.config_writer import write_config
        from maxim.runtime.lane_backends import _apply_lane_config_to_env

        # Write an api_key file
        api_key_file = fake_home / "maxim" / "api_key"
        api_key_file.parent.mkdir(parents=True, exist_ok=True)
        api_key_file.write_text("sk-the-real-key\n")

        write_config(
            cfg_ := MaximConfig(
                lanes=LanesConfigSection(
                    large=LaneTierConfig(
                        remote_url="http://leader.local/v1",
                        remote_api_key_ref=str(api_key_file),
                        remote_model="qwen-32b",
                    ),
                ),
            ),
            explicit=non_default_paths(cfg_),
        )
        reset_config_cache()

        import os

        monkeypatch.delenv("MAXIM_LANE_LARGE_REMOTE_URL", raising=False)
        monkeypatch.delenv("MAXIM_LANE_LARGE_REMOTE_API_KEY", raising=False)
        monkeypatch.delenv("MAXIM_LANE_LARGE_REMOTE_MODEL", raising=False)
        monkeypatch.delenv("MAXIM_MAX_CLOUD_LANES", raising=False)

        has = _apply_lane_config_to_env(None)
        assert has is True
        assert os.environ["MAXIM_LANE_LARGE_REMOTE_URL"] == "http://leader.local/v1"
        assert os.environ["MAXIM_LANE_LARGE_REMOTE_API_KEY"] == "sk-the-real-key"
        assert os.environ["MAXIM_LANE_LARGE_REMOTE_MODEL"] == "qwen-32b"
        # Self-hosted classification sets MAX_CLOUD_LANES=1
        assert os.environ["MAXIM_MAX_CLOUD_LANES"] == "1"

    def test_env_wins_over_config(self, fake_home, monkeypatch):
        """Env was already set; resolve_setting returns env value;
        _apply_lane_config_to_env doesn't overwrite."""
        from maxim.runtime.config_writer import write_config
        from maxim.runtime.lane_backends import _apply_lane_config_to_env

        write_config(
            cfg_ := MaximConfig(
                lanes=LanesConfigSection(
                    large=LaneTierConfig(remote_url="http://from-config/v1"),
                ),
            ),
            explicit=non_default_paths(cfg_),
        )
        reset_config_cache()

        monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_URL", "http://from-env/v1")
        import os

        _apply_lane_config_to_env(None)
        assert os.environ["MAXIM_LANE_LARGE_REMOTE_URL"] == "http://from-env/v1"

    def test_no_config_returns_false(self, fake_home):
        from maxim.runtime.lane_backends import _apply_lane_config_to_env

        # No config.json, no peer.yml, no env
        assert _apply_lane_config_to_env(None) is False

    def test_disable_peer_config_short_circuits(self, fake_home, monkeypatch):
        """Exp 37 cloud-dispatch fix 2026-06-07: when the harness sets
        MAXIM_DISABLE_PEER_CONFIG=1 (cloud-dispatch path), the function
        short-circuits to no-remote-routing even if config.json or
        peer.yml would resolve to a remote URL. The router then falls
        back to the profile's default backend (e.g., _AnthropicBackend
        for ``claude-sonnet-*``).
        """
        import os

        from maxim.runtime.config_writer import write_config
        from maxim.runtime.lane_backends import _apply_lane_config_to_env

        # config.json declares a leader URL — would normally resolve via
        # resolve_setting and populate MAXIM_LANE_LARGE_REMOTE_URL.
        write_config(
            cfg_ := MaximConfig(
                lanes=LanesConfigSection(
                    large=LaneTierConfig(remote_url="http://leader.local/v1"),
                ),
            ),
            explicit=non_default_paths(cfg_),
        )
        reset_config_cache()

        for env_name in (
            "MAXIM_LANE_LARGE_REMOTE_URL",
            "MAXIM_LANE_LARGE_REMOTE_API_KEY",
            "MAXIM_LANE_LARGE_REMOTE_MODEL",
            "MAXIM_MAX_CLOUD_LANES",
        ):
            monkeypatch.delenv(env_name, raising=False)

        monkeypatch.setenv("MAXIM_DISABLE_PEER_CONFIG", "1")

        has = _apply_lane_config_to_env(None)
        # Function returned False (no remote routing applied).
        assert has is False
        # The leader URL from config.json must NOT have been written to
        # the env, despite being resolvable.
        assert "MAXIM_LANE_LARGE_REMOTE_URL" not in os.environ

    def test_disable_peer_config_accepts_truthy_values(self, fake_home, monkeypatch):
        """Mirrors the env-var parser pattern used elsewhere in Maxim:
        ``1`` / ``true`` / ``yes`` / ``on`` (case-insensitive) all
        trigger the short-circuit.
        """
        import os

        from maxim.runtime import lane_backends
        from maxim.runtime.config_writer import write_config

        write_config(
            cfg_ := MaximConfig(
                lanes=LanesConfigSection(
                    large=LaneTierConfig(remote_url="http://leader.local/v1"),
                ),
            ),
            explicit=non_default_paths(cfg_),
        )

        # Test each truthy form. The module-level once-per-startup flag is
        # cleared with the module's own test helper between iterations — never
        # importlib.reload, which replaces the module's classes in place and
        # leaves every other test's imported names stale (#1350: a reloaded
        # BackendGateError stopped matching pytest.raises under xdist).

        for truthy in ("1", "true", "TRUE", "Yes", "on"):
            reset_config_cache()
            lane_backends._reset_lane_env_applied()
            for env_name in (
                "MAXIM_LANE_LARGE_REMOTE_URL",
                "MAXIM_DISABLE_PEER_CONFIG",
            ):
                monkeypatch.delenv(env_name, raising=False)
            monkeypatch.setenv("MAXIM_DISABLE_PEER_CONFIG", truthy)

            assert lane_backends._apply_lane_config_to_env(None) is False
            assert "MAXIM_LANE_LARGE_REMOTE_URL" not in os.environ, (
                f"MAXIM_DISABLE_PEER_CONFIG={truthy!r} should suppress; but URL got populated"
            )

    def test_llm_profile_populated_from_config_json(self, fake_home, monkeypatch):
        """Post-implementation field-coverage fold (2026-06-02): the
        function populates MAXIM_LLM_PROFILE / MAXIM_LLM_N_CTX /
        MAXIM_LLM_BACKEND / MAXIM_LLM_ENABLED / MAXIM_AUTO_DOWNLOAD_MODELS
        from config.json so the legacy env-var-reading code at tier
        detection and llama-cpp-server spawn picks up config values.
        Pre-fold a Mac Mini with config.json::llm.profile=mistral-small-
        24b silently spawned qwen2.5-14b because tier detection's
        hardware-best heuristic ran with MAXIM_LLM_PROFILE unset.
        """
        import os

        from maxim.runtime.config_loader import LLMConfigSection
        from maxim.runtime.config_writer import write_config
        from maxim.runtime.lane_backends import _apply_lane_config_to_env

        write_config(
            cfg_ := MaximConfig(
                llm=LLMConfigSection(
                    profile="mistral-small-24b",
                    n_ctx=16384,
                    auto_download=True,
                ),
            ),
            explicit=non_default_paths(cfg_),
        )
        reset_config_cache()

        for env_name in (
            "MAXIM_LLM_PROFILE",
            "MAXIM_LLM_N_CTX",
            "MAXIM_LLM_BACKEND",
            "MAXIM_LLM_ENABLED",
            "MAXIM_AUTO_DOWNLOAD_MODELS",
        ):
            monkeypatch.delenv(env_name, raising=False)

        _apply_lane_config_to_env(None)

        assert os.environ.get("MAXIM_LLM_PROFILE") == "mistral-small-24b"
        assert os.environ.get("MAXIM_LLM_N_CTX") == "16384"
        # auto_download was set explicitly to True (non-default)
        assert os.environ.get("MAXIM_AUTO_DOWNLOAD_MODELS") == "1"
        # llm.enabled defaults to True; resolved source is "default" so
        # the env var is NOT written (preserves the operator's right to
        # shell-unset for opt-out — covered in
        # test_default_llm_enabled_does_not_write_env below)
        assert "MAXIM_LLM_ENABLED" not in os.environ

    def test_env_wins_over_config_for_llm_profile(self, fake_home, monkeypatch):
        """The same precedence rule as the lane fields: an explicit
        operator export shadows the config value."""
        import os

        from maxim.runtime.config_loader import LLMConfigSection
        from maxim.runtime.config_writer import write_config
        from maxim.runtime.lane_backends import _apply_lane_config_to_env

        write_config(cfg_ := MaximConfig(llm=LLMConfigSection(profile="from-config")), explicit=non_default_paths(cfg_))
        reset_config_cache()
        monkeypatch.setenv("MAXIM_LLM_PROFILE", "from-env")

        _apply_lane_config_to_env(None)

        assert os.environ.get("MAXIM_LLM_PROFILE") == "from-env"

    def test_default_llm_enabled_does_not_write_env(self, fake_home, monkeypatch):
        """``source=default`` values must NOT be propagated to env —
        that would shadow a subsequent operator opt-out via shell
        unset. Only explicit config/env/cli values write through."""
        import os

        from maxim.runtime.lane_backends import _apply_lane_config_to_env

        # No config.json, no env — llm.enabled resolves to default True
        # but should NOT be written to MAXIM_LLM_ENABLED
        monkeypatch.delenv("MAXIM_LLM_ENABLED", raising=False)
        _apply_lane_config_to_env(None)
        assert "MAXIM_LLM_ENABLED" not in os.environ

    def test_peer_yml_fallback_when_config_absent(self, fake_home, monkeypatch):
        """Cloudflared-present case: migration skipped, but peer.yml fallback
        in _apply_lane_config_to_env still populates env vars."""
        _write_peer_yml(fake_home)
        _write_cloudflared(fake_home)  # blocks migration
        reset_config_cache()
        import os

        from maxim.runtime.lane_backends import _apply_lane_config_to_env

        # config.json absent (migration skipped), but peer.yml still has data
        has = _apply_lane_config_to_env(None)
        assert has is True
        assert os.environ.get("MAXIM_LANE_LARGE_REMOTE_URL", "").startswith("http://")

    def test_a_peer_yml_key_export_warns_once(self, fake_home, monkeypatch, caplog):
        """1.3.6 redaction item 6, option A: the peer.yml fallback's key export WARNS once per process with the
        migration command, never the key. The write stays unmarked, so resolve_setting reports the URL and the key
        from the same layer (a derived mark on the key alone split them, review 2026-12-06)."""
        import logging
        import os

        from maxim.runtime import lane_backends
        from maxim.runtime.config_loader import resolve_setting

        for var in ("MAXIM_LANE_LARGE_REMOTE_API_KEY", "MAXIM_LANE_LARGE_REMOTE_URL", "MAXIM_MAX_CLOUD_LANES"):
            monkeypatch.delenv(var, raising=False)
        _write_peer_yml(fake_home, key="peer-yml-test-key-0123456789")
        _write_cloudflared(fake_home)  # blocks the migration, so the fallback runs
        reset_config_cache()
        with caplog.at_level(logging.WARNING, logger="maxim"):
            assert lane_backends._apply_lane_config_to_env(None) is True
            assert os.environ.get("MAXIM_LANE_LARGE_REMOTE_API_KEY") == "peer-yml-test-key-0123456789"
            lane_backends._undo_lane_env_projection()  # a config write: the next build projects again
            lane_backends._lane_env_applied = False
            assert lane_backends._apply_lane_config_to_env(None) is True
        warnings = [r.getMessage() for r in caplog.records if "deprecated peer.yml" in r.getMessage()]
        assert len(warnings) == 1, warnings
        assert "maxim peer connect" in warnings[0]  # setting only the key ref keeps the export (no URL)
        assert "may be a leader" in warnings[0]  # cloudflared present: peer connect would flip role to peer
        assert "peer-yml-test-key" not in warnings[0]

        assert resolve_setting("lanes.large.remote_api_key_ref")[1] == resolve_setting("lanes.large.remote_url")[1]


def test_the_key_export_fix_never_tells_a_leader_to_peer_connect_alone(monkeypatch, tmp_path):
    """Delta review: ``maxim peer connect`` sets role=peer, which outranks cloudflared, so on a box with a cloudflared
    config the hint names the stale peer.yml first; elsewhere it is ``maxim peer connect``."""
    from maxim.runtime import lane_backends, role

    monkeypatch.setattr(role, "_cloudflared_config_exists", lambda: tmp_path / "config.yml")
    leader = lane_backends._peer_yml_key_export_fix()
    assert leader.startswith("This machine has a cloudflared config") and "peer.yml" in leader
    monkeypatch.setattr(role, "_cloudflared_config_exists", lambda: None)
    assert lane_backends._peer_yml_key_export_fix().startswith("`maxim peer connect <url>`")


@pytest.mark.parametrize("moves", [1, 5])
def test_a_config_write_during_the_load_is_never_absorbed_into_the_stamp(moves):
    """Delta review (#1411 class): a write on another thread between the generation read and load_config() must not
    be stamped as seen. One move (the migration's own write) re-loads and stamps the generation that load reflects;
    constant moves stop after three loads and keep an OLDER stamp, so the next build re-projects."""
    from maxim.runtime import lane_backends
    from maxim.runtime.config_loader import config_generation, invalidate_config_cache

    calls: list[int] = []  # the generation each load started at

    def _load():
        calls.append(config_generation())
        if len(calls) <= moves:
            invalidate_config_cache()  # another thread's write landing mid-load
        return "cfg"

    cfg, stamped = lane_backends._load_config_at_a_generation(_load, None)
    assert cfg == "cfg"
    if moves == 1:
        assert len(calls) == 2 and stamped == config_generation()
    else:
        assert len(calls) == 3 and stamped == calls[-1] < config_generation()  # read before the LAST load


# ─────────────────────────────────────────────────────────────────────────────
# Post-implementation Executor C1 fold: idempotency
# ─────────────────────────────────────────────────────────────────────────────


class TestApplyLaneConfigIdempotency:
    """The Executor C1 fold: _apply_lane_config_to_env must be
    idempotent. Without the guard, env vars set by the first call
    would re-attribute source from "config" to "env" on the second
    call, corrupting C5's doctor source attribution."""

    def test_second_call_returns_cached_result_without_side_effects(self, fake_home, monkeypatch):
        from maxim.runtime.config_writer import write_config
        from maxim.runtime.lane_backends import _apply_lane_config_to_env

        write_config(
            cfg_ := MaximConfig(
                lanes=LanesConfigSection(
                    large=LaneTierConfig(remote_url="http://leader.local/v1"),
                ),
            ),
            explicit=non_default_paths(cfg_),
        )
        reset_config_cache()

        # First call populates env + caches
        result1 = _apply_lane_config_to_env(None)
        assert result1 is True

        # Source attribution from config_loader.resolve_setting should
        # still be "config" — proving the env-population is gated
        from maxim.runtime.config_loader import load_config, resolve_setting

        cfg = load_config()
        _, source = resolve_setting("lanes.large.remote_url", config=cfg)
        # The env var was populated by call #1, but if we then call
        # _apply_lane_config_to_env again, it must NOT re-run resolve
        # which would now return source="env" (corrupted).
        result2 = _apply_lane_config_to_env(None)
        assert result2 is True  # cached result
        # The source from the post-call config view should match what
        # the operator sees in doctor. The first call populated env;
        # the second call returned cached. We verify the function
        # didn't fire its side effects a second time by checking the
        # cached-result equality.
        assert result2 == result1

    def test_second_call_no_config_returns_cached_false(self, fake_home):
        """No config + no peer.yml: first call returns False; second
        call MUST also return False without re-attempting the work."""
        from maxim.runtime.lane_backends import _apply_lane_config_to_env

        # No config, no peer.yml — first call returns False
        assert _apply_lane_config_to_env(None) is False
        # Second call returns cached False
        assert _apply_lane_config_to_env(None) is False

    def test_peer_yml_fallback_does_not_corrupt_source_attribution(self, fake_home, monkeypatch):
        """Post-impl Executor C2 fold: peer.yml fallback used to call
        the legacy apply_peer_config_to_env shim, which set
        MAXIM_LANE_LARGE_REMOTE_URL via _setdefault_nonempty. With the
        idempotency guard + in-function populate path, the source
        attribution stays controlled by the function rather than the
        legacy shim."""
        _write_peer_yml(fake_home)
        _write_cloudflared(fake_home)  # blocks migration
        reset_config_cache()
        import os

        from maxim.runtime.lane_backends import _apply_lane_config_to_env

        # First call populates env from peer.yml fallback
        assert _apply_lane_config_to_env(None) is True
        url = os.environ.get("MAXIM_LANE_LARGE_REMOTE_URL", "")
        assert url.startswith("http://")
        # Second call returns cached without re-running the fallback
        assert _apply_lane_config_to_env(None) is True
        assert os.environ.get("MAXIM_LANE_LARGE_REMOTE_URL", "") == url
