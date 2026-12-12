"""Regression guards for ``maxim.runtime.config_cli`` (C2 of
config_unification.md).

Surface covered:

* ``config get`` (all fields + single field + unknown field)
* ``config set`` (round-trip, unknown field refused, set coercion,
  inline API-key rejection)
* ``config path``
* ``config list`` (text + --json)
* ``config edit`` (skeleton seeded + post-edit validation)
* Verb dispatch + usage banner
* Exit codes match the documented contract (0/1/2)

Tests run the CLI verbs in-process by calling
``run_config_subcommand`` directly. ``capsys`` captures stdout/stderr;
``tmp_path`` + ``XDG_CONFIG_HOME`` redirect the config file location
so tests don't touch the developer's real config.
"""

from __future__ import annotations

from maxim.runtime.config_loader import non_default_paths

import json
import os

import pytest

from maxim.runtime.config_cli import run_config_subcommand
from maxim.runtime.config_loader import (
    SETTABLE_FIELDS,
    ConfigurationError,
    LLMConfigSection,
    MaximConfig,
    is_secret_field,
    config_path,
    load_config,
    reset_config_cache,
)


@pytest.fixture
def isolated_config_dir(tmp_path, monkeypatch):
    """Redirect ``~/.config/maxim`` to a tmp dir for the duration of the test."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    reset_config_cache()
    yield tmp_path
    reset_config_cache()


# ─────────────────────────────────────────────────────────────────────────────
# Dispatch + usage
# ─────────────────────────────────────────────────────────────────────────────


class TestDispatch:
    def test_no_argv_prints_usage_and_exits_2(self, capsys, isolated_config_dir):
        rc = run_config_subcommand([])
        out = capsys.readouterr().out
        assert rc == 2
        assert "Usage: maxim config" in out

    def test_help_flag_prints_usage_and_exits_0(self, capsys, isolated_config_dir):
        rc = run_config_subcommand(["--help"])
        out = capsys.readouterr().out
        assert rc == 0
        assert "Usage: maxim config" in out

    def test_unknown_verb_exits_2(self, capsys, isolated_config_dir):
        rc = run_config_subcommand(["nonsense"])
        err = capsys.readouterr().err
        assert rc == 2
        assert "Unknown config verb" in err


# ─────────────────────────────────────────────────────────────────────────────
# path
# ─────────────────────────────────────────────────────────────────────────────


class TestPath:
    def test_prints_resolved_config_path(self, capsys, isolated_config_dir):
        rc = run_config_subcommand(["path"])
        out = capsys.readouterr().out.strip()
        assert rc == 0
        assert str(config_path()) == out
        assert str(isolated_config_dir) in out


# ─────────────────────────────────────────────────────────────────────────────
# get
# ─────────────────────────────────────────────────────────────────────────────


class TestGet:
    def test_get_no_args_prints_all_fields_with_defaults(self, capsys, isolated_config_dir):
        rc = run_config_subcommand(["get"])
        out = capsys.readouterr().out
        assert rc == 0
        # Every absorbed field path should appear
        assert "llm.profile" in out
        assert "llm.n_ctx" in out
        assert "lanes.large.remote_url" in out
        assert "[source=default]" in out

    def test_get_single_field_default(self, capsys, isolated_config_dir):
        rc = run_config_subcommand(["get", "llm.n_ctx"])
        out = capsys.readouterr().out
        assert rc == 0
        assert "llm.n_ctx:" in out
        assert "8192" in out
        assert "[source=default]" in out

    def test_get_unknown_field_exits_2(self, capsys, isolated_config_dir):
        rc = run_config_subcommand(["get", "llm.does_not_exist"])
        err = capsys.readouterr().err
        assert rc == 2
        assert "Unknown field path" in err

    def test_get_single_field_with_env_set(self, capsys, isolated_config_dir, monkeypatch):
        monkeypatch.setenv("MAXIM_LLM_N_CTX", "16384")
        rc = run_config_subcommand(["get", "llm.n_ctx"])
        out = capsys.readouterr().out
        assert rc == 0
        assert "16384" in out
        assert "[source=env]" in out

    def test_get_single_field_with_config_set(self, capsys, isolated_config_dir):
        # Set up a config.json file
        from maxim.runtime.config_writer import write_config

        write_config(cfg_ := MaximConfig(llm=LLMConfigSection(profile="qwen-32b")), explicit=non_default_paths(cfg_))
        reset_config_cache()
        rc = run_config_subcommand(["get", "llm.profile"])
        out = capsys.readouterr().out
        assert rc == 0
        assert "qwen-32b" in out
        assert "[source=config]" in out


# ─────────────────────────────────────────────────────────────────────────────
# list
# ─────────────────────────────────────────────────────────────────────────────


class TestList:
    def test_list_human_readable(self, capsys, isolated_config_dir):
        rc = run_config_subcommand(["list"])
        out = capsys.readouterr().out
        assert rc == 0
        assert "Resolved config:" in out
        assert "llm.profile" in out
        assert "Sources:" in out

    def test_list_json_output(self, capsys, isolated_config_dir):
        rc = run_config_subcommand(["list", "--json"])
        out = capsys.readouterr().out
        assert rc == 0
        data = json.loads(out)
        assert "config_path" in data
        assert "fields" in data
        assert isinstance(data["fields"], list)
        paths = {f["path"] for f in data["fields"]}
        assert "llm.profile" in paths
        assert "lanes.large.remote_url" in paths


# ─────────────────────────────────────────────────────────────────────────────
# set
# ─────────────────────────────────────────────────────────────────────────────


class TestSet:
    def test_set_round_trip(self, capsys, isolated_config_dir):
        rc = run_config_subcommand(["set", "llm.profile", "qwen-32b"])
        out = capsys.readouterr().out
        assert rc == 0
        assert "set llm.profile" in out

        # Verify persistence by re-reading
        reset_config_cache()
        rc = run_config_subcommand(["get", "llm.profile"])
        out = capsys.readouterr().out
        assert "qwen-32b" in out
        assert "[source=config]" in out

    def test_set_int_field_coerces_string(self, capsys, isolated_config_dir):
        rc = run_config_subcommand(["set", "proxy.max_concurrent", "8"])
        assert rc == 0
        loaded = load_config()
        assert loaded.proxy.max_concurrent == 8
        assert isinstance(loaded.proxy.max_concurrent, int)

    def test_set_bool_field_coerces_string(self, capsys, isolated_config_dir):
        rc = run_config_subcommand(["set", "llm.auto_download", "true"])
        assert rc == 0
        loaded = load_config()
        assert loaded.llm.auto_download is True

    def test_set_unknown_field_exits_2(self, capsys, isolated_config_dir):
        rc = run_config_subcommand(["set", "llm.nonsense", "value"])
        err = capsys.readouterr().err
        assert rc == 2
        assert "Unknown field path" in err

    def test_set_invalid_value_exits_2(self, capsys, isolated_config_dir):
        rc = run_config_subcommand(["set", "llm.n_ctx", "100"])
        err = capsys.readouterr().err
        assert rc == 2
        assert "below minimum" in err

    def test_set_invalid_enum_exits_2(self, capsys, isolated_config_dir):
        rc = run_config_subcommand(["set", "role", "boss"])
        err = capsys.readouterr().err
        assert rc == 2
        assert "expected one of" in err

    def test_set_missing_value_exits_2(self, capsys, isolated_config_dir):
        rc = run_config_subcommand(["set", "llm.profile"])
        err = capsys.readouterr().err
        assert rc == 2
        assert "Usage:" in err

    def test_set_inline_api_key_rejected(self, capsys, isolated_config_dir):
        """Cross-confirmed I-3/IM3 fold reaches the CLI surface."""
        rc = run_config_subcommand(["set", "lanes.large.remote_api_key_ref", "sk-abc123def"])
        err = capsys.readouterr().err
        assert rc == 2
        assert "Inline plaintext" in err

    def test_set_inline_api_key_rejection_never_echoes_the_key(self, capsys, isolated_config_dir):
        """the rejection names the rule, never the key (its message also reaches doctor)."""
        key = "mxk_canary-set-inline-0123456789"
        rc = run_config_subcommand(["set", "lanes.large.remote_api_key_ref", key])
        captured = capsys.readouterr()
        assert rc == 2
        assert key not in captured.err + captured.out

    def test_set_file_path_api_key_ref_accepted(self, capsys, isolated_config_dir):
        rc = run_config_subcommand(
            [
                "set",
                "lanes.large.remote_api_key_ref",
                "~/.config/maxim/api_key",
            ]
        )
        assert rc == 0
        loaded = load_config()
        assert loaded.lanes.large.remote_api_key_ref == "~/.config/maxim/api_key"

    def test_set_clear_via_null(self, capsys, isolated_config_dir):
        # Seed
        run_config_subcommand(["set", "llm.profile", "qwen-32b"])
        capsys.readouterr()
        # Clear
        rc = run_config_subcommand(["set", "llm.profile", "null"])
        out = capsys.readouterr().out
        assert rc == 0
        assert "cleared" in out
        loaded = load_config()
        assert loaded.llm.profile is None

    def test_set_clear_via_dash(self, capsys, isolated_config_dir):
        run_config_subcommand(["set", "llm.profile", "qwen-32b"])
        capsys.readouterr()
        rc = run_config_subcommand(["set", "llm.profile", "-"])
        assert rc == 0
        loaded = load_config()
        assert loaded.llm.profile is None


# ─────────────────────────────────────────────────────────────────────────────
# edit
# ─────────────────────────────────────────────────────────────────────────────


class TestEdit:
    def test_edit_seeds_file_when_missing(self, capsys, isolated_config_dir, monkeypatch):
        # Editor is "true" — exits 0 without modifying anything
        monkeypatch.setenv("EDITOR", "true")
        monkeypatch.delenv("VISUAL", raising=False)
        target = config_path()
        assert not target.is_file()

        rc = run_config_subcommand(["edit"])
        assert rc == 0
        assert target.is_file()
        # Verify the seeded file parses cleanly
        loaded = load_config(target)
        assert loaded == MaximConfig()

    def test_edit_hands_the_editor_child_env_not_a_pth_rewritten_pythonpath(self, isolated_config_dir, monkeypatch):
        """$EDITOR may be a Python tool: it must not get a .pth hook's site-packages-first PYTHONPATH (#1593)."""
        import os

        from maxim.runtime import config_cli
        from maxim.utils.child_env import own_site_dirs

        site_dir = own_site_dirs()[0]
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join([site_dir, "/editor/lib"]))
        monkeypatch.setenv("EDITOR", "true")
        monkeypatch.delenv("VISUAL", raising=False)
        envs: list[dict] = []
        monkeypatch.setattr(config_cli.subprocess, "call", lambda cmd, **kw: envs.append(kw.get("env")) or 0)
        assert run_config_subcommand(["edit"]) == 0
        assert envs and envs[0]["PYTHONPATH"] == "/editor/lib"

    def test_edit_validates_after_save(self, capsys, isolated_config_dir, monkeypatch, tmp_path):
        # Create an editor stub that injects invalid JSON
        editor_script = tmp_path / "bad_editor.sh"
        editor_script.write_text('#!/bin/bash\necho "{not valid json" > "$1"\n')
        editor_script.chmod(0o755)
        monkeypatch.setenv("EDITOR", str(editor_script))
        monkeypatch.delenv("VISUAL", raising=False)

        rc = run_config_subcommand(["edit"])
        err = capsys.readouterr().err
        assert rc == 2
        assert "validation error" in err

    def test_edit_visual_takes_precedence_over_editor(self, capsys, isolated_config_dir, monkeypatch):
        monkeypatch.setenv("VISUAL", "true")
        monkeypatch.setenv("EDITOR", "false")  # would exit non-zero
        rc = run_config_subcommand(["edit"])
        assert rc == 0  # VISUAL=true wins


# ─────────────────────────────────────────────────────────────────────────────
# CI grep allow-list (IM2 fold)
# ─────────────────────────────────────────────────────────────────────────────


class TestWriterAllowList:
    """Sanity check that the canonical writer is the only call site
    of atomic_write_json against config.json. The CI grep in test.yml
    enforces this across the codebase; the test here is a tripwire
    that fires if the writer module itself is accidentally renamed or
    the entry-point pattern drifts."""

    def test_config_writer_module_exists_and_exports_write_config(self):
        from maxim.runtime import config_writer

        assert hasattr(config_writer, "write_config")
        assert hasattr(config_writer, "mutate_config")
        assert hasattr(config_writer, "set_field")

    def test_config_writer_uses_atomic_write_json(self):
        """The writer module must import from maxim.utils.atomic_io —
        bypassing this contract (e.g., raw open() + json.dump()) is a
        regression."""
        import inspect

        from maxim.runtime import config_writer

        source = inspect.getsource(config_writer)
        assert "atomic_write_json" in source
        # No raw write() of config.json
        assert ".write_text(json.dumps" not in source
        assert "open(" not in source or "open(tmp" not in source


# ─────────────────────────────────────────────────────────────────────────────
# an inline key never prints
# ─────────────────────────────────────────────────────────────────────────────


class TestInlineKeyNeverPrints:
    KEY = "mxk_canary-inline-key-0123456789"

    def test_get_and_list_redact_an_inline_env_key(self, capsys, isolated_config_dir, monkeypatch):
        """The legacy env form legitimately holds the key itself (peer.yml's export does too); get, list and
        list --json print it as <redacted>, like doctor's rows."""
        monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_API_KEY", self.KEY)
        for argv in (["get", "lanes.large.remote_api_key_ref"], ["list"], ["list", "--json"]):
            run_config_subcommand(argv)
            out = capsys.readouterr().out
            assert self.KEY not in out, argv
            assert "<redacted>" in out, argv

    def test_get_still_prints_a_reference(self, capsys, isolated_config_dir, monkeypatch):
        key_file = isolated_config_dir / "leader_key"
        key_file.write_text("k", encoding="utf-8")
        monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_API_KEY", str(key_file))
        run_config_subcommand(["get", "lanes.large.remote_api_key_ref"])
        assert str(key_file) in capsys.readouterr().out

    def test_get_never_prints_a_path_whose_file_is_missing(self, capsys, isolated_config_dir, monkeypatch):
        """#1912 A: a key pasted where a path belongs is, to the loader, a missing file; only an existing file prints."""
        monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_API_KEY", "/keys/leader")
        run_config_subcommand(["get", "lanes.large.remote_api_key_ref"])
        out = capsys.readouterr().out
        assert "/keys/leader" not in out and "<redacted>" in out

    def test_an_inline_key_in_config_json_never_reaches_doctors_rows(self, isolated_config_dir):
        """A hand-edited config.json with the key inline fails to load; doctor shows the error in a row, and
        ``GET /api/diagnose`` hands those rows to every caller. The row names the rule, never the key."""

        from maxim.doctor.checks import check_resolved_config

        config_file = isolated_config_dir / "maxim" / "config.json"
        config_file.parent.mkdir(parents=True, exist_ok=True)
        config_file.write_text(
            json.dumps(
                {"_format_version": "1.3", "lanes": {"large": {"remote_api_key_ref": self.KEY}}},
            ),
            encoding="utf-8",
        )
        reset_config_cache()
        rows = check_resolved_config()
        text = " ".join(f"{r.name} {r.message} {r.fix or ''}" for r in rows)
        assert "Inline plaintext" in text, text
        assert self.KEY not in text


# ─────────────────────────────────────────────────────────────────────────────
# key-redaction canary: a planted key reaches no surface, for every secret field
# ─────────────────────────────────────────────────────────────────────────────

_SECRET_FIELDS = sorted(f for f in SETTABLE_FIELDS if is_secret_field(f))
_CANARY = "mxk_CANARY-planted-key-0123456789abcdef"


def _every_surface(field_path: str, capsys, caplog) -> str:
    """Everything a secret field's value could reach: the loader's logs (DEBUG), doctor's rows (what /api/diagnose
    serves), and `maxim config get` / `list` / `list --json` (stdout and stderr)."""
    import logging

    from maxim.doctor.checks import check_resolved_config
    from maxim.runtime.config_loader import resolve_setting

    texts: list[str] = []
    with caplog.at_level(logging.DEBUG):
        reset_config_cache()
        try:
            resolve_setting(field_path)
        except ConfigurationError as e:
            texts.append(str(e))
        texts += [f"{r.name} {r.message} {r.fix or ''}" for r in check_resolved_config()]
        for argv in (["get", field_path], ["list"], ["list", "--json"]):
            try:
                run_config_subcommand(argv)
            except ConfigurationError as e:  # a config.json that cannot load: its message is a surface too
                texts.append(str(e))
            captured = capsys.readouterr()
            texts += [captured.out, captured.err]
    texts += [r.getMessage() for r in caplog.records]
    return "\n".join(texts)


def _write_config(root, tier_section: dict) -> None:
    path = root / "maxim" / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"_format_version": "1.3", "lanes": tier_section}), encoding="utf-8")


@pytest.mark.parametrize("field_path", _SECRET_FIELDS)
@pytest.mark.parametrize(
    "planting",
    [
        "env-inline",
        "env-keyring-shaped",
        "env-path-shaped",
        "env-keyring-uri-shaped",
        "config-inline",
        "config-keyring-shaped",
        "config-path-shaped",
        "config-keyring-uri-shaped",
        "projected-from-key-file",
        "projected-from-peer-yml",
    ],
)
def test_a_planted_key_reaches_no_surface(field_path, planting, isolated_config_dir, monkeypatch, capsys, caplog):
    """Every secret field, every way a key gets there: inline in the env layer (the legacy form, and peer.yml's
    export), `keyring:<key>` (one colon is key material, not a URI), a key starting with `/` or `~` (it looks like a
    missing file, #1912 A), `keyring:<key>:x` (two colons, a key inside, #1912 B), inline in config.json, and a key
    FILE the router build's projection reads into the env (`lane_backends._project_lane_env_for_build`: the self-shadow every
    file-ref host had on <= 1.3.4), and the deprecated peer.yml fallback's export (with its one warning). The canary
    appears on no surface."""
    from maxim.runtime import lane_backends
    from maxim.runtime.config_loader import _FIELD_TO_ENV

    tier = field_path.split(".")[1]
    env_name = _FIELD_TO_ENV[field_path]
    lane_vars = [
        f"MAXIM_LANE_{tier.upper()}_{s}" for s in ("REMOTE_API_KEY", "REMOTE_URL", "REMOTE_MODEL", "TIMEOUT_S")
    ]
    for var in (*lane_vars, "MAXIM_MAX_CLOUD_LANES"):  # monkeypatch undoes what the projection writes
        monkeypatch.setenv(var, "__placeholder__")
        monkeypatch.delenv(var)
    monkeypatch.setattr(lane_backends, "_lane_env_written", dict(lane_backends._lane_env_written))

    if planting == "env-inline":
        monkeypatch.setenv(env_name, _CANARY)
        _write_config(isolated_config_dir, {tier: {"remote_api_key_ref": "/keys/leader"}})
    elif planting == "env-keyring-shaped":
        monkeypatch.setenv(env_name, f"keyring:{_CANARY}")
    elif planting == "env-path-shaped":
        monkeypatch.setenv(env_name, f"/{_CANARY}")
    elif planting == "env-keyring-uri-shaped":
        monkeypatch.setenv(env_name, f"keyring:{_CANARY}:x")
    elif planting == "config-path-shaped":
        _write_config(isolated_config_dir, {tier: {"remote_api_key_ref": f"~{_CANARY}"}})
    elif planting == "config-keyring-uri-shaped":
        _write_config(isolated_config_dir, {tier: {"remote_api_key_ref": f"keyring:maxim:{_CANARY}"}})
    elif planting == "config-inline":
        _write_config(isolated_config_dir, {tier: {"remote_api_key_ref": _CANARY}})
    elif planting == "config-keyring-shaped":
        _write_config(isolated_config_dir, {tier: {"remote_api_key_ref": f"keyring:{_CANARY}"}})
    elif planting == "projected-from-peer-yml":  # the deprecated fallback's export (item 6 option A): large only
        if tier != "large":
            pytest.skip("peer.yml supplies the large tier only")
        (isolated_config_dir / "maxim").mkdir(parents=True, exist_ok=True)
        (isolated_config_dir / "maxim" / "peer.yml").write_text(
            f"url: http://127.0.0.1:9/v1\napi_key: {_CANARY}\n", encoding="utf-8"
        )
        reset_config_cache()
        assert lane_backends._project_peer_yml_fallback(None) is True
        assert os.environ.get(env_name) == _CANARY, "the fallback did not export the key: the canary tests nothing"
    else:
        key_file = isolated_config_dir / "leader_key"
        key_file.write_text(_CANARY + "\n", encoding="utf-8")
        key_file.chmod(0o600)
        _write_config(
            isolated_config_dir,
            {tier: {"remote_url": "http://127.0.0.1:9/v1", "remote_api_key_ref": str(key_file)}},
        )
        reset_config_cache()
        lane_backends._project_lane_env_for_build(None)
        assert os.environ.get(env_name) == _CANARY, "the projection did not load the key: the canary tests nothing"

    surfaces = _every_surface(field_path, capsys, caplog)
    assert _CANARY not in surfaces, f"{planting}: the planted key reached a surface"


def test_the_projected_key_reads_as_config_not_env(isolated_config_dir, monkeypatch):
    """The router build projects the key FILE's contents into ``MAXIM_LANE_<TIER>_REMOTE_API_KEY``. That value is
    config.json's own setting, so resolve_setting keeps reporting the ref with ``source="config"`` (no self-shadow,
    no "inline key from env" doctor row); an operator export of a different value still wins as env."""
    from maxim.doctor import checks
    from maxim.runtime import lane_backends
    from maxim.runtime.config_loader import load_config, resolve_setting

    for var in ("MAXIM_LANE_LARGE_REMOTE_API_KEY", "MAXIM_LANE_LARGE_REMOTE_URL", "MAXIM_MAX_CLOUD_LANES"):
        monkeypatch.setenv(var, "__placeholder__")
        monkeypatch.delenv(var)
    monkeypatch.setattr(lane_backends, "_lane_env_written", dict(lane_backends._lane_env_written))
    key_file = isolated_config_dir / "leader_key"
    key_file.write_text(_CANARY + "\n", encoding="utf-8")
    key_file.chmod(0o600)
    _write_config(
        isolated_config_dir, {"large": {"remote_url": "http://127.0.0.1:9/v1", "remote_api_key_ref": str(key_file)}}
    )
    reset_config_cache()
    lane_backends._project_lane_env_for_build(None)
    assert os.environ.get("MAXIM_LANE_LARGE_REMOTE_API_KEY") == _CANARY, "the projection did not run"

    assert resolve_setting("lanes.large.remote_api_key_ref") == (str(key_file), "config")
    rows = checks._check_lane_api_key_refs_health(load_config())
    assert not any("inline key from env" in r.message for r in rows), [r.message for r in rows]

    # the legacy-migration rows give no "persist"/"unset" advice for it, even with another absorbed var exported
    monkeypatch.setenv("MAXIM_LANE_MEDIUM_REMOTE_MODEL", "m")
    rows = checks._check_legacy_env_migration(load_config())
    assert rows and "MAXIM_LANE_MEDIUM_REMOTE_MODEL" in rows[0].message + (rows[0].fix or "")  # the row ran
    text = "\n".join(f"{r.message}\n{r.fix or ''}" for r in rows)
    assert "MAXIM_LANE_LARGE_REMOTE_API_KEY" not in text and "MAXIM_LANE_LARGE_REMOTE_URL" not in text

    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_API_KEY", "mxk_operator-export-0123456789")
    assert resolve_setting("lanes.large.remote_api_key_ref") == ("mxk_operator-export-0123456789", "env")


def test_the_derived_mark_ends_with_the_projection(isolated_config_dir, monkeypatch):
    """Undoing the projection (a config write) drops the mark too, so an operator who later exports the SAME key reads
    as env, not as a stale derived copy (#1912 executor review)."""
    from maxim.runtime import config_loader, lane_backends
    from maxim.runtime.config_loader import resolve_setting

    for var in ("MAXIM_LANE_LARGE_REMOTE_API_KEY", "MAXIM_LANE_LARGE_REMOTE_URL", "MAXIM_MAX_CLOUD_LANES"):
        monkeypatch.setenv(var, "__placeholder__")
        monkeypatch.delenv(var)
    monkeypatch.setattr(lane_backends, "_lane_env_written", dict(lane_backends._lane_env_written))
    key_file = isolated_config_dir / "leader_key"
    key_file.write_text(_CANARY + "\n", encoding="utf-8")
    _write_config(
        isolated_config_dir, {"large": {"remote_url": "http://127.0.0.1:9/v1", "remote_api_key_ref": str(key_file)}}
    )
    reset_config_cache()
    lane_backends._project_lane_env_for_build(None)
    assert "MAXIM_LANE_LARGE_REMOTE_API_KEY" in config_loader._derived_env

    lane_backends._undo_lane_env_projection()
    assert "MAXIM_LANE_LARGE_REMOTE_API_KEY" not in config_loader._derived_env
    assert "MAXIM_LANE_LARGE_REMOTE_API_KEY" not in os.environ
    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_API_KEY", _CANARY)
    assert resolve_setting("lanes.large.remote_api_key_ref")[1] == "env"


@pytest.mark.parametrize("value", [f"~{_CANARY}", f"/{_CANARY}", f"keyring:{_CANARY}:x", f"keyring:maxim:{_CANARY}"])
def test_config_set_never_echoes_a_misplaced_key(value, isolated_config_dir, capsys):
    """`config set` stores both #1912 shapes (they pass `_validate_api_key_ref`) and used to echo them raw, while
    `get` redacted them (#1912 review)."""
    assert run_config_subcommand(["set", "lanes.large.remote_api_key_ref", value]) == 0
    out = capsys.readouterr()
    assert _CANARY not in out.out + out.err and "<redacted>" in out.out


@pytest.mark.parametrize(
    "field_path", ["x.api_key", "x.remote_api_key_ref", "x.key", "x.signing_key", "x.password", "x.db_credential"]
)
def test_credential_leaves_are_secret_fields(field_path):
    assert is_secret_field(field_path)


@pytest.mark.parametrize(
    "field_path", ["llm.max_response_tokens", "x.keyboard", "x.monkey_count", "lanes.large.remote_url"]
)
def test_other_leaves_are_not(field_path):
    assert not is_secret_field(field_path)


@pytest.mark.parametrize("keyring_installed", [True, False])
@pytest.mark.parametrize("value", [f"keyring:{_CANARY}", f"keyring:{_CANARY}:x", f"/{_CANARY}", f"~{_CANARY}"])
def test_doctor_key_ref_rows_never_echo_a_malformed_keyring_value(
    keyring_installed, value, isolated_config_dir, monkeypatch
):
    """A `keyring:<key>` with one colon is key material, not a reference. Doctor's key-ref health row printed it
    raw when the keyring package was missing (CI has no keyring; a box with it never reached that branch), so the
    canary above failed only on CI. Both branches are FORCED here, a stub module standing in for an installed
    keyring, so either machine checks both. The two #1912 shapes ride along: `keyring:<key>:x`, and a key where a
    path belongs, which the file-missing row printed in its message and its fix."""
    import sys
    import types

    from maxim.doctor import checks
    from maxim.runtime.config_loader import load_config

    if keyring_installed:
        stub = types.ModuleType("keyring")
        stub.get_password = lambda service, account: None  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "keyring", stub)
    else:
        monkeypatch.setitem(sys.modules, "keyring", None)  # import keyring -> ImportError
    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_API_KEY", value)
    reset_config_cache()
    rows = checks._check_lane_api_key_refs_health(load_config())
    if not keyring_installed and value.startswith("keyring:"):
        assert rows, "the keyring-missing row did not fire: the ImportError branch was not reached"
    if value.startswith(("/", "~")):
        assert any("file missing" in r.message for r in rows), "the file-missing row did not fire"
    text = "\n".join(f"{r.message}\n{r.fix or ''}" for r in rows)
    assert _CANARY not in text
