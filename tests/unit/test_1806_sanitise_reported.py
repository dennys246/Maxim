"""#1806 §6 (adversarial A12): one sanitiser for device-reported text, applied where it enters (PR 1d)."""

from __future__ import annotations

import pytest

from maxim.hardware.devices_types import sanitise_reported
from maxim.hardware.reachy import probe


@pytest.mark.parametrize(
    "raw",
    [
        "evil\x1b]8;;http://x\x1b\\link",  # OSC 8 hyperlink
        "a\x9bb",  # C1 CSI
        "rob‮ot",  # bidi override (Cf)
        "zero​width",  # zero-width space (Cf)
        "line sep",  # line separator
        "tab\there\nnl",
    ],
)
def test_control_and_format_characters_never_survive(raw: str) -> None:
    out = sanitise_reported(raw, limit=128)
    assert out is not None and out.isprintable()


def test_markup_is_stored_as_plain_text_for_render_time_escaping() -> None:
    """Escaping is the renderer's job (1d-ii); the stored value is what print/--json/logs show."""
    assert sanitise_reported("[bold]x[/]", limit=128) == "[bold]x[/]"


def test_length_is_bounded() -> None:
    assert sanitise_reported("x" * 500, limit=16) == "x" * 16


@pytest.mark.parametrize("value", [None, True, False, ["a"], {"a": 1}, b"bytes"])
def test_non_scalars_and_bools_are_dropped(value: object) -> None:
    assert sanitise_reported(value, limit=16) is None


def test_scalars_and_empty() -> None:
    assert sanitise_reported(1.8, limit=16) == "1.8"
    assert sanitise_reported("", limit=16) is None


def test_every_daemon_status_field_goes_through_it() -> None:
    status = {
        "version": "1.8.3\x1b[2Jx",
        "state": "running\x9b",
        "hardware_id": "abc\u202e",
        "wlan_ip": "10\u200b.0",
        "robot_name": "reachy\x00",
    }
    out = probe.outcome_from_status(status, target="t", address="192.0.2.1", sdk=(1, 8))
    for name, raw in status.items():
        value = getattr(out, name)
        assert value == "".join(c if c.isprintable() else "?" for c in raw), name
