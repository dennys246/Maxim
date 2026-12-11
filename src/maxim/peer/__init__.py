"""Peer-mode helpers for connecting to a Maxim leader.

Symmetric to `maxim tunnel setup` on the leader side: `maxim peer connect`
on a peer machine configures the local Maxim to route inference to a
leader's tunnel URL, stores the API key, verifies connectivity, and
persists the config so future `maxim` runs just work.

``run_peer_connect_subcommand`` is loaded lazily, so importing a peer submodule (``peer.mesh_config``, which robot
selection reads for the device-name namespace, #1806 PR 2-i review A2) does not import the peer CLI.
"""

from __future__ import annotations

from typing import Any

__all__ = ["run_peer_connect_subcommand"]


def __getattr__(name: str) -> Any:
    if name == "run_peer_connect_subcommand":
        from maxim.peer.cli import run_peer_connect_subcommand

        return run_peer_connect_subcommand
    raise AttributeError(f"module 'maxim.peer' has no attribute {name!r}")
