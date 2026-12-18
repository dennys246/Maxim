"""#1263 (found by the thread guard on CI): closing the Minecraft bridge client, or a scripted bridge's listener,
ends the thread blocked on its socket.

On Linux a bare ``close()`` does not wake a thread blocked in ``recv()`` / ``accept()`` on that socket, so the
reader (or accept loop) stayed parked until the peer hung up. These pin the shutdown-before-close fix: they fail on
Linux without it (macOS wakes the thread on ``close`` alone, so there they pass either way).
"""

from __future__ import annotations

import socket
import threading
import time

from maxim.simulation.minecraft import MinecraftClient
from maxim.simulation.minecraft_harness import FakeBridgeServer, shutdown_listener


def test_close_ends_the_reader_while_the_bridge_stays_silent() -> None:
    ours, bridge_end = socket.socketpair()  # the bridge end stays open and never sends: recv blocks
    try:
        client = MinecraftClient(connection_factory=lambda: ours)
        client.connect()
        reader = client._reader
        assert reader is not None and reader.is_alive()
        start = time.monotonic()
        client.close()
        assert not reader.is_alive(), "the reader is still blocked in recv after close()"
        assert time.monotonic() - start < 1.0
    finally:
        bridge_end.close()


def test_shutdown_listener_wakes_a_thread_blocked_in_accept() -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    returned = threading.Event()

    def accept_once() -> None:
        try:
            server.accept()
        except OSError:
            pass  # the wake-up we are testing
        returned.set()

    t = threading.Thread(target=accept_once, daemon=True)
    t.start()
    time.sleep(0.1)  # let it block in accept()
    shutdown_listener(server)
    assert returned.wait(1.0), "accept() is still blocked after shutdown_listener"
    t.join(1.0)


def test_fake_bridge_close_ends_every_thread_it_started() -> None:
    fake = FakeBridgeServer(state_interval_s=0.05)
    client = MinecraftClient(connection_factory=lambda: socket.create_connection(("127.0.0.1", fake.port)))
    client.connect()
    deadline = time.monotonic() + 2.0
    while not fake._threads and time.monotonic() < deadline:
        time.sleep(0.02)
    client.close()
    fake.close()
    assert not fake._accept.is_alive()
    assert not any(t.is_alive() for t in fake._threads)
