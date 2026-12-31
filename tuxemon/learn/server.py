# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
"""TCP learn bridge for Tuxemon battles. Bind is 127.0.0.1 only."""

from __future__ import annotations

import argparse
import json
import logging
import socket
import threading

from tuxemon.learn.battle import BattleLearn
from tuxemon.learn.protocol import DEFAULT_PORT, PROTOCOL, encode, fail

logger = logging.getLogger(__name__)


class LearnServer:
    """One TCP port, one BattleLearn, one client at a time."""

    def __init__(
        self,
        port: int = DEFAULT_PORT,
        task: str = "starter_duel",
        reward: str | None = None,
    ) -> None:
        self.port = int(port)
        self.task = task
        self.env = BattleLearn(task=task, reward=reward)
        self._sock: socket.socket | None = None
        self._stop = threading.Event()

    def serve_forever(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", self.port))
        self._sock.listen(1)
        self._sock.settimeout(0.5)
        print(
            "LEARN_BRIDGE_READY port=%d backend=tuxemon protocol=%s"
            % (self.port, PROTOCOL),
            flush=True,
        )
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                self._talk(conn)
            except OSError as exc:
                # A client that drops mid-episode must not stop the bridge.
                logger.info("Learn client dropped: %s", exc)
            finally:
                conn.close()
        self._sock.close()

    def stop(self) -> None:
        self._stop.set()
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass

    def _talk(self, conn: socket.socket) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        buf = b""
        while not self._stop.is_set():
            chunk = conn.recv(4096)
            if not chunk:
                return
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    req = json.loads(line.decode("utf-8"))
                except ValueError:
                    conn.sendall(
                        encode(fail("bad_json", "That line is not JSON."))
                    )
                    continue
                try:
                    out = self.env.handle(req)
                except Exception as exc:
                    out = fail("bad_request", str(exc))
                conn.sendall(encode(out))
                if isinstance(req, dict) and str(req.get("cmd") or "") == (
                    "close"
                ):
                    return


def serve(
    port: int = DEFAULT_PORT,
    task: str = "starter_duel",
    reward: str | None = None,
) -> None:
    LearnServer(port=port, task=task, reward=reward).serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tuxemon learn bridge (battle backend)"
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--task", default="starter_duel")
    parser.add_argument("--reward", default=None)
    args = parser.parse_args()
    serve(port=args.port, task=args.task, reward=args.reward)


if __name__ == "__main__":
    main()
