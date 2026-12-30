# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
"""Standard-library client for whbt-learn/1: one JSON object per line."""

from __future__ import annotations

import json
import socket
import time
from typing import Any

from tuxemon.learn.protocol import DEFAULT_PORT, PROTOCOL, encode


class LearnError(Exception):
    pass


class LearnClient:
    def __init__(
        self,
        port: int = DEFAULT_PORT,
        host: str = "127.0.0.1",
        connect_timeout: float = 60.0,
    ) -> None:
        deadline = time.time() + connect_timeout
        last: Exception | None = None
        self.sock: socket.socket | None = None
        while time.time() < deadline:
            try:
                self.sock = socket.create_connection((host, port), timeout=5)
                break
            except OSError as exc:
                last = exc
                time.sleep(0.2)
        else:
            raise LearnError(
                "could not connect to %s:%d (%s)" % (host, port, last)
            )
        assert self.sock is not None
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(30)
        self.f = self.sock.makefile("rwb")
        self.last: dict[str, Any] | None = None

    def call(self, cmd: str, **kw: Any) -> dict[str, Any]:
        req = dict(kw)
        req["cmd"] = cmd
        self.f.write(encode(req))
        self.f.flush()
        line = self.f.readline()
        if not line:
            raise LearnError("learn bridge closed the connection")
        self.last = json.loads(line)
        return self.last

    def hello(self) -> dict[str, Any]:
        hello = self.call("hello")
        if hello.get("protocol") != PROTOCOL:
            raise LearnError("unexpected protocol %s" % hello.get("protocol"))
        return hello

    def spaces(self) -> dict[str, Any]:
        return self.call("spaces")

    def reset(
        self,
        seed: int = 1,
        task: str | None = None,
        reward: str | None = None,
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {"seed": seed}
        if task:
            kw["task"] = task
        if reward:
            kw["reward"] = reward
        return self.call("reset", **kw)

    def step(self, action: Any) -> dict[str, Any]:
        return self.call("step", action=action)

    def observe(self) -> dict[str, Any]:
        return self.call("observe")

    def close(self) -> None:
        try:
            self.call("close")
        except (OSError, LearnError, json.JSONDecodeError):
            pass
        try:
            self.f.close()
            if self.sock is not None:
                self.sock.close()
        except OSError:
            pass
