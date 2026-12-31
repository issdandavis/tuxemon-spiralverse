# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
"""JSON lines of the learn bridge (protocol whbt-learn/1).

One object per line, UTF-8. A request is one JSON object with a "cmd"
field. The reply always carries ok, and after reset or step it also
carries obs, reward, done, truncated and info.
"""

from __future__ import annotations

import json
from typing import Any

PROTOCOL = "whbt-learn/1"
DEFAULT_PORT = 8870
COMMANDS = ("hello", "spaces", "reset", "step", "observe", "close")
GAME_ID = "tuxemon"


def encode(obj: Any) -> bytes:
    return (
        json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def decode(line: str | bytes) -> Any:
    if isinstance(line, bytes):
        line = line.decode("utf-8")
    return json.loads(line)


def fail(code: str, message: str, rid: Any | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "error": {"code": code, "message": message},
    }
    if rid is not None:
        out["id"] = rid
    return out
