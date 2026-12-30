# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
"""Headless Tuxemon runtime for the learn bridge. No game window."""

from __future__ import annotations

import os
from typing import Any

_READY = False
_CLIENT: Any = None


def ensure_runtime() -> Any:
    """Load the database, dummy display, and a headless client once."""
    global _READY, _CLIENT
    if _READY and _CLIENT is not None:
        return _CLIENT

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

    import pygame as pg

    from tuxemon.headless_client import HeadlessClient
    from tuxemon.prepare import headless_init
    from tuxemon.session import local_session
    from tuxemon.user_config import CONFIG

    context = headless_init()
    pg.display.set_mode((1, 1))
    client = HeadlessClient(CONFIG.copy(), context)
    local_session.set_client(client)
    _CLIENT = client
    _READY = True
    return client
