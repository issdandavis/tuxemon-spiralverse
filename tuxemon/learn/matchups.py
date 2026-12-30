# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
"""Configurable battle matchups for learn-bridge episodes."""

from __future__ import annotations

from typing import Any

MATCHUPS: dict[str, dict[str, Any]] = {
    "starter_duel": {
        "combat_type": "trainer",
        "max_turns": 40,
        "reward": "win_loss",
        "player": {
            "npc": "npc_red",
            "party": [("rockitten", 12), ("bamboon", 12)],
            "items": [("potion", 2)],
        },
        "opponent": {
            "npc": "npc_test",
            "party": [("agnite", 12), ("budaye", 11)],
            "items": [],
        },
    },
    "wild_rockitten": {
        "combat_type": "monster",
        "max_turns": 30,
        "reward": "damage",
        "player": {
            "npc": "npc_red",
            "party": [("rockitten", 10)],
            "items": [("potion", 1), ("tuxeball", 3)],
        },
        "opponent": {
            "npc": "wild_encounter",
            "party": [("agnite", 8)],
            "items": [],
        },
    },
    "team_clash": {
        "combat_type": "trainer",
        "max_turns": 50,
        "reward": "efficiency",
        "player": {
            "npc": "npc_red",
            "party": [
                ("rockitten", 14),
                ("bamboon", 13),
                ("dollfin", 13),
            ],
            "items": [("potion", 2), ("super_potion", 1)],
        },
        "opponent": {
            "npc": "npc_test",
            "party": [
                ("agnite", 14),
                ("budaye", 13),
                ("nut", 13),
            ],
            "items": [],
        },
    },
}


def get_matchup(name: str) -> dict[str, Any]:
    spec = MATCHUPS.get(name)
    if spec is None:
        known = ", ".join(sorted(MATCHUPS))
        raise KeyError("unknown matchup '%s'. Known: %s" % (name, known))
    return spec
