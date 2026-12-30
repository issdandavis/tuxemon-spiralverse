# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
"""Observation and action spaces of a Tuxemon battle, as plain JSON."""

from __future__ import annotations

from typing import Any

from tuxemon.learn.protocol import fail

# Party slots, technique slots, and bag slots used by the discrete head.
PARTY_SLOTS = 6
TECH_SLOTS = 4
ITEM_SLOTS = 4

# Discrete layout:
#   0..3   technique slot
#   4..9   swap to party slot
#   10..13 use bag slot on the active monster
#   14     run
DISCRETE_NAMES = (
    [f"technique_{i}" for i in range(TECH_SLOTS)]
    + [f"swap_{i}" for i in range(PARTY_SLOTS)]
    + [f"item_{i}" for i in range(ITEM_SLOTS)]
    + ["run"]
)
DISCRETE_N = len(DISCRETE_NAMES)

ELEMENTS = (
    "aether",
    "cosmic",
    "earth",
    "fire",
    "frost",
    "heroic",
    "lightning",
    "metal",
    "normal",
    "shadow",
    "sky",
    "venom",
    "water",
    "wood",
)

VECTOR_NAMES = (
    "turn",
    "player_hp",
    "opponent_hp",
    "player_alive",
    "opponent_alive",
    "awaiting_replacement",
    "can_run",
    "player_fainted",
    "opponent_fainted",
    *[f"player_type_{name}" for name in ELEMENTS],
    *[f"opponent_type_{name}" for name in ELEMENTS],
    *[f"tech_power_{i}" for i in range(TECH_SLOTS)],
    *[f"tech_ready_{i}" for i in range(TECH_SLOTS)],
    *[f"player_party_hp_{i}" for i in range(PARTY_SLOTS)],
    *[f"opponent_party_hp_{i}" for i in range(PARTY_SLOTS)],
    "item_count",
    "steps_left",
)


def spaces(task: str = "starter_duel") -> dict[str, Any]:
    return {
        "task": task,
        "observation": {
            "kind": "dict",
            "vector": {
                "shape": [len(VECTOR_NAMES)],
                "dtype": "float32",
                "names": list(VECTOR_NAMES),
                "low": 0.0,
                "high": 1.0,
            },
            "text": "a short English line an LLM can read",
            "fields": [
                "turn",
                "player",
                "opponent",
                "legal_actions",
                "awaiting_replacement",
                "text",
                "vector",
            ],
        },
        "action": {
            "discrete": {"n": DISCRETE_N, "names": list(DISCRETE_NAMES)},
            "json": (
                'an int 0..14, {"discrete": n}, '
                '{"kind":"technique","slot":0}, '
                '{"kind":"swap","slot":1}, '
                '{"kind":"item","slot":0}, or {"kind":"run"}'
            ),
        },
    }


def action_of(action: Any) -> dict[str, Any]:
    """Turn a JSON action into a kind/slot dict."""
    if action is None:
        raise ValueError("action is required")
    if isinstance(action, bool):
        raise ValueError("action must not be a boolean")
    if not isinstance(action, (int, float, dict, list, tuple, str)):
        item = getattr(action, "item", None)
        if callable(item):
            try:
                action = item()
            except (TypeError, ValueError):
                pass
    if isinstance(action, (int, float)) and not isinstance(action, bool):
        return _from_discrete(int(action))
    if isinstance(action, dict):
        if "discrete" in action:
            return _from_discrete(int(action["discrete"]))
        kind = str(action.get("kind") or action.get("type") or "")
        if kind in {"technique", "tech", "move"}:
            return {
                "kind": "technique",
                "slot": int(action.get("slot", action.get("index", 0))),
            }
        if kind in {"swap", "switch"}:
            return {
                "kind": "swap",
                "slot": int(action.get("slot", action.get("index", 0))),
            }
        if kind in {"item", "use_item"}:
            slot = action.get("slot", action.get("index"))
            item = action.get("item")
            return {
                "kind": "item",
                "slot": None if slot is None else int(slot),
                "item": None if item is None else str(item),
            }
        if kind in {"run", "flee"}:
            return {"kind": "run"}
    raise ValueError(
        "action must be an int, {discrete:n}, or "
        "{kind: technique|swap|item|run, ...}"
    )


def _from_discrete(index: int) -> dict[str, Any]:
    if index < 0 or index >= DISCRETE_N:
        raise ValueError("discrete action must be 0..%d" % (DISCRETE_N - 1))
    if index < TECH_SLOTS:
        return {"kind": "technique", "slot": index}
    if index < TECH_SLOTS + PARTY_SLOTS:
        return {"kind": "swap", "slot": index - TECH_SLOTS}
    if index < TECH_SLOTS + PARTY_SLOTS + ITEM_SLOTS:
        return {
            "kind": "item",
            "slot": index - TECH_SLOTS - PARTY_SLOTS,
        }
    return {"kind": "run"}


def bad_action(message: str) -> dict[str, Any]:
    return fail("bad_action", message)
