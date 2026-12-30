# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
"""Reward functions for the learn bridge. This is the one place a reward is written.

    r = score("win_loss", prev_obs, obs, action)

A reward takes the observation before the step, the observation after it,
and the action, and hands back a float. Add a function here and put its
name in REWARDS.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

RewardFn = Callable[[dict[str, Any], dict[str, Any], Any], float]

STEP_COST = 0.01
WIN_BONUS = 1.0
LOSS_PENALTY = 1.0
DAMAGE_SCALE = 0.5
TURN_COST = 0.02


def _outcome(obs: dict[str, Any]) -> str:
    return str(obs.get("outcome") or "")


def win_loss(
    prev: dict[str, Any], obs: dict[str, Any], action: Any = None
) -> float:
    """Win pays +1, loss or a failed run pays -1, each step costs a little."""
    del prev, action
    outcome = _outcome(obs)
    reward = -STEP_COST
    if outcome in {"won", "captured"}:
        reward += WIN_BONUS
    elif outcome in {"lost", "ran"}:
        reward -= LOSS_PENALTY
    return float(reward)


def damage(
    prev: dict[str, Any], obs: dict[str, Any], action: Any = None
) -> float:
    """Damage dealt minus damage taken, plus the win/loss bonus."""
    dealt = float(obs.get("damage_dealt", 0.0)) - float(
        prev.get("damage_dealt", 0.0)
    )
    taken = float(obs.get("damage_taken", 0.0)) - float(
        prev.get("damage_taken", 0.0)
    )
    return float(DAMAGE_SCALE * (dealt - taken) + win_loss(prev, obs, action))


def efficiency(
    prev: dict[str, Any], obs: dict[str, Any], action: Any = None
) -> float:
    """Win/loss, with an extra cost for long battles."""
    return float(win_loss(prev, obs, action) - TURN_COST)


def stay_put(
    prev: dict[str, Any], obs: dict[str, Any], action: Any = None
) -> float:
    """A dummy that pays nothing: useful when a client scores the episode."""
    del prev, obs, action
    return 0.0


REWARDS: dict[str, RewardFn] = {
    "win_loss": win_loss,
    "damage": damage,
    "efficiency": efficiency,
    "stay_put": stay_put,
}


def score(
    name: str,
    prev: dict[str, Any],
    obs: dict[str, Any],
    action: Any = None,
) -> float:
    fn = REWARDS.get(name)
    if fn is None:
        known = ", ".join(sorted(REWARDS))
        raise KeyError("unknown reward '%s'. Known: %s" % (name, known))
    return float(fn(prev, obs, action))
