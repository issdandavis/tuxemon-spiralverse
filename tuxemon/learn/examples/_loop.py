# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
"""Shared helpers for learn-bridge example agents."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Any

from tuxemon.learn.client import LearnClient
from tuxemon.learn.protocol import DEFAULT_PORT


def parse_example_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--task", default="starter_duel")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--reward", default=None)
    parser.add_argument(
        "--host-default-port",
        action="store_true",
        help="Connect to 127.0.0.1:%d" % DEFAULT_PORT,
    )
    return parser.parse_args()


def run_episode(
    choose: Callable[[dict[str, Any]], Any],
    port: int | None,
    task: str,
    seed: int,
    reward: str | None,
) -> dict[str, Any]:
    client = None
    battle = None
    if port is not None:
        client = LearnClient(port=port)
        client.hello()
        reset = client.reset(seed=seed, task=task, reward=reward)
    else:
        from tuxemon.learn.battle import BattleLearn

        battle = BattleLearn(task=task, reward=reward)
        reset = battle.reset(seed=seed, task=task, reward=reward)
    if not reset.get("ok"):
        raise RuntimeError(reset)
    obs = reset["obs"]
    total = 0.0
    steps = 0
    last = reset
    while steps < 80:
        action = choose(obs)
        last = (
            client.step(action) if client is not None else battle.step(action)
        )
        if not last.get("ok"):
            raise RuntimeError(last)
        obs = last["obs"]
        total += float(last["reward"])
        steps += 1
        if last.get("done") or last.get("truncated"):
            break
    if client is not None:
        client.close()
    return {
        "steps": steps,
        "reward": total,
        "done": last.get("done"),
        "truncated": last.get("truncated"),
        "outcome": (last.get("info") or {}).get("outcome"),
        "text": obs.get("text"),
    }
