# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
"""Learn bridge: any AI can train on Tuxemon battles (protocol whbt-learn/1)."""

from tuxemon.learn.client import LearnClient
from tuxemon.learn.env import TuxemonLearnEnv
from tuxemon.learn.protocol import DEFAULT_PORT, PROTOCOL
from tuxemon.learn.rewards import REWARDS, score

__all__ = [
    "LearnClient",
    "TuxemonLearnEnv",
    "DEFAULT_PORT",
    "PROTOCOL",
    "REWARDS",
    "score",
]
