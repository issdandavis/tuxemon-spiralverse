# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
"""Play one battle with a random legal action.

python -m tuxemon.learn.examples.random_battle
python -m tuxemon.learn.examples.random_battle --port 8870
"""

from __future__ import annotations

import random
from typing import Any

from tuxemon.learn.examples._loop import parse_example_args, run_episode


def choose(obs: dict[str, Any]) -> Any:
    legal = list(obs.get("legal_actions") or [])
    if not legal:
        return 0
    pick = random.choice(legal)
    return {"kind": pick["kind"], "slot": pick.get("slot", 0)}


def main() -> None:
    args = parse_example_args("Random Tuxemon battle agent")
    port = args.port
    result = run_episode(choose, port, args.task, args.seed, args.reward)
    print(
        "random battle: steps=%d outcome=%s return=%.3f"
        % (result["steps"], result["outcome"], result["reward"])
    )


if __name__ == "__main__":
    main()
