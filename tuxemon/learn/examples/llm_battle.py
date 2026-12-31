# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
"""JSON/LLM-style agent: read the observation text, answer with one action.

This example does not call a model. It shows the JSON a language model
would read and the action object it should send back.

    python -m tuxemon.learn.examples.llm_battle
    python -m tuxemon.learn.examples.llm_battle --port 8870
"""

from __future__ import annotations

from typing import Any

from tuxemon.learn.examples._loop import parse_example_args, run_episode


def choose(obs: dict[str, Any]) -> Any:
    """Stand-in for an LLM: read obs['text'] and legal_actions, pick one."""
    text = str(obs.get("text") or "")
    legal = list(obs.get("legal_actions") or [])
    if not text and not legal:
        return {"kind": "technique", "slot": 0}
    for act in legal:
        if act.get("kind") == "technique":
            return {"kind": "technique", "slot": int(act["slot"])}
    for act in legal:
        if act.get("kind") == "swap":
            return {"kind": "swap", "slot": int(act["slot"])}
    if legal:
        act = legal[0]
        return {"kind": act["kind"], "slot": act.get("slot", 0)}
    return {"kind": "technique", "slot": 0}


def main() -> None:
    args = parse_example_args("JSON/LLM-style Tuxemon battle agent")
    result = run_episode(choose, args.port, args.task, args.seed, args.reward)
    print(
        "llm battle: steps=%d outcome=%s return=%.3f"
        % (result["steps"], result["outcome"], result["reward"])
    )
    print(result["text"])


if __name__ == "__main__":
    main()
