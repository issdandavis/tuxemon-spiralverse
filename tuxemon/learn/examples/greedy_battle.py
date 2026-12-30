# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
"""Play one battle with a greedy technique / swap / potion policy.

python -m tuxemon.learn.examples.greedy_battle
python -m tuxemon.learn.examples.greedy_battle --port 8870
"""

from __future__ import annotations

from typing import Any

from tuxemon.learn.examples._loop import parse_example_args, run_episode


def choose(obs: dict[str, Any]) -> Any:
    legal = list(obs.get("legal_actions") or [])
    if obs.get("awaiting_replacement"):
        party = (obs.get("player") or {}).get("party") or []
        best = None
        best_hp = -1.0
        for act in legal:
            slot = int(act.get("slot", 0))
            hp = 0.0
            if 0 <= slot < len(party):
                hp = float(party[slot].get("hp_ratio") or 0.0)
            if hp > best_hp:
                best_hp = hp
                best = act
        if best:
            return {"kind": "swap", "slot": best["slot"]}
    active = (obs.get("player") or {}).get("active") or {}
    hp_ratio = float(active.get("hp_ratio") or 0.0)
    potions = [
        act
        for act in legal
        if act.get("kind") == "item" and "potion" in str(act.get("name"))
    ]
    if hp_ratio < 0.35 and potions:
        return {"kind": "item", "slot": potions[0]["slot"]}
    techs = [act for act in legal if act.get("kind") == "technique"]
    if techs:
        known = {
            tech["slot"]: float(tech.get("power") or 0.0)
            for tech in (active.get("techniques") or [])
        }
        best = max(techs, key=lambda act: known.get(act["slot"], 0.0))
        return {"kind": "technique", "slot": best["slot"]}
    if legal:
        pick = legal[0]
        return {"kind": pick["kind"], "slot": pick.get("slot", 0)}
    return 0


def main() -> None:
    args = parse_example_args("Greedy Tuxemon battle agent")
    result = run_episode(choose, args.port, args.task, args.seed, args.reward)
    print(
        "greedy battle: steps=%d outcome=%s return=%.3f"
        % (result["steps"], result["outcome"], result["reward"])
    )


if __name__ == "__main__":
    main()
