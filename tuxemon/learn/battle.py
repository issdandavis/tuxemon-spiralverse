# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
"""Headless battle episodes for the learn bridge.

reset() starts a fresh matchup. step(action) applies one player decision
against the built-in opponent AI and returns observation, reward, done.
Time moves only when a client steps.
"""

from __future__ import annotations

import random
from typing import Any

from tuxemon.learn.bootstrap import ensure_runtime
from tuxemon.learn.matchups import MATCHUPS, get_matchup
from tuxemon.learn.protocol import GAME_ID, PROTOCOL, fail
from tuxemon.learn.rewards import REWARDS, score
from tuxemon.learn.spaces import (
    ELEMENTS,
    ITEM_SLOTS,
    PARTY_SLOTS,
    TECH_SLOTS,
    VECTOR_NAMES,
    action_of,
    spaces,
)

COMBAT_ITEM_MENU = "MainCombatMenuState"
_ACTIVE_BATTLES: list[BattleLearn] = []


class BattleLearn:
    """One battle. reset() starts it; step(action) plays one decision."""

    def __init__(
        self,
        task: str = "starter_duel",
        reward: str | None = None,
    ) -> None:
        if task not in MATCHUPS:
            raise ValueError("unknown task '%s'" % task)
        self.task_name = task
        self.spec = dict(get_matchup(task))
        self.reward_name = reward or str(self.spec["reward"])
        self.client: Any = None
        self.session: Any = None
        self.player: Any = None
        self.opponent: Any = None
        self.ai_manager: Any = None
        self.steps = 0
        self.seed = 0
        self.prev: dict[str, Any] | None = None
        self.done = False
        self.truncated = False
        self.outcome = ""
        self.awaiting_replacement = False
        self.damage_dealt = 0.0
        self.damage_taken = 0.0
        self.last_info_extra: dict[str, Any] = {}
        self._handlers_on = False

    def hello(self) -> dict[str, Any]:
        return {
            "ok": True,
            "protocol": PROTOCOL,
            "backend": "tuxemon",
            "game": GAME_ID,
            "task": self.task_name,
            "reward": self.reward_name,
            "cmds": [
                "hello",
                "spaces",
                "reset",
                "step",
                "observe",
                "close",
            ],
            "notes": (
                "JSON lines on 127.0.0.1. reset first. "
                "step {action}. Time moves only when you step."
            ),
        }

    def spaces(self) -> dict[str, Any]:
        return {"ok": True, "spaces": spaces(self.task_name)}

    def reset(
        self,
        seed: int = 1,
        task: str | None = None,
        reward: str | None = None,
    ) -> dict[str, Any]:
        try:
            seed_value = int(seed)
        except (TypeError, ValueError):
            return fail("bad_seed", "seed must be an integer")

        if task:
            if task not in MATCHUPS:
                return fail("bad_task", "unknown task '%s'" % task)
            self.task_name = task
            self.spec = dict(get_matchup(task))
        if reward:
            if reward not in REWARDS:
                known = ", ".join(sorted(REWARDS))
                return fail(
                    "bad_reward",
                    "unknown reward '%s'. Known: %s" % (reward, known),
                )
            self.reward_name = reward
        elif task:
            self.reward_name = str(self.spec["reward"])

        self.seed = seed_value
        random.seed(self.seed)
        self._boot()
        self._clear_effects()
        self._build_match()
        self.steps = 0
        self.done = False
        self.truncated = False
        self.outcome = ""
        self.awaiting_replacement = False
        self.damage_dealt = 0.0
        self.damage_taken = 0.0
        self.last_info_extra = {}
        self._begin_battle()
        obs = self.observe()
        self.prev = obs
        return {
            "ok": True,
            "obs": obs,
            "reward": 0.0,
            "done": False,
            "truncated": False,
            "info": self._info(),
        }

    def observe(self) -> dict[str, Any]:
        combat = self.client.combat_session
        player_party = self._party_view(self.player)
        opponent_party = self._party_view(self.opponent)
        player_active = self._active_view(self.player)
        opponent_active = self._active_view(self.opponent)
        legal = self._legal_actions()
        max_turns = int(self.spec["max_turns"])
        left = max(0, max_turns - self.steps)
        text = self._text(player_active, opponent_active, legal)
        obs = {
            "turn": combat.turn,
            "task": self.task_name,
            "player": {
                "name": self.player.name,
                "party": player_party,
                "active": player_active,
                "items": self._item_view(self.player),
            },
            "opponent": {
                "name": self.opponent.name,
                "party": opponent_party,
                "active": opponent_active,
            },
            "legal_actions": legal,
            "awaiting_replacement": self.awaiting_replacement,
            "outcome": self.outcome,
            "damage_dealt": round(self.damage_dealt, 3),
            "damage_taken": round(self.damage_taken, 3),
            "text": text,
            "vector": self._vector(
                player_active,
                opponent_active,
                player_party,
                opponent_party,
                left,
                max_turns,
            ),
            "vector_names": list(VECTOR_NAMES),
        }
        return obs

    def step(self, action: Any) -> dict[str, Any]:
        if self.client is None or self.player is None:
            return fail("not_ready", 'Send {"cmd":"reset"} first.')
        if self.done:
            return fail("episode_done", "The episode is over. Send reset.")
        try:
            parsed = action_of(action)
        except (TypeError, ValueError) as exc:
            return fail("bad_action", str(exc))

        replacing = self.awaiting_replacement
        self.last_info_extra = {"action": parsed, "illegal": False}
        applied = self._apply_player_action(parsed)
        if not applied:
            fallback = self._fallback_action()
            self.last_info_extra["illegal"] = True
            self.last_info_extra["fallback"] = fallback
            if fallback is None:
                return fail("bad_action", "No legal action is available.")
            self._apply_player_action(fallback)

        if replacing:
            self._after_replacement()
        elif not self.done:
            self._play_turn()

        self.steps += 1
        self._drain_effects()
        self._judge_end()
        obs = self.observe()
        reward = score(self.reward_name, self.prev or obs, obs, action)
        if self.last_info_extra.get("illegal"):
            reward -= 0.05
        self.prev = obs
        return {
            "ok": True,
            "obs": obs,
            "reward": float(reward),
            "done": bool(self.done and not self.truncated),
            "truncated": bool(self.truncated),
            "info": self._info(),
        }

    def handle(self, req: Any) -> dict[str, Any]:
        if not isinstance(req, dict):
            return fail("bad_request", "Send one JSON object per line.")
        cmd = str(req.get("cmd") or "")
        rid = req.get("id")
        try:
            out = self._dispatch(cmd, req)
        except (TypeError, ValueError, KeyError) as exc:
            out = fail("bad_request", str(exc))
        if rid is not None and isinstance(out, dict):
            out["id"] = rid
        return out

    def _dispatch(self, cmd: str, req: dict[str, Any]) -> dict[str, Any]:
        if cmd == "hello":
            out = self.hello()
        elif cmd == "spaces":
            out = self.spaces()
        elif cmd == "reset":
            out = self.reset(
                req.get("seed", 1), req.get("task"), req.get("reward")
            )
        elif cmd == "step":
            out = self.step(req.get("action", req.get("act")))
        elif cmd == "observe":
            if self.player is None:
                out = fail("not_ready", "Send reset first.")
            else:
                out = {
                    "ok": True,
                    "obs": self.observe(),
                    "reward": 0.0,
                    "done": self.done,
                    "truncated": self.truncated,
                    "info": self._info(),
                }
        elif cmd == "close":
            self.close()
            out = {"ok": True, "bye": True}
        else:
            out = fail(
                "bad_cmd",
                "Unknown cmd '%s'. Use hello, spaces, reset, "
                "step, observe, close." % cmd,
            )
        return out

    def close(self) -> None:
        """Drop this battle's event handlers and leftover active effects."""
        self._unbind_handlers()
        self._clear_effects()

    def _boot(self) -> None:
        from tuxemon.session import local_session

        self.client = ensure_runtime()
        self.session = local_session
        self._bind_handlers()

    def _bind_handlers(self) -> None:
        for other in list(_ACTIVE_BATTLES):
            if other is not self:
                other._unbind_handlers()
        bus = self.client.event_bus
        if self._handlers_on:
            if self not in _ACTIVE_BATTLES:
                _ACTIVE_BATTLES.append(self)
            return
        bus.subscribe("monster_swapped_out", self._on_swapped_out)
        bus.subscribe("monster_swapped_in", self._on_swapped_in)
        self._handlers_on = True
        _ACTIVE_BATTLES.append(self)

    def _unbind_handlers(self) -> None:
        if not self._handlers_on or self.client is None:
            return
        bus = self.client.event_bus
        bus.unsubscribe("monster_swapped_out", self._on_swapped_out)
        bus.unsubscribe("monster_swapped_in", self._on_swapped_in)
        self._handlers_on = False
        if self in _ACTIVE_BATTLES:
            _ACTIVE_BATTLES.remove(self)

    def _clear_effects(self) -> None:
        if self.client is None:
            return
        manager = self.client.active_effect_manager
        manager.active_techniques.clear()
        manager.active_items.clear()
        manager.active_statuses.clear()

    def _drain_effects(self) -> None:
        if self.client is None or self.session is None:
            return
        manager = self.client.active_effect_manager
        for _ in range(16):
            pending = (
                manager.active_techniques
                or manager.active_items
                or manager.active_statuses
            )
            if not pending:
                return
            manager.update(self.session, 1.0)
        self._clear_effects()

    def _on_swapped_out(self, monster: Any) -> None:
        combat = self.client.combat_session
        for monsters in combat.field_monsters.get_all_monsters().values():
            if monster in monsters:
                monsters.remove(monster)
        combat.action_queue.remove_monster_actions(monster)

    def _on_swapped_in(self, removed: Any, added: Any, player: Any) -> None:
        self.client.combat_session.add_monster_into_play(
            self.session, player, added, removed
        )

    def _build_match(self) -> None:
        from tuxemon.entity.npc import NPC
        from tuxemon.entity.player import Player
        from tuxemon.item.item import Item
        from tuxemon.monster.monster import Monster

        if self.player is None:
            self.player = Player.create(
                self.session, str(self.spec["player"]["npc"])
            )
        self.session.set_player(self.player)
        opp_slug = str(self.spec["opponent"]["npc"])
        self.opponent = NPC.create(self.session, opp_slug)

        self.player.party.clear_party()
        self.opponent.party.clear_party()
        self.player.bag.clear_items()
        self.opponent.bag.clear_items()
        self.player.game_variables.set("run_attempts", 0)

        wild = self.spec["combat_type"] == "monster"
        for slug, level in self.spec["player"]["party"]:
            monster = Monster.spawn_base(str(slug), int(level))
            self.player.party.insert_monster_to_party(monster)
        for slug, level in self.spec["opponent"]["party"]:
            monster = Monster.spawn_base(str(slug), int(level))
            monster.wild = wild
            self.opponent.party.insert_monster_to_party(monster)
        for slug, qty in self.spec["player"].get("items") or []:
            self.player.bag.add_item(Item.create(str(slug)), int(qty))

    def _begin_battle(self) -> None:
        from tuxemon.ai.manager import AIManager
        from tuxemon.combat.combat_context import CombatType

        combat = self.client.combat_session
        combat.reset()
        combat.set_players([self.player, self.opponent])
        kind = (
            CombatType.MONSTER
            if self.spec["combat_type"] == "monster"
            else CombatType.TRAINER
        )
        combat.set_combat_type(kind)
        combat.set_battle_format(False)
        self.ai_manager = AIManager(self.session)
        combat.add_monster_into_play(
            self.session, self.player, self.player.monsters[0]
        )
        combat.add_monster_into_play(
            self.session, self.opponent, self.opponent.monsters[0]
        )
        self._open_decision()

    def _open_decision(self) -> None:
        combat = self.client.combat_session
        combat.next_turn()
        combat.action_queue.set_current_turn(combat.turn)
        combat.action_queue.clear_queue()
        for monster in combat.active_monsters:
            monster.moves.recharge_moves()
        combat.check_decisions(self.session)
        combat.initialize_hit_chances()

    def _apply_player_action(self, parsed: dict[str, Any]) -> bool:
        kind = parsed["kind"]
        if self.awaiting_replacement:
            if kind != "swap":
                return False
            return self._send_replacement(int(parsed["slot"]))
        if kind == "technique":
            return self._queue_technique(int(parsed["slot"]))
        if kind == "swap":
            return self._queue_swap(int(parsed["slot"]))
        if kind == "item":
            return self._queue_item(parsed)
        if kind == "run":
            return self._queue_run()
        return False

    def _queue_technique(self, slot: int) -> bool:
        active = self._active(self.player)
        foe = self._active(self.opponent)
        if active is None or foe is None:
            return False
        moves = active.moves.get_moves()
        if slot < 0 or slot >= len(moves):
            return False
        tech = moves[slot]
        if not tech.can_use(self.session, foe):
            return False
        combat = self.client.combat_session
        tech = combat.pre_checking(self.session, active, tech, foe)
        combat.enqueue_action(active, tech, foe)
        return True

    def _queue_swap(self, slot: int) -> bool:
        from tuxemon.technique.technique import Technique

        active = self._active(self.player)
        party = self.player.monsters
        if active is None or slot < 0 or slot >= len(party):
            return False
        incoming = party[slot]
        if incoming is active or incoming.is_fainted:
            return False
        swap = Technique.create("swap")
        if not swap.can_use(self.session, incoming):
            return False
        self.client.combat_session.enqueue_action(active, swap, incoming)
        return True

    def _queue_item(self, parsed: dict[str, Any]) -> bool:
        items = self._combat_items()
        item = None
        slot = parsed.get("slot")
        slug = parsed.get("item")
        if slug:
            item = next((itm for itm in items if itm.slug == slug), None)
        elif slot is not None and 0 <= int(slot) < len(items):
            item = items[int(slot)]
        active = self._active(self.player)
        foe = self._active(self.opponent)
        if item is None or active is None:
            return False
        target = active
        category = str(getattr(item.category, "value", item.category))
        if category == "capture" and foe is not None:
            target = foe
        if not item.validate_monster(self.session, target):
            return False
        self.client.combat_session.enqueue_action(self.player, item, target)
        return True

    def _queue_run(self) -> bool:
        from tuxemon.technique.technique import Technique

        active = self._active(self.player)
        foe = self._active(self.opponent)
        if active is None or foe is None:
            return False
        run = Technique.create("menu_run")
        self.client.combat_session.enqueue_action(active, run, foe)
        return True

    def _send_replacement(self, slot: int) -> bool:
        party = self.player.monsters
        if slot < 0 or slot >= len(party):
            return False
        incoming = party[slot]
        if incoming.is_fainted:
            return False
        combat = self.client.combat_session
        if incoming in combat.field_monsters.get_monsters(self.player):
            return False
        combat.add_monster_into_play(self.session, self.player, incoming)
        self.awaiting_replacement = False
        return True

    def _play_turn(self) -> None:
        combat = self.client.combat_session
        foe = self._active(self.opponent)
        if foe is not None and not foe.is_fainted:
            self.ai_manager.process_ai_turn(foe, self.opponent)
        before_player = self._party_hp(self.player)
        before_opp = self._party_hp(self.opponent)
        combat.action_queue.sort()
        ended = ""
        while not combat.action_queue.is_empty():
            action = combat.action_queue.pop()
            ended = self._perform(action) or ended
            self._resolve_faints()
            if ended or len(combat.players) < 2:
                break
        if ended or len(combat.players) < 2:
            self.outcome = ended or "ran"
            self.done = True
            self._tally_damage(before_player, before_opp)
            return
        self._post_turn()
        self._tally_damage(before_player, before_opp)
        self._after_turn_field()

    def _perform(self, action: Any) -> str:
        from tuxemon.entity.npc import NPC
        from tuxemon.item.item import Item
        from tuxemon.monster.monster import Monster
        from tuxemon.status.status import Status
        from tuxemon.technique.technique import Technique

        combat = self.client.combat_session
        user, method, target = action.user, action.method, action.target
        if isinstance(method, Technique) and isinstance(user, Monster):
            result, _status = combat.apply_technique(
                self.session, method, user, target
            )
            extras = " ".join(result.extras or []).lower()
            ran_away = "ran away" in extras
            wiped = len(combat.players) < 2
            if (
                method.slug == "menu_run"
                and result.success
                and (ran_away or wiped)
            ):
                return "ran"
            return ""
        if isinstance(method, Item) and isinstance(user, NPC):
            result = combat.apply_item(self.session, method, user, target)
            category = str(getattr(method.category, "value", method.category))
            if result.success and category == "capture":
                self._finish_capture(target)
                return "captured"
            return ""
        if isinstance(method, Status):
            from tuxemon.db import EffectPhase

            combat.apply_status(
                self.session, method, target, EffectPhase.PERFORM_STATUS
            )
        return ""

    def _finish_capture(self, target: Any) -> None:
        combat = self.client.combat_session
        owner = None
        try:
            owner = target.get_owner()
        except ValueError:
            owner = None
        if target in self.opponent.monsters:
            self.opponent.party.remove_monster(target)
        if owner is not None and owner is not self.player:
            combat.field_monsters.remove_npc(owner)
            combat.remove_player(owner)
        elif self.opponent in combat.players:
            combat.field_monsters.remove_npc(self.opponent)
            combat.remove_player(self.opponent)
        self.outcome = "captured"
        self.done = True

    def _post_turn(self) -> None:
        combat = self.client.combat_session
        if combat.action_queue.pending:
            combat.action_queue.autoclean_pending()
            combat.action_queue.from_pending_to_action(combat.turn)
            combat.action_queue.sort()
            while not combat.action_queue.is_empty():
                action = combat.action_queue.pop()
                ended = self._perform(action)
                self._resolve_faints()
                if ended:
                    self.outcome = ended
                    self.done = True
                    return
        combat.apply_statuses(self.session)
        combat.action_queue.sort()
        while not combat.action_queue.is_empty():
            action = combat.action_queue.pop()
            ended = self._perform(action)
            self._resolve_faints()
            if ended:
                self.outcome = ended
                self.done = True
                return

    def _resolve_faints(self) -> None:
        from tuxemon.db import EffectPhase

        combat = self.client.combat_session
        if not combat.players:
            return
        for monsters in list(
            combat.field_monsters.get_all_monsters().values()
        ):
            for monster in list(monsters):
                monster.get_combat_stats()
                status = monster.status.current_status
                if status:
                    status.use(self.session, EffectPhase.CHECK_PARTY_HP)
                if monster.is_fainted and monster in monsters:
                    monsters.remove(monster)
                    combat.action_queue.remove_monster_actions(monster)
                    self.ai_manager.remove_ai(monster)

    def _after_turn_field(self) -> None:
        combat = self.client.combat_session
        if self.player.party.is_fainted or self.opponent.party.is_fainted:
            return
        if self._active(self.opponent) is None:
            replacement = self.ai_manager.choose_replacement_monster(
                self.opponent
            )
            if replacement is not None:
                combat.add_monster_into_play(
                    self.session, self.opponent, replacement
                )
        if self._active(self.player) is None:
            bench = [mon for mon in self.player.monsters if not mon.is_fainted]
            if bench:
                self.awaiting_replacement = True
                return
        self._open_decision()

    def _after_replacement(self) -> None:
        if self._active(self.player) is not None:
            self.awaiting_replacement = False
            self._open_decision()

    def _judge_end(self) -> None:
        if self.outcome in {"ran", "captured"}:
            self.done = True
            return
        if self.opponent.party.is_fainted:
            self.outcome = "won"
            self.done = True
            return
        if self.player.party.is_fainted:
            self.outcome = "lost"
            self.done = True
            return
        if self.steps >= int(self.spec["max_turns"]):
            self.truncated = True
            self.done = True
            if not self.outcome:
                self.outcome = "timeout"

    def _fallback_action(self) -> dict[str, Any] | None:
        legal = self._legal_actions()
        if not legal:
            return None
        first = legal[0]
        return dict(first)

    def _legal_actions(self) -> list[dict[str, Any]]:
        if self.player is None or self.done:
            return []
        legal: list[dict[str, Any]] = []
        if self.awaiting_replacement:
            for i, monster in enumerate(self.player.monsters):
                if not monster.is_fainted:
                    legal.append(
                        {
                            "kind": "swap",
                            "slot": i,
                            "name": monster.slug,
                        }
                    )
            return legal
        active = self._active(self.player)
        foe = self._active(self.opponent)
        if active is None or foe is None:
            return legal
        for i, tech in enumerate(active.moves.get_moves()[:TECH_SLOTS]):
            if tech.can_use(self.session, foe):
                legal.append(
                    {
                        "kind": "technique",
                        "slot": i,
                        "name": tech.slug,
                    }
                )
        for i, monster in enumerate(self.player.monsters[:PARTY_SLOTS]):
            if monster is not active and not monster.is_fainted:
                legal.append({"kind": "swap", "slot": i, "name": monster.slug})
        for i, item in enumerate(self._combat_items()[:ITEM_SLOTS]):
            target = active
            category = str(getattr(item.category, "value", item.category))
            if category == "capture" and foe is not None:
                target = foe
            if item.validate_monster(self.session, target):
                legal.append({"kind": "item", "slot": i, "name": item.slug})
        legal.append({"kind": "run"})
        return legal

    def _combat_items(self) -> list[Any]:
        items = []
        for item in self.player.items:
            menus = [
                str(getattr(state, "value", state))
                for state in (item.usable_in or [])
            ]
            if COMBAT_ITEM_MENU in menus:
                items.append(item)
        return items

    def _active(self, character: Any) -> Any | None:
        combat = self.client.combat_session
        field = combat.field_monsters.get_monsters(character)
        for monster in field:
            if not monster.is_fainted:
                return monster
        return None

    def _active_view(self, character: Any) -> dict[str, Any] | None:
        monster = self._active(character)
        if monster is None:
            return None
        return self._monster_view(monster)

    def _party_view(self, character: Any) -> list[dict[str, Any]]:
        return [self._monster_view(mon) for mon in character.monsters]

    def _monster_view(self, monster: Any) -> dict[str, Any]:
        status = monster.status.current_status
        return {
            "slug": monster.slug,
            "name": monster.name,
            "level": monster.level,
            "hp": monster.current_hp,
            "max_hp": monster.hp,
            "hp_ratio": round(float(monster.hp_ratio), 4),
            "fainted": bool(monster.is_fainted),
            "status": None if status is None else status.slug,
            "types": [ele.slug for ele in monster.types.current],
            "techniques": [
                {
                    "slot": i,
                    "slug": tech.slug,
                    "power": float(tech.power),
                    "ready": not tech.is_recharging,
                }
                for i, tech in enumerate(monster.moves.get_moves())
            ],
        }

    def _item_view(self, character: Any) -> list[dict[str, Any]]:
        return [
            {
                "slot": i,
                "slug": item.slug,
                "quantity": int(item.quantity),
            }
            for i, item in enumerate(self._combat_items())
        ]

    def _party_hp(self, character: Any) -> int:
        return sum(max(0, mon.current_hp) for mon in character.monsters)

    def _tally_damage(self, before_player: int, before_opp: int) -> None:
        after_player = self._party_hp(self.player)
        after_opp = self._party_hp(self.opponent)
        self.damage_dealt += max(0, before_opp - after_opp)
        self.damage_taken += max(0, before_player - after_player)

    def _text(
        self,
        player_active: dict[str, Any] | None,
        opponent_active: dict[str, Any] | None,
        legal: list[dict[str, Any]],
    ) -> str:
        if self.outcome:
            return "Battle over: %s." % self.outcome
        if self.awaiting_replacement:
            names = ", ".join(
                "%s slot %d" % (act["name"], act["slot"]) for act in legal
            )
            return "Your monster fainted. Send the next one: %s." % names
        mine = player_active or {}
        foe = opponent_active or {}
        moves = ", ".join(
            "%s(%d)" % (act.get("name"), act.get("slot"))
            for act in legal
            if act["kind"] == "technique"
        )
        return (
            "Turn %d. Your %s has %s/%s HP (%s). "
            "Foe %s has %s/%s HP (%s). Moves: %s."
            % (
                self.client.combat_session.turn,
                mine.get("slug", "?"),
                mine.get("hp", 0),
                mine.get("max_hp", 0),
                ",".join(mine.get("types") or []),
                foe.get("slug", "?"),
                foe.get("hp", 0),
                foe.get("max_hp", 0),
                ",".join(foe.get("types") or []),
                moves or "none",
            )
        )

    def _vector(
        self,
        player_active: dict[str, Any] | None,
        opponent_active: dict[str, Any] | None,
        player_party: list[dict[str, Any]],
        opponent_party: list[dict[str, Any]],
        left: int,
        max_turns: int,
    ) -> list[float]:
        mine = player_active or {}
        foe = opponent_active or {}
        values = [
            min(1.0, self.client.combat_session.turn / float(max_turns)),
            float(mine.get("hp_ratio") or 0.0),
            float(foe.get("hp_ratio") or 0.0),
            self._alive_ratio(player_party),
            self._alive_ratio(opponent_party),
            1.0 if self.awaiting_replacement else 0.0,
            1.0 if self.spec["combat_type"] == "monster" else 0.0,
            1.0 if mine.get("fainted") else 0.0,
            1.0 if foe.get("fainted") else 0.0,
        ]
        values.extend(self._type_bits(mine.get("types") or []))
        values.extend(self._type_bits(foe.get("types") or []))
        techs = list(mine.get("techniques") or [])
        for i in range(TECH_SLOTS):
            power = float(techs[i]["power"]) if i < len(techs) else 0.0
            values.append(max(0.0, min(1.0, power / 3.0)))
        for i in range(TECH_SLOTS):
            ready = bool(techs[i]["ready"]) if i < len(techs) else False
            values.append(1.0 if ready else 0.0)
        values.extend(self._party_hp_bits(player_party))
        values.extend(self._party_hp_bits(opponent_party))
        items = self._combat_items() if self.player is not None else []
        qty = sum(int(item.quantity) for item in items)
        values.append(max(0.0, min(1.0, qty / 5.0)))
        values.append(left / float(max_turns) if max_turns else 0.0)
        return [round(float(v), 5) for v in values]

    def _alive_ratio(self, party: list[dict[str, Any]]) -> float:
        if not party:
            return 0.0
        alive = sum(1 for mon in party if not mon["fainted"])
        return alive / float(PARTY_SLOTS)

    def _type_bits(self, types: list[str]) -> list[float]:
        have = set(types)
        return [1.0 if name in have else 0.0 for name in ELEMENTS]

    def _party_hp_bits(self, party: list[dict[str, Any]]) -> list[float]:
        bits = []
        for i in range(PARTY_SLOTS):
            if i < len(party):
                bits.append(float(party[i]["hp_ratio"]))
            else:
                bits.append(0.0)
        return bits

    def _info(self) -> dict[str, Any]:
        info = {
            "task": self.task_name,
            "reward": self.reward_name,
            "steps": self.steps,
            "seed": self.seed,
            "outcome": self.outcome,
            "backend": "tuxemon",
            "game": GAME_ID,
            "awaiting_replacement": self.awaiting_replacement,
        }
        info.update(self.last_info_extra)
        return info
