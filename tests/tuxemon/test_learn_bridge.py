# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
import socket
import struct
import threading
import time

import pytest

from tuxemon.database.runtime import db
from tuxemon.element import Element, ElementTypesHandler
from tuxemon.learn import bootstrap
from tuxemon.learn.battle import BattleLearn
from tuxemon.learn.client import LearnClient
from tuxemon.learn.env import TuxemonLearnEnv
from tuxemon.learn.protocol import PROTOCOL
from tuxemon.learn.rewards import score
from tuxemon.learn.server import LearnServer
from tuxemon.learn.spaces import DISCRETE_N, VECTOR_NAMES
from tuxemon.shape import Shape
from tuxemon.taste import Taste
from tuxemon.terrain import Terrain
from tuxemon.weather import Weather

_CACHES = (
    (Element, "_elements"),
    (ElementTypesHandler, "_multiplier_cache"),
    (Shape, "_shapes"),
    (Taste, "_tastes"),
    (Terrain, "_terrains"),
    (Weather, "_weathers"),
)


@pytest.fixture(scope="module", autouse=True)
def _own_game_data():
    """Load the real game data for these tests, and hand back what was there.

    The bridge fills the shared database and caches. Other tests expect them
    to be empty, or leave fakes in them that would change a seeded battle.
    """
    with pytest.MonkeyPatch.context() as patch:
        for table in db.database:
            patch.setitem(db.database, table, {})
        for owner, name in _CACHES:
            patch.setattr(owner, name, {})
        patch.setattr(bootstrap, "_READY", False)
        yield


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def test_hello_names_the_protocol_and_game():
    env = BattleLearn()
    hello = env.hello()
    assert hello["protocol"] == PROTOCOL
    assert hello["backend"] == "tuxemon"
    assert hello["game"] == "tuxemon"


def test_spaces_describe_battle_actions():
    env = BattleLearn()
    spaces = env.spaces()["spaces"]
    assert spaces["action"]["discrete"]["n"] == DISCRETE_N
    assert spaces["observation"]["vector"]["shape"] == [len(VECTOR_NAMES)]


def test_reset_returns_both_sides_and_a_vector():
    env = BattleLearn()
    reply = env.reset(seed=1)
    obs = reply["obs"]
    assert reply["ok"] is True
    assert reply["done"] is False
    assert obs["player"]["active"]["hp"] > 0
    assert obs["opponent"]["active"]["hp"] > 0
    assert obs["player"]["active"]["types"]
    assert obs["player"]["active"]["techniques"]
    assert len(obs["vector"]) == len(VECTOR_NAMES)
    assert "Turn" in obs["text"]


def test_step_technique_changes_hit_points_or_ends():
    env = BattleLearn()
    env.reset(seed=2)
    before = env.observe()
    reply = env.step({"kind": "technique", "slot": 0})
    assert reply["ok"] is True
    after = reply["obs"]
    changed = (
        after["player"]["active"] is None
        or after["opponent"]["active"] is None
        or after["player"]["active"]["hp"] != before["player"]["active"]["hp"]
        or after["opponent"]["active"]["hp"]
        != before["opponent"]["active"]["hp"]
        or reply["done"]
        or reply["truncated"]
    )
    assert changed


def test_swap_puts_the_bench_monster_in_front():
    env = BattleLearn()
    env.reset(seed=3)
    reply = env.step({"kind": "swap", "slot": 1})
    assert reply["ok"] is True
    active = reply["obs"]["player"]["active"]
    assert active is not None
    assert active["slug"] == "bamboon"


def test_item_can_be_used_when_hurt():
    env = BattleLearn()
    env.reset(seed=4)
    active = env.player.monsters[0]
    active.current_hp = max(1, active.hp // 4)
    reply = env.step({"kind": "item", "item": "potion"})
    assert reply["ok"] is True
    assert reply["info"].get("illegal") is False


def test_reward_plugins_score_a_win():
    prev = {"damage_dealt": 0.0, "damage_taken": 0.0, "outcome": ""}
    won = {
        "damage_dealt": 40.0,
        "damage_taken": 10.0,
        "outcome": "won",
    }
    assert score("win_loss", prev, won) > 0
    assert score("damage", prev, won) > score("win_loss", prev, won)
    assert score("stay_put", prev, won) == 0.0
    assert score("efficiency", prev, won) < score("win_loss", prev, won)


def test_gym_style_env_reset_and_step_without_gymnasium():
    env = TuxemonLearnEnv()
    obs, info = env.reset(seed=5)
    assert len(obs) == len(VECTOR_NAMES)
    assert "obs_json" in info
    obs, reward, terminated, truncated, info = env.step(0)
    assert isinstance(reward, float)
    assert terminated in (True, False)
    assert truncated in (True, False)
    env.close()


def test_custom_reward_function_is_used():
    seen = []

    def custom(prev, obs, action):
        seen.append(action)
        return 0.25

    env = TuxemonLearnEnv(reward=custom)
    env.reset(seed=6)
    _obs, reward, _term, _trunc, _info = env.step(0)
    assert reward == 0.25
    assert seen == [0]
    env.close()


def test_greedy_episode_reaches_an_outcome():
    env = BattleLearn()
    reply = env.reset(seed=7)
    steps = 0
    while steps < 40 and not (reply.get("done") or reply.get("truncated")):
        legal = reply["obs"]["legal_actions"]
        tech = next((act for act in legal if act["kind"] == "technique"), None)
        swap = next((act for act in legal if act["kind"] == "swap"), None)
        if reply["obs"]["awaiting_replacement"] and swap:
            action = {"kind": "swap", "slot": swap["slot"]}
        elif tech:
            action = {"kind": "technique", "slot": tech["slot"]}
        elif swap:
            action = {"kind": "swap", "slot": swap["slot"]}
        else:
            action = {"kind": "run"}
        reply = env.step(action)
        assert reply["ok"] is True
        steps += 1
    assert steps > 0
    assert reply["done"] or reply["truncated"]
    assert reply["info"]["outcome"] in {
        "won",
        "lost",
        "ran",
        "timeout",
        "captured",
    }


def test_tcp_bridge_hello_reset_and_step():
    port = _free_port()
    server = LearnServer(port=port, task="starter_duel")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = None
    try:
        deadline = time.time() + 20
        last_error = None
        while time.time() < deadline:
            try:
                client = LearnClient(port=port, connect_timeout=1.0)
                break
            except Exception as exc:
                last_error = exc
                time.sleep(0.1)
        assert client is not None, last_error
        hello = client.hello()
        assert hello["protocol"] == PROTOCOL
        reset = client.reset(seed=8)
        assert reset["ok"] is True
        step = client.step(0)
        assert step["ok"] is True
        assert "obs" in step
    finally:
        if client is not None:
            client.close()
        server.stop()


def test_replacement_after_a_faint_does_not_grant_a_free_attack():
    env = BattleLearn()
    env.reset(seed=1)
    env.player.monsters[0].current_hp = 0
    env._resolve_faints()
    env._after_turn_field()
    bench = env.player.monsters[1]
    before = bench.current_hp
    reply = env.step({"kind": "swap", "slot": 1})
    assert reply["ok"] is True
    assert reply["obs"]["player"]["active"]["slug"] == "bamboon"
    assert bench.current_hp == before
    env.close()


def test_closing_an_env_unsubscribes_swap_handlers():
    first = TuxemonLearnEnv()
    first.reset(seed=1)
    first.close()
    second = TuxemonLearnEnv()
    second.reset(seed=2)
    second.step({"kind": "swap", "slot": 1})
    field = second.battle.client.combat_session.field_monsters.get_monsters(
        second.battle.player
    )
    assert [monster.slug for monster in field] == ["bamboon"]
    second.close()


def test_successful_capture_ends_the_wild_battle():
    from unittest.mock import patch

    env = BattleLearn(task="wild_rockitten")
    env.reset(seed=1, task="wild_rockitten")
    with patch("tuxemon.formula.capture", return_value=(True, 1)):
        reply = env.step({"kind": "item", "item": "tuxeball"})
    assert reply["ok"] is True
    assert reply["done"] is True
    assert reply["info"]["outcome"] == "captured"
    assert not env.opponent.monsters
    env.close()


def test_numpy_scalar_action_is_accepted():
    import numpy as np

    env = TuxemonLearnEnv()
    env.reset(seed=1)
    _obs, reward, terminated, truncated, info = env.step(np.int64(0))
    assert isinstance(reward, float)
    assert terminated in (True, False)
    assert truncated in (True, False)
    assert info["obs_json"]["turn"] >= 1
    env.close()


def test_reset_keeps_the_configured_reward():
    env = BattleLearn(reward="damage")
    reply = env.reset(seed=1)
    assert env.reward_name == "damage"
    assert reply["info"]["reward"] == "damage"
    env.close()


def test_invalid_seed_returns_an_error_and_keeps_the_server_alive():
    env = BattleLearn()
    reply = env.handle({"cmd": "reset", "seed": "invalid"})
    assert reply["ok"] is False
    assert reply["error"]["code"] == "bad_seed"

    port = _free_port()
    server = LearnServer(port=port, task="starter_duel")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = None
    try:
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                client = LearnClient(port=port, connect_timeout=1.0)
                break
            except Exception:
                time.sleep(0.1)
        assert client is not None
        bad = client.reset(seed="invalid")
        assert bad["ok"] is False
        good = client.reset(seed=3)
        assert good["ok"] is True
    finally:
        if client is not None:
            client.close()
        server.stop()


def test_active_effects_do_not_accumulate_across_episodes():
    env = BattleLearn()
    env.reset(seed=1)
    env.step(0)
    env.step(0)
    manager = env.client.active_effect_manager
    env.reset(seed=2)
    assert manager.active_techniques == []
    assert manager.active_items == []
    assert manager.active_statuses == []
    env.step(0)
    env.close()
    assert manager.active_techniques == []
    assert manager.active_items == []
    assert manager.active_statuses == []


def test_dropped_client_does_not_stop_the_server():
    port = _free_port()
    server = LearnServer(port=port, task="starter_duel")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = None
    try:
        dropped = None
        deadline = time.time() + 20
        while dropped is None and time.time() < deadline:
            try:
                dropped = socket.create_connection(
                    ("127.0.0.1", port), timeout=5
                )
            except OSError:
                time.sleep(0.1)
        assert dropped is not None
        # Linger 0 makes close() send a TCP reset instead of a clean goodbye.
        dropped.setsockopt(
            socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
        )
        dropped.sendall(b'{"cmd":"hello"}\n')
        assert dropped.recv(4096)
        dropped.close()

        client = LearnClient(port=port, connect_timeout=5.0)
        assert client.hello()["protocol"] == PROTOCOL
        assert thread.is_alive()
    finally:
        if client is not None:
            client.close()
        server.stop()
