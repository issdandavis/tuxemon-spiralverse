# Learn bridge: train and play Tuxemon battles with any AI

This is the game's machine-learning door. A client reads the battle, sends
an action, and gets an observation, a reward, and whether the episode is
over. The normal game is unchanged unless the learn bridge is started.

## Protocol (`whbt-learn/1`)

One JSON object per line, UTF-8, TCP on **127.0.0.1 only**. Default port
**8870**. This is the same envelope as the Harbor End learn bridge: `hello`,
`spaces`, `reset`, `step`, `observe`, `close`. The Python `LearnClient`
from that project can connect here unchanged. `hello` reports
`"game": "tuxemon"` so a shared client can switch observation handling.

| cmd | what it does |
|---|---|
| `hello` | protocol, backend (`tuxemon`), game id, task, reward name |
| `spaces` | observation and action spaces |
| `reset` | `{seed, task?, reward?}` starts an episode; reply has `obs` |
| `step` | `{action}` plays one decision; reply has `obs`, `reward`, `done`, `truncated`, `info` |
| `observe` | current observation, no step |
| `close` | hang up |

Action, any of:

- `0`..`14` discrete: techniques 0-3, swap slots 4-9, items 10-13, run 14
- `{"discrete": n}`
- `{"kind": "technique", "slot": 0}`
- `{"kind": "swap", "slot": 1}`
- `{"kind": "item", "slot": 0}` or `{"kind": "item", "item": "potion"}`
- `{"kind": "run"}`

Observation always includes `vector` (floats for a net), `text` (one
English line for an LLM), both parties, HP, status, types, techniques,
items, legal actions, and the turn.

## Episode

One episode is one battle. `reset` builds a fresh matchup, sends out the
leads, and waits for the first decision. Each `step` applies the player's
technique, swap, item, or run; the opponent uses Tuxemon's battle AI; the
turn resolves with the real combat formulas. If the player's monster
faints and a teammate remains, the next observation asks for a
replacement. The episode ends on a win, a loss, a successful run, or the
matchup's turn limit (`truncated`).

Matchups (`task=`): `starter_duel`, `wild_rockitten`, `team_clash`.

## Reward

Write rewards in **`tuxemon/learn/rewards.py`**. Built-in names:
`win_loss`, `damage`, `efficiency`, `stay_put`. Pass `reward=` to `reset`
or to `TuxemonLearnEnv`. A Python callable also works on the env:
`TuxemonLearnEnv(reward=my_fn)`.

## Windows, your machines

Python 3.10 or newer. From the repository root, after
`py -3 -m pip install -U -r requirements.txt`:

```
py -3 -m tuxemon.learn --port 8870 --task starter_duel
```

Or:

```
py -3 run_tuxemon.py --learn-bridge --learn-port 8870
```

In another terminal:

```
py -3 -m tuxemon.learn.examples.random_battle --port 8870
py -3 -m tuxemon.learn.examples.greedy_battle --port 8870
py -3 -m tuxemon.learn.examples.llm_battle --port 8870
```

The examples can also run with no server: they use the battle in-process.

Gymnasium is optional: `pip install gymnasium`. Without it,
`TuxemonLearnEnv` still has `reset` and `step`. Numpy is optional too;
without it the env returns a plain list vector.

```
from tuxemon.learn.env import TuxemonLearnEnv
env = TuxemonLearnEnv()
obs, info = env.reset(seed=1)
obs, reward, terminated, truncated, info = env.step(0)  # technique slot 0
```

A custom PyTorch net reads `obs` (the vector) and returns an action. An
LLM reads `info["obs_json"]["text"]` or the JSON observation and answers
with one action object.

Starting `run_tuxemon.py` with no `--learn-bridge` flag does not open the
learn port.

## Check

```
python -m pytest tests/tuxemon/test_learn_bridge.py
python -m tuxemon.learn.examples.greedy_battle
```
