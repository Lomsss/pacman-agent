#!/usr/bin/env python3
"""Check the learned policy in my_team.py: weight decoding, inputs, legality and the fallback to the engine.

    python testing/check_policy.py
"""
import base64
import contextlib
import importlib.util
import io
import math
import os
import struct
import sys
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pacman-contest", "src"))
spec = importlib.util.spec_from_file_location("my_team", os.path.join(ROOT, "my_team.py"))
team = importlib.util.module_from_spec(spec)
spec.loader.exec_module(team)
os.chdir(os.path.join(ROOT, "pacman-contest", "src", "contest"))
from contest.capture import GameState  # noqa: E402
from contest.layout import Layout, get_layout  # noqa: E402
from contest.maze_generator import generate_maze  # noqa: E402

# A network with known weights: 2 shared inputs, 3 step inputs, layers of 2 and 1, weights in thousandths.
numbers = [1000, 0, 0, 1000, 1000, 0, 0, 0, -1000, 0, 0, 500, 1000, 1000, -500, 2000]
raw = struct.pack("<4H7f", 2, 3, 2, 1, *[0.001] * 6, 3.0) + struct.pack("<16h", *numbers)
tiny = team.Policy(base64.b85encode(zlib.compress(raw)).decode())
assert abs(tiny.scores([1, 2], [[0.5, 4, 1]])[0] - 5) < 1e-4, "decoded weights or the forward pass are wrong"

calls = []
inputs = team.CapturePlayer.features


def checked(self, *args):
    shared, steps = inputs(self, *args)
    for row, width in [(shared, len(team.POLICY.wg[0]))] + [(x, len(team.POLICY.wa[0])) for x in steps]:
        assert len(row) == width and all(math.isfinite(v) for v in row)
    calls.append(len(steps))  # choose_action swallows errors, so a missing call means one
    return shared, steps


team.CapturePlayer.features = checked
for seed in (7, 8):
    with contextlib.redirect_stdout(io.StringIO()):
        lay = Layout("RANDOM%d" % seed, generate_maze(seed).split("\n"))
    state = GameState()
    state.initialize(lay, 4)
    state.data.timeleft = 1200
    red, blue = team.create_team(0, 2, True), team.create_team(1, 3, False)
    agents = [red[0], blue[0], red[1], blue[1]]
    for i, agent in enumerate(agents):
        agent.register_initial_state(state.make_observation(i))
        assert agent.trained
    calls.clear()
    for move in range(400):
        i = move % 4
        seen = state.make_observation(i)
        action = agents[i].get_action(seen)
        assert action in state.get_legal_actions(i)
        state = state.generate_successor(i, action)
    assert len(calls) == 400, f"{400 - len(calls)} moves fell back to the engine on RANDOM{seed}"
    moved = [state.get_agent_position(i) != state.get_initial_agent_position(i) for i in range(4)]
    assert all(moved), "an agent never left its start square"

state = GameState()
state.initialize(get_layout("defaultCapture"), 4)
agent = team.create_team(0, 2, True)[0]
agent.register_initial_state(state.make_observation(0))
assert not agent.trained, "the policy only plays the contest's 34 x 18 boards"
agent, seen = agents[0], agents[0].get_current_observation()
agent.engine_action = lambda _: "planned"
agent.features = lambda *args: 1 / 0
assert agent.choose_action(seen) == "planned", "an error in the policy plays the engine's move"
agent.trained, agent.features = False, None
assert agent.choose_action(seen) == "planned", "boards the policy was not trained for play the engine's move"
print("ok")
