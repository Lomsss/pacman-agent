#!/usr/bin/env python3
"""Check the shared enemy tracker in my_team.py.

    python testing/check_tracker.py
"""
import importlib.util
import os
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pacman-contest", "src"))
spec = importlib.util.spec_from_file_location("my_team", os.path.join(ROOT, "my_team.py"))
team = importlib.util.module_from_spec(spec)
spec.loader.exec_module(team)
from contest.layout import get_layout  # noqa: E402

os.chdir(os.path.join(ROOT, "pacman-contest", "src", "contest"))
lay = get_layout("defaultCapture")
maze = team.Maze(lay.walls, True)
spawn = (30, 14)
me, mate = (1, 1), (1, 2)
state = SimpleNamespace(get_agent_position=lambda i: None, get_agent_distances=lambda: None,
                        get_agent_state=lambda i: SimpleNamespace(is_pacman=False))
model = team.OpponentModel(maze, spawn)

model.update(state, 1, me, mate, set(), moved=False)
assert set(model.belief) == {spawn}, "an enemy that has not moved stays where it was"
model.update(state, 1, me, mate, set(), moved=True)
assert set(model.belief) <= {spawn} | {q for q, _ in maze.edges[spawn]}
model.update(state, 1, me, mate, set(), moved=True)
assert abs(sum(model.belief.values()) - 1) < 1e-9 and abs(sum(model.pairs.values()) - 1) < 1e-9
corridor = next(p for p in maze.edges if p not in maze.home and len(maze.edges[p]) == 2)
a, b = (q for q, _ in maze.edges[corridor])
model.belief, model.pairs = {corridor: 1.0}, {(corridor, a): 1.0}
model.update(state, 1, me, mate, set(), moved=True)
assert model.belief.get(b, 0) > 0.9, "it keeps going rather than turning back"
model.pin = b
model.update(state, 1, me, mate, set(), moved=True)
assert model.belief == {b: 1.0}, "an exact inference replaces the belief"

pair = team.create_team(0, 2, True)
assert pair[0].partner is pair[1] and pair[1].partner is pair[0]
print("ok")
