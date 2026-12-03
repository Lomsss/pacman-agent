#!/usr/bin/env python3
"""Check that a raider dithering in front of a guard walks home-side to a far door, then locks food behind it.

    python testing/check_roam.py
"""
import importlib.util
import os
import sys
from collections import deque
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pacman-contest", "src"))
spec = importlib.util.spec_from_file_location("my_team", os.path.join(ROOT, "my_team.py"))
team = importlib.util.module_from_spec(spec)
spec.loader.exec_module(team)
from contest.layout import get_layout  # noqa: E402

os.chdir(os.path.join(ROOT, "pacman-contest", "src", "contest"))
for red in (True, False):
    lay = get_layout("defaultCapture")
    maze = team.Maze(lay.walls, red)
    p = maze.doors[0]
    guard = next(q for q, _ in maze.edges[p] if q not in maze.home)
    food = [f for f in lay.food.as_list() if f not in maze.home]
    agent = SimpleNamespace(maze=maze, dist=maze.dist, roam=None, stall=team.ROAM_STALL, trail=deque([p] * 16),
                            tried=deque(maxlen=team.ROAM_TRIED), commit=None, taboo={}, lock_goal=None, lock=0)
    legal = {a for q in maze.edges for _, a in maze.edges[q]}

    agent.stall = team.ROAM_STALL - 1
    assert team.CapturePlayer.roaming(agent, p, food, [(guard, 0)], legal) is None
    agent.stall = team.ROAM_STALL
    for _ in range(200):
        step = team.CapturePlayer.roaming(agent, p, food, [(guard, 0)], legal)
        if step is None:
            break
        door, p = agent.roam, next(q for q, a in maze.edges[p] if a == step)
        assert p in maze.home
    assert p == door != maze.doors[0] and agent.roam is None
    assert agent.lock_goal in food and agent.lock > 0 and agent.stall == 0
print("ok")
