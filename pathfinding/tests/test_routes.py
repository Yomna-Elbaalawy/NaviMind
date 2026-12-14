"""
50 recreated routes on the real floors 3 and 4 (see make_recreated_routes.py).
Each A* route must cost exactly what the independent Dijkstra reference found,
be a valid walk on the grids, and respect its mode.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from make_recreated_routes import arrays, building
from navimind_routing.building import LIFT, STAIR, WALL

DATA = json.loads((Path(__file__).parent / "data" / "recreated_routes.json").read_text())
CASES = DATA["cases"]


def test_there_are_fifty_cases():
    assert len(CASES) == 50
    assert {c["category"] for c in CASES} == {
        "single-floor", "multi-floor", "accessible", "emergency", "crowd", "blocked"}


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_route(case):
    blocked, extra = arrays(case)
    route = building.find_path(case["start"], case["goals"], mode=case["mode"], blocked=blocked,
                               extra_cost=extra,
                               blocked_connectors=case.get("blocked_connectors", ()))
    assert route is not None
    assert route.cost == pytest.approx(case["expected_cost"])
    assert list(route.path[0]) == case["start"]
    assert list(route.goal) in case["goals"]

    goals = {tuple(g) for g in case["goals"]}
    for a, b in zip(route.path, route.path[1:]):
        if a[0] == b[0]:
            assert abs(a[1] - b[1]) + abs(a[2] - b[2]) == 1  # 4-connected step
    for i, (lvl, r, c) in enumerate(route.path):
        v = building.floors[lvl].grid[r, c]
        assert v != WALL
        if lvl in blocked:
            assert not blocked[lvl][r, c]
        if i > 0 and (lvl, r, c) not in goals:
            if case["mode"] == "accessible":
                assert v != STAIR
            if case["mode"] == "emergency":
                assert v != LIFT

    kinds = {t["kind"] for t in route.transitions}
    used = {t["connector"] for t in route.transitions} | {t["landing_connector"] for t in route.transitions}
    if case["category"] == "single-floor":
        assert route.transitions == []
    if case["category"] == "multi-floor":
        assert len(route.transitions) >= 1
    if case["mode"] == "accessible":
        assert kinds <= {"lift"}
    if case["mode"] == "emergency":
        assert kinds <= {"stairs"}
        assert not used & set(case.get("blocked_connectors", []))


def test_closed_corridor_slice_costs_a_detour():
    case = next(c for c in CASES if "detour around it" in c["note"])
    blocked, _ = arrays(case)
    detour = building.find_path(case["start"], case["goals"], blocked=blocked)
    direct = building.find_path(case["start"], case["goals"])
    assert detour.cost > direct.cost
    assert not any(blocked[3][r, c] for lvl, r, c in detour.path if lvl == 3)


def test_crowded_half_is_avoided_when_free_half_exists():
    case = next(c for c in CASES if "upper half" in c["note"])
    _, extra = arrays(case)
    route = building.find_path(case["start"], case["goals"], extra_cost=extra)
    assert all(extra[3][r, c] == 0 for lvl, r, c in route.path if lvl == 3)
