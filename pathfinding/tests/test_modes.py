import json
from pathlib import Path

import numpy as np
import pytest

from make_recreated_routes import building, corridor_point, room_point, rooms
from navimind_routing import Building, Floor
from navimind_routing.costs import add_zone_penalty, crowd_cost_from_heatmap, rect_mask

CA = Path(__file__).resolve().parents[2] / "crowd-analytics"
CFG = json.loads((CA / "server" / "floors.json").read_text())


def test_real_floors_have_matched_stairs_and_lift():
    links = {c.id: set(c.links) for c in building.connectors.values()}
    assert links["3-S1"] == {"4-S1"} and links["3-S2"] == {"4-S2"}
    assert "4-L1" in links["3-L1"]


def test_accessible_uses_lift_and_normal_uses_stairs():
    s, g = room_point(3, rooms[3][1]), room_point(4, rooms[4][3])
    normal = building.find_path(s, g, mode="normal")
    acc = building.find_path(s, g, mode="accessible")
    assert {t["kind"] for t in acc.transitions} == {"lift"}
    assert acc.cost >= normal.cost


def test_emergency_never_uses_lift():
    s, g = room_point(3, rooms[3][5]), room_point(4, rooms[4][7])  # both near the lift
    route = building.find_path(s, g, mode="emergency")
    assert {t["kind"] for t in route.transitions} == {"stairs"}


def test_evacuate_picks_nearest_exit_and_respects_closed_stairs():
    exits = [corridor_point(3, 3), corridor_point(3, 473)]
    start = room_point(4, rooms[4][1])  # west side of floor 4
    open_route = building.evacuate(start, exits)
    assert list(open_route.goal) == exits[0]
    closed = building.evacuate(start, exits, blocked_connectors=["4-S1"])
    assert all(t["connector"] != "4-S1" for t in closed.transitions)
    assert closed.cost > open_route.cost


def test_no_route_when_every_connector_closed():
    s, g = room_point(3, rooms[3][1]), room_point(4, rooms[4][3])
    assert building.find_path(s, g, mode="emergency", blocked_connectors=["3-S1", "3-S2"]) is None


def test_crowd_cost_from_crowd_analytics_heatmap():
    cfg = CFG["3"]
    seg = cfg["corridor_segments"][5]
    cost = crowd_cost_from_heatmap(cfg, corridor_items=[{"corridor_segment_id": seg["id"], "intensity": 1.0}],
                                   room_items=[{"room_id": cfg["rooms"][0]["id"], "intensity": 0.5}], weight=4)
    assert cost.shape == (cfg["rows"], cfg["cols"])
    assert cost[seg["row_start"], seg["col_start"]] == 4
    r = cfg["rooms"][0]
    assert cost[r["row_start"], r["col_start"]] == 2


def test_negative_penalty_rejected():
    with pytest.raises(ValueError):
        add_zone_penalty(np.zeros((3, 3)), 0, 1, 0, 1, -1)


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        building.find_path((3, 38, 20), (3, 38, 30), mode="teleport")


def test_thesis_heuristic_refused_for_unstacked_floors():
    with pytest.raises(ValueError):
        building.find_path((3, 38, 20), (4, 45, 30), heuristic="thesis")


def test_toy_lift_building():
    # Two 5x7 floors: stairs on the left, lift on the right.
    g = np.zeros((5, 7), dtype=np.uint8)
    g[0, :] = g[-1, :] = 1
    g[2, 0] = 2
    g[2, 6] = 3
    b = Building([Floor(0, g.copy()), Floor(1, g.copy())])
    near_lift = b.find_path((0, 2, 5), (1, 2, 5), mode="normal")
    assert near_lift.transitions[0]["kind"] == "lift"
    assert near_lift.cost == 1 + 15 + 1
    no_lift = b.find_path((0, 2, 5), (1, 2, 5), mode="emergency")
    assert no_lift.transitions[0]["kind"] == "stairs"
    assert no_lift.cost == 5 + 15 + 5
