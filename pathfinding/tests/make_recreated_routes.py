"""
Builds tests/data/recreated_routes.json: 50 start/goal cases on the real
floors 3 and 4, in the spirit of the thesis's 50 hand-curated routes
(Section 6.5). These are a RECREATION, not the original test set, which is not
available. Expected costs come from the independent Dijkstra reference in
reference_dijkstra.py, not from the A* under test.

    python tests/make_recreated_routes.py
"""

import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from navimind_routing import load_navimind_building  # noqa: E402
from reference_dijkstra import shortest_cost  # noqa: E402

CA = HERE.parents[1] / "crowd-analytics"
building = load_navimind_building(CA)
floors_cfg = json.loads((CA / "server" / "floors.json").read_text())
rng = random.Random(2026)


def snap(level, r, c):
    """Nearest walkable, non-connector cell to (r, c)."""
    g = building.floors[level].grid
    cells = np.argwhere(g == 0)
    d = (cells[:, 0] - r) ** 2 + (cells[:, 1] - c) ** 2
    rr, cc = cells[int(np.argmin(d))]
    return [level, int(rr), int(cc)]


def room_point(level, room):
    return snap(level, (room["row_start"] + room["row_end"]) // 2,
                (room["col_start"] + room["col_end"]) // 2)


def corridor_point(level, col):
    r0, r1 = floors_cfg[str(level)]["corridor_rows"]
    return snap(level, (r0 + r1) // 2, col)


rooms = {lvl: floors_cfg[str(lvl)]["rooms"] for lvl in (3, 4)}
cases = []


def add(category, start, goals, mode="normal", note="", **extra):
    cases.append({"id": f"R{len(cases) + 1:02d}", "category": category, "mode": mode,
                  "start": start, "goals": goals, "note": note, **extra})


# 1) single floor, floor 3 and floor 4 (room <-> room, corridor <-> room)
for lvl, n in ((3, 12), (4, 10)):
    for _ in range(n):
        a, b = rng.sample(rooms[lvl], 2)
        if rng.random() < 0.3:
            add("single-floor", corridor_point(lvl, rng.randint(5, 470)), [room_point(lvl, b)],
                note=f"corridor to room {b['id']}")
        else:
            add("single-floor", room_point(lvl, a), [room_point(lvl, b)],
                note=f"room {a['id']} to room {b['id']}")

# 2) multi-floor, normal mode
for _ in range(10):
    s_lvl = rng.choice((3, 4)); g_lvl = 7 - s_lvl
    a = rng.choice(rooms[s_lvl]); b = rng.choice(rooms[g_lvl])
    add("multi-floor", room_point(s_lvl, a), [room_point(g_lvl, b)],
        note=f"room {a['id']} to room {b['id']}")

# 3) accessibility: lift only
for _ in range(8):
    s_lvl = rng.choice((3, 4)); g_lvl = 7 - s_lvl
    a = rng.choice(rooms[s_lvl]); b = rng.choice(rooms[g_lvl])
    add("accessible", room_point(s_lvl, a), [room_point(g_lvl, b)], mode="accessible",
        note=f"wheelchair user, room {a['id']} to room {b['id']}")

# 4) emergency: stairs only, lifts forbidden, closed staircases, nearest exit
exits = [corridor_point(3, 3), corridor_point(3, 473)]  # ASSUMED exits at both corridor ends of floor 3
for start_room, closed in ((rooms[4][2], ["4-S1", "3-S1"]), (rooms[4][-2], ["4-S2", "3-S2"]),
                           (rooms[4][6], []), (rooms[3][4], ["3-S2"]), (rooms[4][9], ["4-S1"])):
    add("emergency", room_point(4 if start_room in rooms[4] else 3, start_room), exits, mode="emergency",
        blocked_connectors=closed,
        note=f"evacuate from room {start_room['id']} to the nearest exit, closed: {closed or 'none'}")

# 5) crowd penalties and blocked areas
r3 = floors_cfg["3"]["corridor_rows"]; r4 = floors_cfg["4"]["corridor_rows"]
add("crowd", corridor_point(3, 40), [corridor_point(3, 440)],
    crowd_zones=[{"level": 3, "rows": [r3[0], r3[0] + 6], "cols": [100, 350], "penalty": 5}],
    note="upper half of floor-3 corridor crowded")
add("crowd", room_point(3, rooms[3][0]), [room_point(3, rooms[3][-1])],
    crowd_zones=[{"level": 3, "rows": [r3[0], r3[1]], "cols": [200, 260], "penalty": 3}],
    note="whole corridor slice crowded, no way round on this floor")
add("blocked", corridor_point(3, 40), [corridor_point(3, 440)],
    blocked_zones=[{"level": 3, "rows": [r3[0], r3[1]], "cols": [240, 244]}],
    note="floor-3 corridor slice closed: detour around it")
add("blocked", room_point(4, rooms[4][0]), [room_point(4, rooms[4][-1])],
    blocked_zones=[{"level": 4, "rows": [r4[0], r4[0] + 7], "cols": [150, 300]}],
    note="part of floor-4 corridor closed")
add("blocked", room_point(3, rooms[3][1]), [room_point(4, rooms[4][5])], mode="accessible",
    blocked_zones=[{"level": 4, "rows": [r4[0], r4[1]], "cols": [300, 304]}],
    note="accessible route with a closed corridor section on floor 4")

assert len(cases) == 50, len(cases)


def arrays(case):
    blocked, extra = {}, {}
    for z in case.get("blocked_zones", []):
        m = blocked.setdefault(z["level"], np.zeros(building.floors[z["level"]].grid.shape, bool))
        m[z["rows"][0]:z["rows"][1] + 1, z["cols"][0]:z["cols"][1] + 1] = True
    for z in case.get("crowd_zones", []):
        a = extra.setdefault(z["level"], np.zeros(building.floors[z["level"]].grid.shape))
        a[z["rows"][0]:z["rows"][1] + 1, z["cols"][0]:z["cols"][1] + 1] += z["penalty"]
    return blocked, extra


if __name__ == "__main__":
    for case in cases:
        blocked, extra = arrays(case)
        cost = shortest_cost(building, case["start"], case["goals"], case["mode"], blocked, extra,
                             case.get("blocked_connectors", ()))
        assert cost is not None, case
        case["expected_cost"] = cost
        print(case["id"], case["category"], case["mode"], cost)
    out = {
        "description": "Recreated test routes (NOT the original 50 hand-curated routes of thesis "
                       "Section 6.5, which are not available). Expected costs computed with an "
                       "independent Dijkstra search (tests/reference_dijkstra.py). Exits used in the "
                       "emergency cases are assumed points at both ends of the floor-3 corridor.",
        "cases": cases,
    }
    (HERE / "data" / "recreated_routes.json").write_text(json.dumps(out, indent=1) + "\n")
