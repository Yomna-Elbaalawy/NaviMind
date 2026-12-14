"""
An independent reference for the recreated route tests: plain Dijkstra
(no heuristic), with the movement rules written out again from the thesis
text instead of reusing the router's neighbour code. Only the connector
table (which stair/lift cell lands where) is shared with the router.
"""

import heapq

WALL, STAIR, LIFT = 1, 2, 3
KINDS = {"normal": {STAIR, LIFT}, "accessible": {LIFT}, "emergency": {STAIR}, "stairs_only": {STAIR}}
NO_ENTRY = {"normal": set(), "accessible": {STAIR}, "emergency": {LIFT}, "stairs_only": set()}


def shortest_cost(building, start, goals, mode="normal", blocked=None, extra_cost=None,
                  blocked_connectors=()):
    blocked = blocked or {}
    extra_cost = extra_cost or {}
    goals = {tuple(g) for g in goals}
    dist = {tuple(start): 0.0}
    pq = [(0.0, tuple(start))]
    while pq:
        d, node = heapq.heappop(pq)
        if d > dist.get(node, float("inf")):
            continue
        if node in goals:
            return d
        lvl, r, c = node
        grid = building.floors[lvl].grid
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if not (0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1]):
                continue
            v = int(grid[nr, nc])
            if v == WALL or (lvl in blocked and blocked[lvl][nr, nc]):
                continue
            if v in NO_ENTRY[mode] and (lvl, nr, nc) not in goals:
                continue
            w = 1.0 + (float(extra_cost[lvl][nr, nc]) if lvl in extra_cost else 0.0)
            if d + w < dist.get((lvl, nr, nc), float("inf")):
                dist[(lvl, nr, nc)] = d + w
                heapq.heappush(pq, (d + w, (lvl, nr, nc)))
        for dst, (tr, tc), kind, src_id, dst_id in building.transitions[lvl].get((r, c), ()):
            if kind not in KINDS[mode] or src_id in blocked_connectors or dst_id in blocked_connectors:
                continue
            if dst in blocked and blocked[dst][tr, tc]:
                continue
            w = float(building.transition_cost[kind])
            if d + w < dist.get((dst, tr, tc), float("inf")):
                dist[(dst, tr, tc)] = d + w
                heapq.heappush(pq, (d + w, (dst, tr, tc)))
    return None
