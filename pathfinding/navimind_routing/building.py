"""
Multi-floor routing as described in thesis Sections 3.10.3, 5.8 and 6.5.

What this adds on top of the original notebook planner:

* **Separate floor grids.** Floors no longer have to be copies of each other.
  Each floor has its own grid, cell size and an alignment origin, and
  staircases/lifts are matched between adjacent floors "by their aligned
  positions" (thesis 3.10.3): connected components of stair cells (code 2) and
  lift cells (code 3) are labelled per floor, and a component is linked to the
  same-type component on the next floor whose centroid is closest in metres.
* **Navigation modes** (thesis 3.10.3 and 6.5):
    - ``normal``      stairs and lifts may be used,
    - ``accessible``  lifts only; stair areas are never entered (wheelchair users),
    - ``emergency``   stairs only; lifts are forbidden,
    - ``stairs_only`` the original notebook rules (stairs connect floors, lift
      cells are plain walkable cells), kept for regression tests.
* **Cost surface** (thesis 5.8 and 6.5): per-floor ``blocked`` masks make cells
  impassable, ``extra_cost`` arrays add a non-negative penalty for entering
  crowded cells, and ``blocked_connectors`` closes specific staircases or lifts
  (the "blocked POIs" of an emergency alert).
* **Several goals.** ``find_path`` accepts a list of goals and returns the
  cheapest one, which is how an evacuation route to the nearest exit or
  gathering point is computed.

The search itself is the same A* as the notebook: 4-connected moves, cost 1
per step, a vertical transition cost of 15, and the heuristic
``|dr| + |dc| + 10 * |floor difference|``. When floors are not stacked
cell-for-cell (different shapes or origins), raw grid coordinates cannot be
compared across floors, so a different admissible heuristic is used for
off-goal floors (see ``_heuristic``). Extra costs are never negative, so A*
still returns the optimal route.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq

import numpy as np
from scipy.ndimage import distance_transform_cdt, label

WALKABLE, WALL, STAIR, LIFT = 0, 1, 2, 3

STAIR_TRANSITION_COST = 15  # thesis 3.10.3: 15 cells, about 3 m of walking
# The thesis does not give a lift cost. Using the stair value keeps the
# floor penalty (10) admissible; change it if you have a measured value.
LIFT_TRANSITION_COST = 15
FLOOR_HEURISTIC_PENALTY = 10  # thesis 3.10.3

MODES = {
    "normal": {STAIR, LIFT},
    "accessible": {LIFT},
    "emergency": {STAIR},
    # The original notebook's rules: stairs connect floors, lift cells are
    # ordinary walkable cells. Used by the regression tests.
    "stairs_only": {STAIR},
}
# Connector cells a mode may not walk through on the floor itself.
_FORBIDDEN_CELLS = {
    "normal": set(),
    "accessible": {STAIR},
    "emergency": {LIFT},
    "stairs_only": set(),
}
_MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]


@dataclass
class Floor:
    """One floor: its occupancy grid and how it lines up with the others.

    ``origin`` is the (row, col) cell that sits over the same physical point on
    every floor. ``meters_per_cell`` converts cells to metres.
    """

    level: int
    grid: np.ndarray
    meters_per_cell: float = 0.2
    origin: tuple[float, float] = (0.0, 0.0)

    def to_meters(self, r: float, c: float) -> tuple[float, float]:
        return ((r - self.origin[0]) * self.meters_per_cell,
                (c - self.origin[1]) * self.meters_per_cell)

    def to_cell(self, y: float, x: float) -> tuple[float, float]:
        return (y / self.meters_per_cell + self.origin[0],
                x / self.meters_per_cell + self.origin[1])


@dataclass
class Connector:
    """A staircase or lift on one floor (one connected component of cells)."""

    id: str
    level: int
    kind: int  # STAIR or LIFT
    cells: np.ndarray  # (N, 2) array of (row, col)
    centroid_m: tuple[float, float]
    links: list[str] = field(default_factory=list)


@dataclass
class Route:
    path: list[tuple[int, int, int]]
    cost: float
    goal: tuple[int, int, int]
    transitions: list[dict]
    length_m: float

    @property
    def floors(self) -> list[int]:
        out = []
        for level, _, _ in self.path:
            if not out or out[-1] != level:
                out.append(level)
        return out


class Building:
    def __init__(self, floors: list[Floor], match_tolerance_m: float = 6.0,
                 stair_cost: float = STAIR_TRANSITION_COST,
                 lift_cost: float = LIFT_TRANSITION_COST):
        self.floors = {f.level: f for f in sorted(floors, key=lambda f: f.level)}
        self.levels = list(self.floors)
        self.index = {lvl: i for i, lvl in enumerate(self.levels)}
        self.transition_cost = {STAIR: stair_cost, LIFT: lift_cost}
        self.connectors: dict[str, Connector] = {}
        self.cell_connector: dict[int, dict[tuple[int, int], str]] = {}
        self._label_connectors()
        self._match_connectors(match_tolerance_m)
        self._build_transitions()
        self._dist_cache: dict = {}

    # ── Preprocessing ───────────────────────────────────────────────────────
    def _label_connectors(self) -> None:
        for level, floor in self.floors.items():
            self.cell_connector[level] = {}
            for kind, name in ((STAIR, "S"), (LIFT, "L")):
                labeled, num = label(floor.grid == kind)
                for k in range(1, num + 1):
                    cells = np.argwhere(labeled == k)
                    cid = f"{level}-{name}{k}"
                    cy, cx = cells.mean(axis=0)
                    self.connectors[cid] = Connector(
                        cid, level, kind, cells, floor.to_meters(cy, cx))
                    for r, c in cells:
                        self.cell_connector[level][(int(r), int(c))] = cid

    def _match_connectors(self, tol_m: float) -> None:
        for a, b in zip(self.levels, self.levels[1:]):
            for src_level, dst_level in ((a, b), (b, a)):
                for con in self._on(src_level):
                    best, best_d = None, None
                    for other in self._on(dst_level):
                        if other.kind != con.kind:
                            continue
                        d = float(np.hypot(con.centroid_m[0] - other.centroid_m[0],
                                           con.centroid_m[1] - other.centroid_m[1]))
                        if d <= tol_m and (best_d is None or d < best_d):
                            best, best_d = other, d
                    if best is not None and best.id not in con.links:
                        con.links.append(best.id)
        # A link found from either side works in both directions.
        for con in list(self.connectors.values()):
            for link_id in con.links:
                other = self.connectors[link_id]
                if con.id not in other.links:
                    other.links.append(con.id)

    def _build_transitions(self) -> None:
        """For every connector cell, the landing cell on each linked floor.

        The landing is the cell at the same aligned position (identical to the
        notebook's "same (r, c)" when floors are stacked cell-for-cell), snapped
        to the nearest cell of the linked connector when it falls outside it.
        """
        self.transitions: dict[int, dict[tuple[int, int], list]] = {
            lvl: {} for lvl in self.levels}
        for con in self.connectors.values():
            src = self.floors[con.level]
            for link_id in con.links:
                dst_con = self.connectors[link_id]
                dst = self.floors[dst_con.level]
                cell_set = {tuple(map(int, rc)) for rc in dst_con.cells}
                for r, c in con.cells:
                    tr, tc = dst.to_cell(*src.to_meters(r, c))
                    land = (int(round(tr)), int(round(tc)))
                    if land not in cell_set:
                        d = (dst_con.cells[:, 0] - tr) ** 2 + (dst_con.cells[:, 1] - tc) ** 2
                        land = tuple(map(int, dst_con.cells[int(np.argmin(d))]))
                    self.transitions[con.level].setdefault((int(r), int(c)), []).append(
                        (dst_con.level, land, con.kind, con.id, dst_con.id))
        for lvl in self.levels:  # keep the notebook's order: lower floors first
            for key in self.transitions[lvl]:
                self.transitions[lvl][key].sort(key=lambda t: self.index[t[0]])

    def _on(self, level: int) -> list[Connector]:
        return [c for c in self.connectors.values() if c.level == level]

    @property
    def stacked(self) -> bool:
        """True when every floor has the same shape, cell size and origin."""
        fs = list(self.floors.values())
        return all(f.grid.shape == fs[0].grid.shape and f.origin == fs[0].origin
                   and f.meters_per_cell == fs[0].meters_per_cell for f in fs)

    # ── Search ──────────────────────────────────────────────────────────────
    def find_path(self, start, goals, mode: str = "normal", blocked=None,
                  extra_cost=None, blocked_connectors=(), heuristic: str = "auto"):
        """Cheapest route from ``start`` to the nearest of ``goals``.

        start, goals: ``(level, row, col)``; ``goals`` may be one tuple or a list.
        blocked:      {level: bool array} of impassable cells.
        extra_cost:   {level: float array >= 0} added when a cell is entered.
        blocked_connectors: connector ids (see ``self.connectors``) that are closed.
        heuristic:    "thesis" (Manhattan + 10 per floor, needs stacked floors),
                      "aligned" (admissible for any alignment) or "auto".
        Returns a ``Route`` or None.
        """
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; use one of {sorted(MODES)}")
        goals = [goals] if isinstance(goals[0], (int, np.integer)) else list(goals)
        goals = [tuple(map(int, g)) for g in goals]
        start = tuple(map(int, start))
        goal_set = set(goals)
        blocked = blocked or {}
        extra_cost = extra_cost or {}
        blocked_connectors = set(blocked_connectors)
        if heuristic == "auto":
            heuristic = "thesis" if self.stacked else "aligned"
        if heuristic == "thesis" and not self.stacked:
            raise ValueError("the thesis heuristic needs floors stacked cell-for-cell")
        allowed_kinds = MODES[mode]
        forbidden = _FORBIDDEN_CELLS[mode]
        h = self._heuristic(goals, heuristic, mode, blocked_connectors)

        open_set = [(0, start)]
        came_from = {}
        g_score = {start: 0}
        via = {}

        while open_set:
            _, current = heapq.heappop(open_set)
            if current in goal_set:
                return self._make_route(start, current, came_from, via, g_score[current])

            level, r, c = current
            grid = self.floors[level].grid
            blk = blocked.get(level)
            extra = extra_cost.get(level)

            nbrs = []
            for dr, dc in _MOVES:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1]):
                    continue
                val = grid[nr, nc]
                if val == WALL:
                    continue
                if blk is not None and blk[nr, nc]:
                    continue
                if val in forbidden and (level, nr, nc) not in goal_set:
                    continue
                step = 1 if extra is None else 1 + float(extra[nr, nc])
                nbrs.append(((level, nr, nc), step, None))

            for dst_level, (tr, tc), kind, src_id, dst_id in self.transitions[level].get((r, c), ()):
                if kind not in allowed_kinds:
                    continue
                if src_id in blocked_connectors or dst_id in blocked_connectors:
                    continue
                dblk = blocked.get(dst_level)
                if dblk is not None and dblk[tr, tc]:
                    continue
                nbrs.append(((dst_level, tr, tc), self.transition_cost[kind],
                             {"from": level, "to": dst_level, "kind": "stairs" if kind == STAIR else "lift",
                              "connector": src_id, "landing_connector": dst_id}))

            for nxt, cost, info in nbrs:
                new_g = g_score[current] + cost
                if nxt not in g_score or new_g < g_score[nxt]:
                    g_score[nxt] = new_g
                    heapq.heappush(open_set, (new_g + h(nxt), nxt))
                    came_from[nxt] = current
                    if info is not None:
                        via[nxt] = info
                    else:
                        via.pop(nxt, None)
        return None

    def evacuate(self, start, exits, blocked_connectors=(), **kwargs):
        """Emergency route (stairs only, lifts forbidden) to the nearest exit or gathering point."""
        return self.find_path(start, exits, mode="emergency",
                              blocked_connectors=blocked_connectors, **kwargs)

    # ── Helpers ─────────────────────────────────────────────────────────────
    def _heuristic(self, goals, kind, mode, blocked_connectors):
        if kind == "thesis":
            def h(n):
                return min(abs(n[1] - g[1]) + abs(n[2] - g[2])
                           + FLOOR_HEURISTIC_PENALTY * abs(self.index[n[0]] - self.index[g[0]])
                           for g in goals)
            return h

        allowed = MODES[mode]
        penalty = min([FLOOR_HEURISTIC_PENALTY] + [self.transition_cost[k] for k in allowed])
        dist = {lvl: self._connector_distance(lvl, mode, frozenset(blocked_connectors))
                for lvl in self.levels}

        def h(n):
            best = None
            for g in goals:
                if n[0] == g[0]:
                    v = abs(n[1] - g[1]) + abs(n[2] - g[2])
                else:
                    # Must walk at least to the nearest usable connector cell
                    # (Manhattan, walls ignored) and pay >= penalty per floor.
                    v = dist[n[0]][n[1], n[2]] + penalty * abs(self.index[n[0]] - self.index[g[0]])
                best = v if best is None or v < best else best
            return best
        return h

    def _connector_distance(self, level, mode, blocked_connectors):
        key = (level, mode, blocked_connectors)
        if key not in self._dist_cache:
            grid = self.floors[level].grid
            usable = np.zeros(grid.shape, dtype=bool)
            for con in self._on(level):
                if con.kind in MODES[mode] and con.links and con.id not in blocked_connectors:
                    usable[con.cells[:, 0], con.cells[:, 1]] = True
            if usable.any():
                d = distance_transform_cdt(~usable, metric="taxicab").astype(float)
            else:
                d = np.full(grid.shape, np.inf)
            self._dist_cache[key] = d
        return self._dist_cache[key]

    def _make_route(self, start, end, came_from, via, cost):
        path = []
        cur = end
        while cur in came_from:
            path.append(cur)
            cur = came_from[cur]
        path.append(start)
        path.reverse()
        transitions = [via[n] for n in path[1:] if n in via]
        length = 0.0
        for a, b in zip(path, path[1:]):
            if a[0] == b[0]:
                length += self.floors[a[0]].meters_per_cell
        return Route(path=path, cost=cost, goal=end, transitions=transitions, length_m=length)


def load_navimind_building(crowd_analytics_dir, **kwargs) -> Building:
    """The real floors 3 and 4, from the crowd-analytics folder of this repo.

    Uses ``maps/floor_*_grid.npy`` and the per-floor ``meters_per_cell`` and
    corridor rows in ``server/floors.json``. The floors are aligned on the
    start of the main corridor (row) and the west end of the building
    (column 0); both grids span the same measured 93 m length.
    """
    import json
    from pathlib import Path

    root = Path(crowd_analytics_dir)
    cfg = json.loads((root / "server" / "floors.json").read_text())
    floors = []
    for key, fc in sorted(cfg.items(), key=lambda kv: int(kv[0])):
        grid = np.load(root / "maps" / f"floor_{key}_grid.npy")
        floors.append(Floor(level=int(key), grid=grid,
                            meters_per_cell=float(fc["meters_per_cell"]),
                            origin=(float(fc["corridor_rows"][0]), 0.0)))
    return Building(floors, **kwargs)
