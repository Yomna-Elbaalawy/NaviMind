"""
Cost-surface helpers (thesis 5.8 and 6.5): blocked areas and crowd penalties.

The router treats a ``blocked`` mask as impassable and adds ``extra_cost`` to
every step that enters a cell. These helpers build those arrays from simple
rectangles or from the crowd-analytics API, whose room and corridor-segment
rectangles are already in grid cells (``server/floors.json``).
"""

from __future__ import annotations

import numpy as np


def empty_cost(shape) -> np.ndarray:
    return np.zeros(shape, dtype=float)


def rect_mask(shape, row_start: int, row_end: int, col_start: int, col_end: int) -> np.ndarray:
    """Boolean mask of an inclusive rectangle of cells."""
    mask = np.zeros(shape, dtype=bool)
    mask[max(row_start, 0):row_end + 1, max(col_start, 0):col_end + 1] = True
    return mask


def add_zone_penalty(cost: np.ndarray, row_start, row_end, col_start, col_end,
                     penalty: float) -> np.ndarray:
    """Add ``penalty`` (>= 0) to every cell of a rectangle, in place."""
    if penalty < 0:
        raise ValueError("penalties must be >= 0 so A* stays optimal")
    cost[max(row_start, 0):row_end + 1, max(col_start, 0):col_end + 1] += penalty
    return cost


def crowd_cost_from_heatmap(floor_cfg: dict, corridor_items=(), room_items=(),
                            weight: float = 5.0) -> np.ndarray:
    """Crowd penalty array for one floor from the crowd-analytics heatmaps.

    floor_cfg:      one floor's entry of ``crowd-analytics/server/floors.json``.
    corridor_items: ``items`` of ``GET /analytics/heatmap/corridor?floor=N``.
    room_items:     ``items`` of ``GET /analytics/heatmap?floor=N``.
    weight:         extra cost per step at intensity 1.0. With the default 5,
                    a step through the busiest zone costs 6 instead of 1.
    """
    cost = empty_cost((floor_cfg["rows"], floor_cfg["cols"]))
    segments = {s["id"]: s for s in floor_cfg.get("corridor_segments", [])}
    rooms = {r["id"]: r for r in floor_cfg.get("rooms", [])}
    for item in corridor_items:
        seg = segments.get(item["corridor_segment_id"])
        if seg:
            add_zone_penalty(cost, seg["row_start"], seg["row_end"], seg["col_start"],
                             seg["col_end"], weight * float(item["intensity"]))
    for item in room_items:
        room = rooms.get(item["room_id"])
        if room:
            add_zone_penalty(cost, room["row_start"], room["row_end"], room["col_start"],
                             room["col_end"], weight * float(item["intensity"]))
    return cost
