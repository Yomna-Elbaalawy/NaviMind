"""
Single-floor A* exactly as in the original notebook (thesis Section 3.10.2).

Kept byte-for-byte equivalent in behaviour: 4-connected moves, unit step
cost, Euclidean heuristic, walls (code 1) blocked. The regression tests in
tests/test_regression.py check that this returns the same path as the
notebook's own `astar` cell.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

GRID_RESOLUTION = 0.2  # metres per cell (thesis 3.9.3)


def heuristic(a, b):
    """Euclidean distance between two cells (admissible on a 4-connected grid)."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def get_neighbors(node, grid):
    x, y = node
    neighbors = []
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nx, ny = x + dx, y + dy
        if 0 <= nx < grid.shape[0] and 0 <= ny < grid.shape[1]:
            if grid[nx, ny] != 1:  # not a wall
                neighbors.append((nx, ny))
    return neighbors


def astar(grid: np.ndarray, start, goal):
    """Shortest 4-connected path from start to goal, or None if unreachable."""
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]

        for neighbor in get_neighbors(current, grid):
            tentative_g = g_score[current] + 1
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f, neighbor))
    return None


def path_length_meters(path, resolution: float = GRID_RESOLUTION) -> float:
    """L = (N - 1) * r  (thesis 3.10.2)."""
    if not path:
        return 0
    return (len(path) - 1) * resolution
