"""
Runs the original A* code straight from map_to_pathfinding.ipynb, so the
regression tests compare the package against the notebook itself rather than
against a copy. Only the pure-Python search cells are executed (no plotting,
no Colab, no DXF input).
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parent / "map_to_pathfinding.ipynb"
GRID = HERE.parents[1] / "crowd-analytics" / "maps" / "floor_3_grid.npy"


def _cells():
    nb = json.loads(NOTEBOOK.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _run(markers, ns):
    cells = _cells()
    for marker in markers:
        matches = [s for s in cells if marker in s]
        if not matches:
            raise LookupError(f"notebook cell with {marker!r} not found")
        # the last definition wins, as it would when running the notebook top to bottom
        src = matches[-1] if marker.startswith("def ") else matches[0]
        exec(compile(src.replace("/content/floor_0_grid.npy", str(GRID)), marker, "exec"), ns)
    return ns


def single_floor(start=(10, 10), goal=(20, 400)):
    ns = {"np": np}
    src = [s for s in _cells() if "def astar(grid, start, goal)" in s][0]
    exec(src, ns)
    exec([s for s in _cells() if "def get_neighbors(node, grid):" in s][0], ns)
    exec([s for s in _cells() if "def heuristic(a, b):\n    return math.hypot" in s][0], ns)
    grid = np.load(GRID)
    return ns["astar"](grid, start, goal)


def multi_floor_mode(start=(1, 5, 5), goal=(0, 40, 400), mode="normal"):
    """The 'Mode feature' version: find_path with floor 3 loaded as floors 0 and 1."""
    ns = {}
    cells = _cells()
    idx = next(i for i, s in enumerate(cells) if "duplicated for validation" in s)
    for src in cells[idx - 1: idx + 10]:
        if "find_path(start, goal, grids" in src and "def find_path" not in src:
            break
        if "visualize" in src or "animate" in src:
            continue
        exec(compile(src.replace("/content/floor_0_grid.npy", str(GRID)), "nb", "exec"), ns)
    return ns["find_path"](start, goal, ns["grids"], ns["stair_cells"], mode=mode)
