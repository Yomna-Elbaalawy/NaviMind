"""
Map cleaning and grid generation (thesis 3.9.2 and 3.9.3) on a small
synthetic plan, comparing the notebook's cells with navimind_routing.mapping.

Plan (metres): a 10 x 4 box split by a wall at x = 5 with a 1 m door gap
between y = 1.5 and y = 2.5. The door symbol is a line drawn across the gap
on the DOOR layer, and a window sits on the outer wall.
"""

import json

import numpy as np

import notebook_reference as nb
from navimind_routing import astar
from navimind_routing.mapping import clean_features, rasterize


def line(layer, *pts):
    return {"type": "Feature", "properties": {"layer": layer},
            "geometry": {"type": "LineString", "coordinates": [list(p) for p in pts]}}


PLAN = {"type": "FeatureCollection", "features": [
    line("Walls", (0, 0), (10, 0), (10, 4), (0, 4), (0, 0)),
    line("Walls", (5, 0), (5, 1.5)),
    line("Walls", (5, 2.5), (5, 4)),
    line("DOOR", (5, 1.5), (5, 2.5)),
    line("WINDOW", (2, 4), (3, 4)),
    line("Defpoints", (7, 0), (7, 1)),
    line("daer al salam", (8, 2), (9, 2)),
]}


def run_notebook_pipeline(tmp_path):
    src = tmp_path / "plan.geojson"
    src.write_text(json.dumps(PLAN))
    cells = nb._cells()
    clean = next(s for s in cells if "GEOJSON_CLEANED =" in s)
    grid_cell = next(s for s in cells if "GRID_OUTPUT =" in s)
    ns = {}
    exec(clean.replace("/content/AnyConv.com__Third-Floor_edit.geojson", str(src))
              .replace("/content/floor_0_cleaned.geojson", str(tmp_path / "clean.geojson")), ns)
    exec(grid_cell.replace("/content/floor_0_grid.npy", str(tmp_path / "grid.npy")), ns)
    return ns["grid"], json.loads((tmp_path / "clean.geojson").read_text())


def cell(x, y, grid, min_xy=(0, 0), res=0.2):
    j = int((x - min_xy[0]) / res)
    i = grid.shape[0] - 1 - int((y - min_xy[1]) / res)
    return i, j


def test_thesis_cleaning_keeps_doors_as_reference():
    types = [f["properties"]["type"] for f in clean_features(PLAN)["features"]]
    assert types.count("door") == 1 and types.count("window") == 1
    assert types.count("wall") == 4  # 3 walls + Defpoints, each once
    assert types.count("stair") == 1  # "daer al salam" layer


def test_notebook_cleaning_turns_door_into_wall(tmp_path):
    _, cleaned = run_notebook_pipeline(tmp_path)
    types = [f["properties"]["type"] for f in cleaned["features"]]
    assert "door" not in types  # the documented mismatch
    assert len(types) > 4  # walls were written twice


def test_door_opening_is_walkable_with_thesis_pipeline():
    grid, origin = rasterize(clean_features(PLAN))
    left, right = cell(2, 2, grid, origin), cell(8, 1, grid, origin)
    assert grid[cell(5, 2, grid, origin)] == 0
    assert astar(grid, left, right) is not None


def test_door_opening_blocked_with_notebook_pipeline(tmp_path):
    grid, _ = run_notebook_pipeline(tmp_path)
    left, right = cell(2, 2, grid), cell(8, 1, grid)
    assert astar(grid, left, right) is None


def test_window_does_not_open_outer_wall():
    grid, origin = rasterize(clean_features(PLAN))
    i, j = cell(2.5, 4, grid, origin)
    assert grid[min(i, grid.shape[0] - 1), j] == 1


def test_line_end_cells_and_far_edge_are_marked():
    grid, origin = rasterize(clean_features(PLAN))
    assert grid[cell(5, 1.5, grid, origin)] == 1  # end of a wall segment
    assert grid[:, -1].all() and grid[0, :].all()  # far right / top walls inside the grid


def test_stair_buffered_into_area():
    grid, _ = rasterize(clean_features(PLAN))
    assert (grid == 2).sum() >= 5 * 2  # 1 m x 0.5 m at 0.2 m cells
