"""
Unit tests for tools/floor_geometry.py, run against the real committed grids
in maps/. No Docker stack, broker or database is needed:

    python -m pytest tests/ -v

They check that the geometry detection still agrees with the generated
artifacts that the server and dashboard read (server/floors.json and
db/02-rooms.sql), so a change to the grids or to ROOM_DIRECTORY that was not
followed by `make render-maps` shows up as a failing test.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import floor_geometry as geo  # noqa: E402

FLOORS = (3, 4)


@pytest.fixture(scope="module")
def grids():
    return {f: np.load(ROOT / "maps" / f"floor_{f}_grid.npy") for f in FLOORS}


@pytest.fixture(scope="module")
def floors_config():
    with open(ROOT / "server" / "floors.json") as fh:
        return json.load(fh)


def test_grids_use_documented_cell_codes(grids):
    for floor, grid in grids.items():
        assert grid.ndim == 2, floor
        assert set(np.unique(grid)).issubset({0, 1, 2, 3}), floor


def test_grid_shapes_match_floors_json(grids, floors_config):
    for floor, grid in grids.items():
        cfg = floors_config[str(floor)]
        assert grid.shape == (cfg["rows"], cfg["cols"])


def test_corridor_band_detection_matches_floors_json(grids, floors_config):
    for floor, grid in grids.items():
        band = geo.detect_corridor_band(grid)
        assert list(band) == floors_config[str(floor)]["corridor_rows"]
        # A corridor is a real band of rows, not a single stray line.
        assert band[1] - band[0] >= 5


def test_corridor_band_is_almost_fully_walkable(grids):
    for floor, grid in grids.items():
        r0, r1 = geo.detect_corridor_band(grid)
        band = np.isin(grid[r0:r1 + 1], geo.WALKABLE_VALUES)
        assert band.mean() >= 0.97, floor


def test_detected_blocks_match_room_directory(grids):
    for floor, grid in grids.items():
        band = geo.detect_corridor_band(grid)
        # Raises if the number of detected blocks drifts from ROOM_DIRECTORY.
        rooms, _ = geo.build_rooms_for_floor(floor, grid, band)
        expected = [e for e in geo.ROOM_DIRECTORY[floor] if e is not None]
        assert [(r.room_id, r.name) for r in rooms] == expected


def test_rooms_match_floors_json(grids, floors_config):
    for floor, grid in grids.items():
        band = geo.detect_corridor_band(grid)
        rooms, _ = geo.build_rooms_for_floor(floor, grid, band)
        cfg_rooms = floors_config[str(floor)]["rooms"]
        assert [r["id"] for r in cfg_rooms] == [r.room_id for r in rooms]


def test_rooms_do_not_overlap_and_sit_below_corridor(grids):
    for floor, grid in grids.items():
        band = geo.detect_corridor_band(grid)
        rooms, _ = geo.build_rooms_for_floor(floor, grid, band)
        rooms = sorted(rooms, key=lambda r: r.col_start)
        for left, right in zip(rooms, rooms[1:]):
            assert left.col_end < right.col_start
        for room in rooms:
            assert room.row_start > band[1]
            assert room.row_end < grid.shape[0]


def test_room_ids_are_unique_across_floors():
    ids = [e[0] for f in FLOORS for e in geo.ROOM_DIRECTORY[f] if e is not None]
    assert len(ids) == len(set(ids))


def test_rooms_sql_seed_matches_directory():
    sql = (ROOT / "db" / "02-rooms.sql").read_text()
    seeded = set(re.findall(r"\('(\d+)', (\d+), '", sql))
    expected = {
        (e[0], str(f)) for f in FLOORS for e in geo.ROOM_DIRECTORY[f] if e is not None
    }
    assert seeded == expected


@pytest.mark.parametrize("meters_per_cell", [0.195, 0.2, 0.5])
def test_corridor_segments_cover_whole_corridor(meters_per_cell):
    cols, band = 477, (31, 44)
    segments = geo.build_corridor_segments(3, cols, band, meters_per_cell)
    assert segments[0].col_start == 0
    assert segments[-1].col_end == cols - 1
    for a, b in zip(segments, segments[1:]):
        assert b.col_start == a.col_end + 1  # no gaps, no overlap
    expected_width = max(1, round(geo.CORRIDOR_SEGMENT_LENGTH_METERS / meters_per_cell))
    assert all(s.width <= expected_width for s in segments)
    assert len({s.segment_id for s in segments}) == len(segments)


def test_corridor_segments_match_floors_json(grids, floors_config):
    for floor, grid in grids.items():
        cfg = floors_config[str(floor)]
        band = geo.detect_corridor_band(grid)
        segments = geo.build_corridor_segments(
            floor, grid.shape[1], band, cfg["meters_per_cell"]
        )
        assert [s.segment_id for s in segments] == [
            s["id"] for s in cfg["corridor_segments"]
        ]


def test_svg_render_is_well_formed(grids):
    import xml.etree.ElementTree as ET

    grid = grids[3]
    band = geo.detect_corridor_band(grid)
    rooms, _ = geo.build_rooms_for_floor(3, grid, band)
    svg = geo.render_floor_svg(grid, rooms, band)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    for room in rooms:
        assert room.room_id in svg
