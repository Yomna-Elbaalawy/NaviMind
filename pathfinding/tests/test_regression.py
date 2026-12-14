"""
The original A* results must not change.

Expected numbers are the outputs saved in the notebook (and in the thesis's
figures): 423 cells / 84.4 m on one floor, 432 cells / cost 445 across two
floors. The tests also compare the package against the notebook code itself,
cell for cell.
"""

import numpy as np
import pytest

import notebook_reference as nb
from navimind_routing import Building, Floor, astar, path_length_meters

GRID = np.load(nb.GRID)


def test_single_floor_matches_saved_output():
    path = astar(GRID, (10, 10), (20, 400))
    assert len(path) == 423
    assert path_length_meters(path) == pytest.approx(84.4)


def test_single_floor_identical_to_notebook():
    assert astar(GRID, (10, 10), (20, 400)) == nb.single_floor()


@pytest.fixture(scope="module")
def stacked():
    # Exactly the notebook's set-up: the floor-3 grid used as floors 0 and 1.
    return Building([Floor(0, GRID.copy()), Floor(1, GRID.copy())])


def test_multi_floor_matches_saved_output(stacked):
    route = stacked.find_path((1, 5, 5), (0, 40, 400), mode="stairs_only", heuristic="thesis")
    assert len(route.path) == 432
    assert route.cost == 445
    assert [t["kind"] for t in route.transitions] == ["stairs"]


def test_multi_floor_identical_to_notebook(stacked):
    route = stacked.find_path((1, 5, 5), (0, 40, 400), mode="stairs_only", heuristic="thesis")
    assert route.path == nb.multi_floor_mode()


def test_other_heuristic_gives_same_cost(stacked):
    a = stacked.find_path((1, 5, 5), (0, 40, 400), mode="stairs_only", heuristic="thesis")
    b = stacked.find_path((1, 5, 5), (0, 40, 400), mode="stairs_only", heuristic="aligned")
    assert a.cost == b.cost
