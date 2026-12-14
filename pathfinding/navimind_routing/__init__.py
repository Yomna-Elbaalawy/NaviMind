"""NaviMind routing: the thesis's A* planner as an importable package.

- ``astar``     the original single-floor A* (unchanged behaviour)
- ``building``  multi-floor routing on separate floor grids with modes
                (normal, accessible, emergency), blocked areas and crowd costs
- ``costs``     helpers to build blocked masks and crowd penalties
- ``mapping``   geometry cleaning and grid generation as written in the thesis
"""

from .astar import astar, path_length_meters
from .building import (LIFT, MODES, STAIR, WALKABLE, WALL, Building, Floor, Route,
                       load_navimind_building)

__all__ = [
    "astar", "path_length_meters", "Building", "Floor", "Route",
    "load_navimind_building", "MODES", "WALKABLE", "WALL", "STAIR", "LIFT",
]
