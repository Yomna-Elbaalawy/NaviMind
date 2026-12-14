"""
Geometry cleaning and occupancy-grid generation as the thesis describes them
(Sections 3.9.2 and 3.9.3).

The notebook's versions are left untouched so its saved outputs stay
reproducible. These versions follow the thesis text where the notebook does not:

* Wall layers are "Walls", "0" and "Defpoints" (the notebook only used the first two).
* Stairs are recognised by the "Stairs" layer and the "daer al salam" layer
  (Arabic for stairwell, drawn in the stair colour in the notebook's layer table).
* Doors, windows and columns are kept as **reference features**. In the notebook
  every DXF feature is a LineString, so these reached the "touches a wall, so it
  is a wall" rule first: door lines drawn across an opening turned into walls.
* Wall features are written once (the notebook wrote them twice).
* Grid lines mark both end cells (thesis: "no cell on the line is skipped").
* Columns are rasterized as obstacles (the planner routes "around the column
  obstacles", thesis Fig. 3.10); doors and windows are not rasterized, so door
  openings stay walkable. Set ``columns_as_obstacles=False`` to skip columns.
* Points on the far edge of the bounding box are clamped into the grid.

These functions were tested on synthetic plans only; the original DXF
drawings are not in this repository.
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import Point, mapping, shape
from shapely.ops import unary_union
from shapely.prepared import prep

WALL_LAYERS = {"walls", "0", "defpoints"}
STAIR_LAYERS = {"stairs", "daer al salam"}
REFERENCE_LAYERS = {"door": "door", "window": "window", "col": "column", "colm": "column"}

CODES = {"wall": 1, "stair": 2, "lift": 3}


def _feature(kind, geom, extra=None):
    props = {"type": kind}
    if extra:
        props.update(extra)
    return {"type": "Feature", "properties": props, "geometry": mapping(geom)}


def clean_features(data: dict, stair_width: float = 0.5) -> dict:
    """Thesis 3.9.2: give every feature exactly one type
    (wall, stair, door, window, column); drop unclassified noise."""
    walls, out, rest = [], [], []
    for feat in data["features"]:
        layer = str(feat["properties"].get("layer", "")).lower()
        geom = shape(feat["geometry"])
        block = feat["properties"].get("block")
        extra = {"block": block} if block else None
        if layer in WALL_LAYERS:
            walls.append(geom)
            out.append(_feature("wall", geom, extra))
        else:
            rest.append((layer, geom, extra))

    wall_union = unary_union(walls) if walls else None
    for layer, geom, extra in rest:
        if layer in STAIR_LAYERS or "stair" in layer:
            if geom.geom_type == "LineString":
                geom = geom.buffer(stair_width / 2, cap_style=2)
            out.append(_feature("stair", geom, extra))
        elif layer == "lift" or layer == "elevator":
            if geom.geom_type == "LineString" and geom.is_closed:
                from shapely.geometry import Polygon
                geom = Polygon(geom.coords)
            out.append(_feature("lift", geom, extra))
        elif layer in REFERENCE_LAYERS:
            out.append(_feature(REFERENCE_LAYERS[layer], geom, extra))
        elif geom.geom_type == "LineString" and wall_union is not None and geom.intersects(wall_union):
            out.append(_feature("wall", geom, extra))
        # anything else is drawing noise and is dropped
    return {"type": "FeatureCollection", "features": out}


def rasterize(data: dict, resolution: float = 0.2, columns_as_obstacles: bool = True,
              bounds=None):
    """Thesis 3.9.3: occupancy grid with codes 0 free, 1 wall, 2 stair, 3 lift.

    Returns ``(grid, (min_x, min_y))``.
    """
    geoms = [(f["properties"]["type"], shape(f["geometry"])) for f in data["features"]]
    if bounds is None:
        xs, ys = [], []
        for _, g in geoms:
            x0, y0, x1, y1 = g.bounds
            xs += [x0, x1]
            ys += [y0, y1]
        bounds = (min(xs), min(ys), max(xs), max(ys))
    min_x, min_y, max_x, max_y = bounds
    width = int(np.ceil((max_x - min_x) / resolution))
    height = int(np.ceil((max_y - min_y) / resolution))
    grid = np.zeros((height, width), dtype=np.uint8)

    def idx(x, y):
        j = min(max(int((x - min_x) / resolution), 0), width - 1)
        i = height - 1 - min(max(int((y - min_y) / resolution), 0), height - 1)
        return i, j

    def draw_line(coords, val):
        for (x1, y1), (x2, y2) in zip(coords[:-1], coords[1:]):
            i1, j1 = idx(x1, y1)
            i2, j2 = idx(x2, y2)
            num = max(abs(i2 - i1), abs(j2 - j1)) + 1
            for t in range(num):
                frac = t / (num - 1) if num > 1 else 0.0
                grid[int(i1 + (i2 - i1) * frac), int(j1 + (j2 - j1) * frac)] = val

    def fill_polygon(poly, val):
        p = prep(poly)
        x0, y0, x1, y1 = poly.bounds
        i_top, j_left = idx(x0, y1)
        i_bot, j_right = idx(x1, y0)
        for i in range(i_top, i_bot + 1):
            for j in range(j_left, j_right + 1):
                x = min_x + (j + 0.5) * resolution
                y = min_y + (height - 1 - i + 0.5) * resolution
                if p.contains(Point(x, y)):
                    grid[i, j] = val

    obstacle_types = {"wall"} | ({"column"} if columns_as_obstacles else set())
    # Walls first, then stairs and lifts on top, as in the notebook.
    for kind, g in sorted(geoms, key=lambda kg: 0 if kg[0] in obstacle_types else 1):
        if kind in obstacle_types:
            if g.geom_type == "LineString":
                draw_line(list(g.coords), CODES["wall"])
            elif g.geom_type == "Polygon":
                draw_line(list(g.exterior.coords), CODES["wall"])
        elif kind in ("stair", "lift"):
            if g.geom_type == "Polygon":
                fill_polygon(g, CODES[kind])
            elif g.geom_type == "LineString":
                draw_line(list(g.coords), CODES[kind])
        # doors and windows are reference features only
    return grid, (min_x, min_y)
