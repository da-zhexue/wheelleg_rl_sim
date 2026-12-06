"""Terrain grid for the wheel-leg parkour task.

One column per skill, one row per difficulty level (mjlab's ``curriculum=True``
layout, see ``docs/mjlab_terrain_api.md`` §2): the generator ignores ``num_cols``
in that mode and creates exactly ``len(sub_terrains)`` columns, with the
difficulty ramped ``difficulty_range[0] -> [1]`` from row 0 to row
``num_rows - 1`` (``terrain_generator.py:250-268``).

Columns, in generator order (``SUB_TERRAIN_NAMES`` matches this order):

===========  ========================  ==========  ===========================
key          class                     proportion  skill
===========  ========================  ==========  ===========================
``flat``     ``BoxFlatTerrainCfg``     0.15        baseline / stand still
``slope``    ``SlopeRunTerrainCfg``    0.20        run up a slope
``kicker``   ``KickerTerrainCfg``      0.20        fly off a launch lip
``gap``      ``GapTerrainCfg``         0.20        jump a trench while running
``drop``     ``DropPlatformTerrainCfg`` 0.15       absorb a drop-off landing
``ledge``    ``LedgeTerrainCfg``       0.10        hop up a step
===========  ========================  ==========  ===========================

The three remaining knobs live on ``TerrainEntityCfg`` in
``env_cfg_parkour.py`` (they are *not* generator fields): ``terrain_type=
"generator"``, ``terrain_generator=WHEELLEG_PARKOUR_TERRAINS_CFG`` and
``max_init_terrain_level=2``.

Patch size is ``(width, course length) = (1.2, 2.4)`` metres: the course runs
along +y (the robot faces +y at ``yaw=0``) and every terrain spawns the robot at
the patch centre, so the run-up ahead of the spawn point is 1.2 m -- that is why
``COURSE_LENGTH`` is exported for the distance-based curriculum and the
``terrain_traversed`` termination.
"""

from __future__ import annotations

from mjlab.terrains import BoxFlatTerrainCfg, TerrainGeneratorCfg

from .terrains import SUB_TERRAIN_SPECS, make_sub_terrains

#: Patch width along x, metres (lateral room for the ~0.11 m wide robot).
PATCH_WIDTH = 1.2

#: Patch length along y, metres. Also the course length the curriculum uses.
COURSE_LENGTH = 2.4

#: Longest ``+y`` displacement achievable *inside* one patch, metres.
#: Every terrain spawns the robot at the patch centre, so a threshold written as
#: ``fraction * COURSE_LENGTH`` is only reachable by crossing into the next
#: patch: use ``fraction * RUNWAY_AHEAD`` for ``terrain_traversed`` and for the
#: distance curriculum, or the 0.85 / 0.6 thresholds (2.04 m / 1.44 m) can never
#: fire on a single patch.
RUNWAY_AHEAD = COURSE_LENGTH / 2.0

#: Number of difficulty rows.
NUM_ROWS = 8

#: Flat apron around the whole grid, metres. Keeps a robot that runs off the
#: patch grid on solid ground instead of falling into the void (it is a flat
#: skirt at z=0, not a fence -- see ``docs/mjlab_terrain_api.md`` §2.5).
BORDER_WIDTH = 6.0

#: Flat baseline column. Lives here (not in ``terrains.py``) because the class
#: ships with mjlab; ``terrains.make_sub_terrains`` covers the custom ones.
_FLAT_PROPORTION = 0.15


def _build_sub_terrains() -> dict[str, object]:
  """Assemble the six columns in generator order.

  Returns:
    Ordered mapping column key -> configured sub-terrain, starting with
    ``flat`` so that ``SUB_TERRAIN_NAMES`` matches the generator's column
    indices.
  """
  size = (PATCH_WIDTH, COURSE_LENGTH)
  sub_terrains: dict[str, object] = {
      "flat": BoxFlatTerrainCfg(proportion=_FLAT_PROPORTION, size=size),
  }
  sub_terrains.update(make_sub_terrains(size))
  return sub_terrains


WHEELLEG_PARKOUR_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=0,
    size=(PATCH_WIDTH, COURSE_LENGTH),
    border_width=BORDER_WIDTH,
    num_rows=NUM_ROWS,
    num_cols=len(SUB_TERRAIN_SPECS) + 1,  # ignored when curriculum=True
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    # "height" keeps the per-geom RGBA we pass via TerrainGeometry.color
    # (terrain_generator.py:312-319 only recolours geoms that already have a
    # material). "random"/"none" would override the course palette.
    color_scheme="height",
    sub_terrains=_build_sub_terrains(),
    add_lights=True,
)

#: Column keys in generator order, for curriculum logging (one entry per column
#: because ``curriculum=True`` means column index == terrain type).
SUB_TERRAIN_NAMES: tuple[str, ...] = tuple(WHEELLEG_PARKOUR_TERRAINS_CFG.sub_terrains)

__all__ = [
    "BORDER_WIDTH",
    "COURSE_LENGTH",
    "NUM_ROWS",
    "PATCH_WIDTH",
    "RUNWAY_AHEAD",
    "SUB_TERRAIN_NAMES",
    "WHEELLEG_PARKOUR_TERRAINS_CFG",
]
