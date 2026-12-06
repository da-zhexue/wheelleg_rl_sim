"""Course-style procedural terrains for the wheel-leg parkour task.

Why this exists
---------------
``mjlab`` ships box and heightfield terrains aimed at legged locomotion, but
every parkour skill this task trains needs a *directional* course: one flat
run-up, one feature, one landing area, all along a single axis.  None of the
built-ins give that -- ``HfPyramidSlopedTerrainCfg`` is a four-sided pyramid,
``BoxNestedRingsTerrainCfg`` is a ring of gaps, ``BoxSteppingStonesTerrainCfg``
scatters a field of stones -- so each skill gets its own
:class:`~mjlab.terrains.SubTerrainCfg` subclass here.

Coordinate contract (mjlab 1.6.0, ``docs/mjlab_terrain_api.md`` §3.4)
--------------------------------------------------------------------
* The sub-terrain namespace is the patch **corner**: the patch spans
  ``[0, size[0]] x [0, size[1]]`` with ``z`` up.  The generator later adds the
  patch's world offset to every ``geom.pos`` (``terrain_generator.py:311``) and
  keeps whatever ``quat`` we set.
* The course runs along **+y**: the robot faces world +y at ``yaw=0``
  (``tasks/robot.py`` ``BASE_QUAT``), so ``size[0]`` is the lane width and
  ``size[1]`` the course length.
* ``TerrainOutput.origin`` is the **spawn support height**.  Every terrain here
  spawns the robot at the patch centre ``(size[0]/2, size[1]/2)`` and returns
  ``origin.z`` equal to the top surface exactly under that point, so the robot
  never spawns in the air or inside the ground.
* Geoms are added to ``spec.body("terrain")`` only, and are named uniquely:
  ``function`` is called once per difficulty row *into the same* ``MjSpec``
  (``terrain_generator.py:255-267``), so a static name would collide across
  rows.  ``itertools.count`` keeps the names deterministic per process.

Every surface is a solid box resting on (or dug into) a thick base slab, so the
patch is never hollow and a wheel can never wedge under a floating plate.

Units are metres and degrees; ``difficulty`` is the generator's ``[0, 1]``.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains import SubTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput

#: Smallest half-extent handed to MuJoCo (it rejects non-positive sizes).
_MIN_SIZE = 1e-6

#: Unique-suffix source for geom names; see the module docstring.
_GEOM_IDS = itertools.count()

#: Patch size shared with :mod:`terrains_cfg`.  ``mujoco`` overwrites
#: ``SubTerrainCfg.size`` from ``TerrainGeneratorCfg.size`` anyway, this is only
#: the standalone default (previews, unit checks).
DEFAULT_SIZE = (1.2, 2.4)

# Palette (RGBA).  The colour is passed through ``TerrainGeometry.color`` too,
# so the generator's ``color_scheme="height"`` keeps it instead of greying out.
_C_GROUND = (0.55, 0.55, 0.58, 1.0)
_C_RAMP = (0.78, 0.66, 0.46, 1.0)
_C_TOP = (0.88, 0.76, 0.56, 1.0)
_C_LIP = (0.95, 0.55, 0.20, 1.0)
_C_LANDING = (0.45, 0.55, 0.65, 1.0)
_C_PIT = (0.14, 0.14, 0.16, 1.0)
_C_PLATFORM = (0.52, 0.64, 0.82, 1.0)
_C_LOWER = (0.30, 0.32, 0.35, 1.0)
_C_STEP = (0.90, 0.45, 0.55, 1.0)


# --------------------------------------------------------------------------- #
# Small helpers.
# --------------------------------------------------------------------------- #
def _clamp(value: float, lo: float, hi: float) -> float:
  """Clamp ``value`` into ``[lo, hi]`` (``lo`` wins on an inverted range)."""
  return lo if value < lo else hi if value > hi else value


def _interp(height_range: tuple[float, float], t: float) -> float:
  """Linear interpolation of a ``(lo, hi)`` pair at ``t`` in ``[0, 1]``."""
  lo, hi = float(height_range[0]), float(height_range[1])
  return lo + (hi - lo) * t


def _fraction(difficulty: float) -> float:
  """Clamp the generator's difficulty to ``[0, 1]``."""
  return _clamp(float(difficulty), 0.0, 1.0)


def _geometry(body: mujoco.MjsBody, half, center, rgba) -> TerrainGeometry:
  """Add one solid box to the terrain body with a unique name."""
  geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      name=f"wl_terrain_{next(_GEOM_IDS)}",
      size=tuple(max(_MIN_SIZE, float(h)) for h in half),
      pos=tuple(float(c) for c in center),
  )
  geom.rgba = rgba
  return TerrainGeometry(geom=geom, color=rgba)


def _slab(
    body: mujoco.MjsBody,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    top: float,
    depth: float,
    rgba: tuple[float, float, float, float],
) -> TerrainGeometry:
  """Solid block over ``[x0,x1] x [y0,y1]`` whose top face sits at ``top``."""
  dx = max(_MIN_SIZE, float(x1) - float(x0))
  dy = max(_MIN_SIZE, float(y1) - float(y0))
  dz = max(_MIN_SIZE, float(depth))
  return _geometry(
      body,
      half=(dx / 2.0, dy / 2.0, dz / 2.0),
      center=((x0 + x1) / 2.0, (y0 + y1) / 2.0, top - dz / 2.0),
      rgba=rgba,
  )


def _ramp(
    spec: mujoco.MjSpec,
    body: mujoco.MjsBody,
    x0: float,
    x1: float,
    y_start: float,
    y_end: float,
    z_start: float,
    z_end: float,
    depth: float,
    rgba: tuple[float, float, float, float],
) -> TerrainGeometry:
  """Wedge whose sloped *top face* joins ``(y_start, z_start)`` to ``(y_end, z_end)``.

  Built as a closed 8-vertex mesh rather than a rotated box: a rotated box's
  lower corners stick out past the sloped face by ``thickness / 2 * sin(angle)``
  (0.06 m at 22 deg with a 0.6 m thick slab), which would poke out of the patch
  and into the neighbouring one.  The mesh keeps the footprint exactly
  ``[x0, x1] x [y_start, y_end]`` and is solid down to ``min(z) - depth``.

  The mesh vertices are written in patch-local coordinates and the geom is
  placed at the local origin, so the generator's ``geom.pos += world_position``
  shifts the whole wedge correctly (same trick as
  ``BoxTiltedGridTerrainCfg``).
  """
  x0f, x1f = float(x0), float(x1)
  y0f, y1f = float(y_start), float(y_end)
  z0f, z1f = float(z_start), float(z_end)
  bottom = min(z0f, z1f) - max(_MIN_SIZE, float(depth))

  verts = [
      (x0f, y0f, bottom),  # 0
      (x1f, y0f, bottom),  # 1
      (x1f, y1f, bottom),  # 2
      (x0f, y1f, bottom),  # 3
      (x0f, y0f, z0f),  # 4
      (x1f, y0f, z0f),  # 5
      (x1f, y1f, z1f),  # 6
      (x0f, y1f, z1f),  # 7
  ]
  faces = [
      0, 3, 2, 0, 2, 1,  # bottom (-z)
      4, 5, 6, 4, 6, 7,  # sloped top (+z)
      0, 1, 5, 0, 5, 4,  # front (-y)
      3, 7, 6, 3, 6, 2,  # back (+y)
      0, 4, 7, 0, 7, 3,  # left (-x)
      1, 2, 6, 1, 6, 5,  # right (+x)
  ]
  mesh = spec.add_mesh(
      name=f"wl_ramp_{next(_GEOM_IDS)}",
      uservert=np.array(verts, dtype=float).flatten().tolist(),
      userface=np.array(faces, dtype=int).flatten().tolist(),
  )
  geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_MESH,
      name=f"wl_terrain_{next(_GEOM_IDS)}",
      meshname=mesh.name,
      pos=(0.0, 0.0, 0.0),
  )
  geom.rgba = rgba
  return TerrainGeometry(geom=geom, color=rgba)


# --------------------------------------------------------------------------- #
# 1. Upslope runway.
# --------------------------------------------------------------------------- #
@dataclass(kw_only=True)
class SlopeRunTerrainCfg(SubTerrainCfg):
  """Flat run-up, then an upslope of increasing steepness (climb skill).

  Layout along +y: ground ``[0, y_ramp0]`` -> ramp ``[y_ramp0, y_ramp1]`` ->
  plateau ``[y_ramp1, size[1]]``.  The robot spawns on the flat ground, so the
  spawn height is 0 at every difficulty.

  Attributes:
    slope_angle_range: Ramp incline in degrees, interpolated by difficulty.
    approach_length: Flat ground kept between the spawn point and the ramp toe,
      metres.
    plateau_length: Flat top kept at the far end, metres.
    border_width: Lateral inset of the ramp/plateau from the patch edges,
      metres.  **Leave at 0**: a positive value leaves a strip of ground at
      z=0 beside the raised feature, and a robot straddling the resulting step
      (wheel track is ~0.26 m) gets a roll kick it cannot recover from.  At 0
      the ramp spans the full patch width and the seam with the neighbouring
      patch is height-continuous.  Kept only as a visual-separation knob.
    base_depth: Thickness of the solid ground under every surface, metres.
  """

  slope_angle_range: tuple[float, float] = (5.0, 22.0)
  approach_length: float = 0.40
  plateau_length: float = 0.25
  border_width: float = 0.0
  base_depth: float = 0.60

  def function(
      self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Build the patch geometry.

    Args:
      difficulty: Generator difficulty in ``[0, 1]``.
      spec: Scene spec owning the ``terrain`` body.
      rng: Generator RNG (unused, kept for the interface).

    Returns:
      The spawn origin (patch centre, ``z = 0``) and the patch geometries.
    """
    del rng
    body = spec.body("terrain")
    width, length = float(self.size[0]), float(self.size[1])
    t = _fraction(difficulty)
    base = max(0.05, float(self.base_depth))
    bw = _clamp(float(self.border_width), 0.0, 0.40 * min(width, length))
    cx, y_spawn = width / 2.0, length / 2.0

    angle = math.radians(_interp(self.slope_angle_range, t))
    y_ramp1 = max(y_spawn + 0.05, length - max(0.0, float(self.plateau_length)))
    y_ramp0 = min(y_spawn + max(0.0, float(self.approach_length)), y_ramp1 - 0.10)
    y_ramp0 = max(y_ramp0, y_spawn)  # the spawn must stay on flat ground
    if y_ramp1 <= y_ramp0 + _MIN_SIZE:
      y_ramp1 = y_ramp0  # degenerate patch: no slope, one flat surface
    rise = max(0.0, (y_ramp1 - y_ramp0) * math.tan(angle))

    x_in0, x_in1 = bw, width - bw
    geoms = [_slab(body, 0.0, width, 0.0, y_ramp0, 0.0, base, _C_GROUND)]
    if rise > 1e-4:
      geoms.append(
          _ramp(spec, body, x_in0, x_in1, y_ramp0, y_ramp1, 0.0, rise, base, _C_RAMP)
      )
    geoms.append(_slab(body, x_in0, x_in1, y_ramp1, length, rise, rise + base, _C_TOP))
    if bw > 1e-4:  # solid strips beside the ramp and the plateau
      geoms.append(_slab(body, 0.0, x_in0, y_ramp0, length, 0.0, base, _C_GROUND))
      geoms.append(_slab(body, x_in1, width, y_ramp0, length, 0.0, base, _C_GROUND))

    return TerrainOutput(origin=np.array([cx, y_spawn, 0.0]), geometries=geoms)


# --------------------------------------------------------------------------- #
# 2. Kicker (fly-off ramp).
# --------------------------------------------------------------------------- #
@dataclass(kw_only=True)
class KickerTerrainCfg(SubTerrainCfg):
  """Run-up, ramp, launch lip, then a lower landing platform (fly-off skill).

  Layout along +y: ground ``[0, y_ramp0]`` -> ramp ``[y_ramp0, y_ramp1]`` ->
  lip ``[y_ramp1, y_lip1]`` -> landing ``[y_lip1, size[1]]``.  The lip is a
  short horizontal pad at ``lip_height``; the landing platform sits
  ``landing_drop`` below it (never below z=0), so the robot has to fly a short
  distance and absorb the drop.

  Attributes:
    approach_length: Flat run-up between the spawn point and the ramp toe,
      metres.
    ramp_length: Horizontal run of the ramp, metres.
    lip_length: Length of the launch pad at the top, metres.
    lip_height_range: Lip height above z=0 in metres, interpolated by
      difficulty.
    landing_drop_range: Height of the landing platform below the lip in metres,
      interpolated by difficulty.
    border_width: Lateral inset of the raised features, metres.  **Leave at 0**
      for the same reason as :class:`SlopeRunTerrainCfg`: the strip left at z=0
      beside the ramp/lip is a step for a 0.26 m wheel track, not a guard rail.
    base_depth: Thickness of the solid ground under every surface, metres.
  """

  approach_length: float = 0.35
  ramp_length: float = 0.42
  lip_length: float = 0.10
  lip_height_range: tuple[float, float] = (0.02, 0.12)
  landing_drop_range: tuple[float, float] = (0.04, 0.10)
  border_width: float = 0.0
  base_depth: float = 0.60

  def function(
      self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Build the patch geometry.

    Args:
      difficulty: Generator difficulty in ``[0, 1]``.
      spec: Scene spec owning the ``terrain`` body.
      rng: Generator RNG (unused, kept for the interface).

    Returns:
      The spawn origin (patch centre, ``z = 0``) and the patch geometries.
    """
    del rng
    body = spec.body("terrain")
    width, length = float(self.size[0]), float(self.size[1])
    t = _fraction(difficulty)
    base = max(0.05, float(self.base_depth))
    bw = _clamp(float(self.border_width), 0.0, 0.40 * min(width, length))
    cx, y_spawn = width / 2.0, length / 2.0

    lip_h = max(0.005, _interp(self.lip_height_range, t))
    drop = max(0.0, _interp(self.landing_drop_range, t))
    landing_top = max(lip_h - drop, 0.0)

    # y stations, each clamped by the room left in front of it.
    y_ramp0 = min(y_spawn + max(0.0, float(self.approach_length)), length - 0.55)
    y_ramp0 = max(y_ramp0, y_spawn)
    y_ramp1 = y_ramp0 + min(
        max(0.05, float(self.ramp_length)), max(0.05, (length - y_ramp0) * 0.45)
    )
    y_lip1 = y_ramp1 + min(
        max(0.02, float(self.lip_length)), max(0.02, (length - y_ramp1) * 0.40)
    )

    x_in0, x_in1 = bw, width - bw
    geoms = [
        _slab(body, 0.0, width, 0.0, y_ramp0, 0.0, base, _C_GROUND),
        _ramp(spec, body, x_in0, x_in1, y_ramp0, y_ramp1, 0.0, lip_h, base, _C_RAMP),
        _slab(body, x_in0, x_in1, y_ramp1, y_lip1, lip_h, lip_h + base, _C_LIP),
        _slab(
            body,
            x_in0,
            x_in1,
            y_lip1,
            length,
            landing_top,
            landing_top + base,
            _C_LANDING,
        ),
    ]
    if bw > 1e-4:  # solid strips beside the raised features
      geoms.append(_slab(body, 0.0, x_in0, y_ramp0, length, 0.0, base, _C_GROUND))
      geoms.append(_slab(body, x_in1, width, y_ramp0, length, 0.0, base, _C_GROUND))

    return TerrainOutput(origin=np.array([cx, y_spawn, 0.0]), geometries=geoms)


# --------------------------------------------------------------------------- #
# 3. Gap (long jump while running).
# --------------------------------------------------------------------------- #
@dataclass(kw_only=True)
class GapTerrainCfg(SubTerrainCfg):
  """Run-up, a full-width trench, then an equally high landing platform.

  The trench spans the whole patch width on purpose: a narrower trench would
  leave a strip of ground at z=0 that the robot could ride across, and the
  skill being trained is the jump, not the detour.

  Attributes:
    runway_length: Flat ground between the spawn point and the trench, metres.
    gap_width_range: Trench width in metres, interpolated by difficulty.
    pit_depth_range: Trench depth below z=0 in metres, interpolated by
      difficulty.  Kept at **0.30 m minimum on purpose**: a shallower trench
      traps the robot for the rest of the episode instead of ending it.  The
      ``TerrainHeightSensor`` measures the distance to the trench floor, so a
      robot standing in the trench still reads a normal body height and
      ``low_base_relative`` never fires; and the trench walls are vertical
      boxes, which a 28.6 mm wheel cannot climb.  At 0.30 m the landing speed
      is ``sqrt(2 * 9.81 * 0.30) = 2.4 m/s``, the legs bottom out and the
      chassis grounds, which the ``chassis_contact`` termination catches.
    min_landing_length: Landing platform length guaranteed after the trench,
      metres.
    base_depth: Thickness of the solid ground under the trench floor, metres.
  """

  runway_length: float = 0.50
  gap_width_range: tuple[float, float] = (0.02, 0.30)
  pit_depth_range: tuple[float, float] = (0.30, 0.55)
  min_landing_length: float = 0.35
  base_depth: float = 0.60

  def function(
      self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Build the patch geometry.

    Args:
      difficulty: Generator difficulty in ``[0, 1]``.
      spec: Scene spec owning the ``terrain`` body.
      rng: Generator RNG (unused, kept for the interface).

    Returns:
      The spawn origin (patch centre, ``z = 0``) and the patch geometries.
    """
    del rng
    body = spec.body("terrain")
    width, length = float(self.size[0]), float(self.size[1])
    t = _fraction(difficulty)
    base = max(0.05, float(self.base_depth))
    cx, y_spawn = width / 2.0, length / 2.0

    min_landing = max(0.05, float(self.min_landing_length))
    gap = min(
        max(0.0, _interp(self.gap_width_range, t)),
        max(0.0, length - y_spawn - min_landing),
    )
    runway = min(
        max(0.0, float(self.runway_length)), max(0.0, length - gap - y_spawn)
    )
    pit = max(0.05, _interp(self.pit_depth_range, t))

    y_gap0 = y_spawn + runway
    y_gap1 = y_gap0 + gap
    if gap < 1e-4:  # degenerate: no trench, one continuous surface
      geoms = [_slab(body, 0.0, width, 0.0, length, 0.0, base, _C_GROUND)]
    else:
      geoms = [
          _slab(body, 0.0, width, 0.0, y_gap0, 0.0, base, _C_GROUND),
          _slab(body, 0.0, width, y_gap1, length, 0.0, base, _C_GROUND),
          _slab(body, 0.0, width, y_gap0, y_gap1, -pit, base, _C_PIT),
      ]

    return TerrainOutput(origin=np.array([cx, y_spawn, 0.0]), geometries=geoms)


# --------------------------------------------------------------------------- #
# 4. Raised platform (drop-off landing).
# --------------------------------------------------------------------------- #
@dataclass(kw_only=True)
class DropPlatformTerrainCfg(SubTerrainCfg):
  """Raised platform; running off its edge is the drop the robot must absorb.

  The robot spawns *on* the platform, so ``origin.z`` equals the platform
  height.  The platform runs the full patch width, so the only way forward is
  over the edge.

  Attributes:
    platform_height_range: Platform height above the lower floor in metres,
      interpolated by difficulty.
    platform_ahead: Platform length between the spawn point and the edge,
      metres.
    min_lower_length: Lower floor length guaranteed past the edge, metres.
    base_depth: Thickness of the solid ground under the lower floor, metres.
  """

  platform_height_range: tuple[float, float] = (0.03, 0.20)
  platform_ahead: float = 0.75
  min_lower_length: float = 0.30
  base_depth: float = 0.60

  def function(
      self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Build the patch geometry.

    Args:
      difficulty: Generator difficulty in ``[0, 1]``.
      spec: Scene spec owning the ``terrain`` body.
      rng: Generator RNG (unused, kept for the interface).

    Returns:
      The spawn origin (patch centre, ``z = platform height``) and geometries.
    """
    del rng
    body = spec.body("terrain")
    width, length = float(self.size[0]), float(self.size[1])
    t = _fraction(difficulty)
    base = max(0.05, float(self.base_depth))
    cx, y_spawn = width / 2.0, length / 2.0

    height = max(0.005, _interp(self.platform_height_range, t))
    y_edge = min(
        y_spawn + max(0.10, float(self.platform_ahead)),
        length - max(0.05, float(self.min_lower_length)),
    )
    y_edge = max(y_edge, y_spawn + 0.05)  # the spawn must stay on the platform

    geoms = [
        _slab(body, 0.0, width, 0.0, y_edge, height, height + base, _C_PLATFORM),
        _slab(body, 0.0, width, y_edge, length, 0.0, base, _C_LOWER),
    ]
    return TerrainOutput(origin=np.array([cx, y_spawn, height]), geometries=geoms)


# --------------------------------------------------------------------------- #
# 5. Ledge (hop up a step).
# --------------------------------------------------------------------------- #
@dataclass(kw_only=True)
class LedgeTerrainCfg(SubTerrainCfg):
  """Low runway plus one tall step to hop onto (vertical / short jump skill).

  The step is a vertical face spanning the full patch width, so it cannot be
  walked around; above one wheel radius (28.6 mm) it cannot be rolled over
  either, which is what forces the hop.

  Attributes:
    step_height_range: Step height in metres, interpolated by difficulty.
    runway_length: Low ground between the spawn point and the step face,
      metres.
    min_plateau_length: Raised plateau length guaranteed past the step face,
      metres.
    base_depth: Thickness of the solid ground under the plateau, metres.
  """

  step_height_range: tuple[float, float] = (0.03, 0.15)
  runway_length: float = 0.60
  min_plateau_length: float = 0.30
  base_depth: float = 0.60

  def function(
      self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Build the patch geometry.

    Args:
      difficulty: Generator difficulty in ``[0, 1]``.
      spec: Scene spec owning the ``terrain`` body.
      rng: Generator RNG (unused, kept for the interface).

    Returns:
      The spawn origin (patch centre, ``z = 0``) and the patch geometries.
    """
    del rng
    body = spec.body("terrain")
    width, length = float(self.size[0]), float(self.size[1])
    t = _fraction(difficulty)
    base = max(0.05, float(self.base_depth))
    cx, y_spawn = width / 2.0, length / 2.0

    height = max(0.005, _interp(self.step_height_range, t))
    y_edge = min(
        y_spawn + max(0.10, float(self.runway_length)),
        length - max(0.05, float(self.min_plateau_length)),
    )
    y_edge = max(y_edge, y_spawn + 0.05)  # the spawn must stay on the low side

    geoms = [
        _slab(body, 0.0, width, 0.0, y_edge, 0.0, base, _C_GROUND),
        _slab(body, 0.0, width, y_edge, length, height, height + base, _C_STEP),
    ]
    return TerrainOutput(origin=np.array([cx, y_spawn, 0.0]), geometries=geoms)


# --------------------------------------------------------------------------- #
# Registry shared with ``terrains_cfg`` and ``tools/preview_terrains.py``.
# --------------------------------------------------------------------------- #
#: ``(column key, cfg class, spawning proportion)`` in generator column order.
#: The flat baseline column (``BoxFlatTerrainCfg``) is prepended by
#: ``terrains_cfg``; it lives there because the class ships with mjlab.
SUB_TERRAIN_SPECS: tuple[tuple[str, type[SubTerrainCfg], float], ...] = (
    ("slope", SlopeRunTerrainCfg, 0.20),
    ("kicker", KickerTerrainCfg, 0.20),
    ("gap", GapTerrainCfg, 0.20),
    ("drop", DropPlatformTerrainCfg, 0.15),
    ("ledge", LedgeTerrainCfg, 0.10),
)


def make_sub_terrains(
    size: tuple[float, float] = DEFAULT_SIZE,
) -> dict[str, SubTerrainCfg]:
  """Instantiate the custom columns with their spawning proportions.

  Args:
    size: Patch size ``(width, course length)`` in metres.

  Returns:
    Ordered mapping of column key -> configured sub-terrain.
  """
  return {
      key: cls(proportion=proportion, size=tuple(size))
      for key, cls, proportion in SUB_TERRAIN_SPECS
  }


__all__ = [
    "DEFAULT_SIZE",
    "SUB_TERRAIN_SPECS",
    "DropPlatformTerrainCfg",
    "GapTerrainCfg",
    "KickerTerrainCfg",
    "LedgeTerrainCfg",
    "SlopeRunTerrainCfg",
    "make_sub_terrains",
]
