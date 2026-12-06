"""Render the wheel-leg parkour terrain set with CPU MuJoCo only.

Why this exists
---------------
``mjlab`` / ``mujoco_warp`` are not installed on this machine (and must not be:
training runs elsewhere), so the terrains in ``wheelleg_ppo/tasks/terrains.py``
cannot be inspected by spawning the real task.  They are nevertheless plain
MuJoCo geometry generators, so this tool:

1. installs a **minimal stand-in for the mjlab terrain protocol** in
   ``sys.modules`` (``SubTerrainCfg`` / ``TerrainGeometry`` / ``TerrainOutput``
   plus a flat ``BoxFlatTerrainCfg``), which is all ``terrains.py`` imports;
2. loads ``terrains.py`` straight from its file path (bypassing the package
   ``__init__``, which does import mjlab);
3. calls every sub-terrain's ``function(difficulty, spec, rng)`` and shifts each
   patch exactly like ``terrain_generator.py:311`` does (``geom.pos +=
   world_position``) -- the same corner-anchored namespace the generator uses;
4. **self-checks** each patch: geometry stays inside the patch footprint, no
   NaN / non-positive sizes, and the declared ``origin.z`` really is the support
   surface under the spawn point.  The last one is measured with a MuJoCo ray
   cast straight down from the spawn ``(x, y)`` -- that is exactly the failure
   mode that makes a robot spawn buried or hovering, and a 4 mm spawn noise
   cannot hide it;
5. renders one side-on profile PNG per (terrain, difficulty) from an isolated
   model of that patch, plus one overview of the whole grid, each with a 62 mm
   reference box standing in for the robot so the scale can be judged by eye.

Usage
-----
    python src/ppo/tools/preview_terrains.py

Outputs go to ``src/ppo/docs/terrain_preview/``.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PPO_ROOT = HERE.parent
TERRAINS_PY = PPO_ROOT / "wheelleg_ppo" / "tasks" / "terrains.py"
OUT_DIR = PPO_ROOT / "docs" / "terrain_preview"

#: Difficulty levels rendered per terrain column.
DIFFICULTIES = (0.0, 0.5, 1.0)

#: World-space spacing between neighbouring patches in the overview, metres.
GAP_X = 0.45
GAP_Y = 0.45

#: Reference box standing in for the robot: 62 mm tall, ~0.09 x 0.10 m footprint.
ROBOT_SIZE = (0.09, 0.10, 0.062)

#: Tolerance for the "origin.z is the support surface" check, metres.
ORIGIN_TOL = 1e-6

#: Offscreen framebuffer / preview image size, pixels.
RENDER_WIDTH = 900
RENDER_HEIGHT = 620


# --------------------------------------------------------------------------- #
# mjlab protocol stand-in.
# --------------------------------------------------------------------------- #
def _install_mjlab_stub() -> dict[str, type]:
  """Register minimal ``mjlab.terrains`` stand-ins in ``sys.modules``.

  Returns:
    Mapping with ``SubTerrainCfg``, ``TerrainGeometry``, ``TerrainOutput`` and
    ``BoxFlatTerrainCfg`` (the stub versions actually in use).
  """

  @dataclass
  class SubTerrainCfg:
    """Stand-in for ``mjlab.terrains.SubTerrainCfg`` (fields only)."""

    proportion: float = 1.0
    size: tuple[float, float] = (10.0, 10.0)
    flat_patch_sampling: dict | None = None

    def function(self, difficulty, spec, rng):  # noqa: ANN001, ANN201
      raise NotImplementedError

  @dataclass
  class TerrainGeometry:
    """Stand-in for ``mjlab.terrains.terrain_generator.TerrainGeometry``."""

    geom: object | None = None
    hfield: object | None = None
    color: tuple[float, float, float, float] | None = None

  @dataclass
  class TerrainOutput:
    """Stand-in for ``mjlab.terrains.terrain_generator.TerrainOutput``."""

    origin: np.ndarray
    geometries: list
    flat_patches: dict | None = None

  @dataclass(kw_only=True)
  class BoxFlatTerrainCfg(SubTerrainCfg):
    """Stand-in for mjlab's flat terrain: one box whose top face is at z=0."""

    def function(self, difficulty, spec, rng):  # noqa: ANN001, ANN201
      del difficulty, rng
      body = spec.body("terrain")
      width, length = float(self.size[0]), float(self.size[1])
      geom = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          # Left unnamed on purpose: mjlab's BoxFlatTerrainCfg does the same and
          # lets the generator name the geom ("terrain_<i>").
          size=(width / 2.0, length / 2.0, 0.5),
          pos=(width / 2.0, length / 2.0, -0.5),
      )
      geom.rgba = (0.55, 0.55, 0.58, 1.0)
      return TerrainOutput(
          origin=np.array([width / 2.0, length / 2.0, 0.0]),
          geometries=[TerrainGeometry(geom=geom, color=(0.55, 0.55, 0.58, 1.0))],
      )

  mjlab = types.ModuleType("mjlab")
  terrains_mod = types.ModuleType("mjlab.terrains")
  generator_mod = types.ModuleType("mjlab.terrains.terrain_generator")

  terrains_mod.SubTerrainCfg = SubTerrainCfg
  terrains_mod.BoxFlatTerrainCfg = BoxFlatTerrainCfg
  terrains_mod.TerrainGeneratorCfg = object
  terrains_mod.TerrainEntityCfg = object
  terrains_mod.terrain_generator = generator_mod

  generator_mod.SubTerrainCfg = SubTerrainCfg
  generator_mod.TerrainGeometry = TerrainGeometry
  generator_mod.TerrainOutput = TerrainOutput

  sys.modules["mjlab"] = mjlab
  sys.modules["mjlab.terrains"] = terrains_mod
  sys.modules["mjlab.terrains.terrain_generator"] = generator_mod

  return {
      "SubTerrainCfg": SubTerrainCfg,
      "TerrainGeometry": TerrainGeometry,
      "TerrainOutput": TerrainOutput,
      "BoxFlatTerrainCfg": BoxFlatTerrainCfg,
  }


def _load_terrains_module():
  """Import ``tasks/terrains.py`` by path, without importing its package."""
  spec = importlib.util.spec_from_file_location("wl_parkour_terrains", TERRAINS_PY)
  if spec is None or spec.loader is None:  # pragma: no cover - defensive
    raise RuntimeError(f"Cannot load {TERRAINS_PY}")
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


# --------------------------------------------------------------------------- #
# Geometry helpers.
# --------------------------------------------------------------------------- #
def _quat_matrix(quat: np.ndarray) -> np.ndarray:
  """Rotation matrix of a MuJoCo ``(w, x, y, z)`` quaternion."""
  w, x, y, z = (float(v) for v in quat)
  return np.array(
      [
          [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
      ]
  )


def _box_aabb(
    pos: np.ndarray, quat: np.ndarray, half: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """World-axis AABB of an (optionally rotated) box."""
  rotation = _quat_matrix(quat)
  signs = np.array(list(np.ndindex(2, 2, 2)), dtype=float) * 2.0 - 1.0
  corners = (signs * np.asarray(half)) @ rotation.T + np.asarray(pos)
  return corners.min(axis=0), corners.max(axis=0)


def _ray_down(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    x: float,
    y: float,
    z_top: float,
    body_exclude: int,
) -> tuple[float, int]:
  """Cast a ray straight down; returns ``(distance, geom_id)`` (-1 if missed)."""
  geom_id = np.zeros(1, dtype=np.int32)
  distance = mujoco.mj_ray(
      model,
      data,
      np.array([x, y, z_top], dtype=float),
      np.array([0.0, 0.0, -1.0], dtype=float),
      np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),  # geom group 0 = terrain
      1,  # static geoms
      body_exclude,
      geom_id,
  )
  return float(distance), int(geom_id[0])


# --------------------------------------------------------------------------- #
# Patch bookkeeping.
# --------------------------------------------------------------------------- #
@dataclass
class Patch:
  """One terrain patch and the results of its checks."""

  name: str
  difficulty: float
  world: np.ndarray  # patch corner in world coordinates, (3,)
  origin_local: np.ndarray  # spawn origin in patch-local coordinates, (3,)
  geom_count: int
  feature: str  # human readable size of the trained feature
  problems: list[str]
  #: Height of the first surface under the spawn point, measured with a ray cast
  #: (``nan`` if the ray missed).  Must equal ``origin_local[2]``.
  measured_z: float = float("nan")

  @property
  def origin_world(self) -> np.ndarray:
    """Spawn origin in world coordinates."""
    return self.origin_local + self.world


def _describe(name: str, difficulty: float, mod) -> str:
  """Human-readable feature size of one (terrain, difficulty) pair."""
  t = difficulty
  if name == "slope":
    angle = mod._interp(mod.SlopeRunTerrainCfg().slope_angle_range, t)
    return f"angle={angle:5.1f} deg"
  if name == "kicker":
    lip = mod._interp(mod.KickerTerrainCfg().lip_height_range, t)
    drop = mod._interp(mod.KickerTerrainCfg().landing_drop_range, t)
    return f"lip={lip * 1000:5.1f} mm drop={drop * 1000:4.1f} mm"
  if name == "gap":
    gap = mod._interp(mod.GapTerrainCfg().gap_width_range, t)
    pit = mod._interp(mod.GapTerrainCfg().pit_depth_range, t)
    return f"gap={gap * 1000:5.1f} mm pit={pit * 1000:5.1f} mm"
  if name == "drop":
    height = mod._interp(mod.DropPlatformTerrainCfg().platform_height_range, t)
    return f"height={height * 1000:5.1f} mm"
  if name == "ledge":
    step = mod._interp(mod.LedgeTerrainCfg().step_height_range, t)
    return f"step={step * 1000:5.1f} mm"
  return "baseline (flat)"


# --------------------------------------------------------------------------- #
# Scene assembly.
# --------------------------------------------------------------------------- #
def _new_spec() -> mujoco.MjSpec:
  """Spec with a raised offscreen framebuffer and workable lighting."""
  spec = mujoco.MjSpec()
  # Default offscreen framebuffer is 640x480; mujoco.Renderer reads these.
  spec.visual.global_.offwidth = RENDER_WIDTH
  spec.visual.global_.offheight = RENDER_HEIGHT
  # Headlight follows the camera; ambient keeps the shadow side readable.
  spec.visual.headlight.ambient = [0.28, 0.28, 0.30]
  spec.visual.headlight.diffuse = [0.35, 0.35, 0.35]
  spec.visual.headlight.specular = [0.10, 0.10, 0.10]
  for direction, diffuse in (
      ((0.35, 0.45, -0.82), (0.55, 0.55, 0.55)),
      ((-0.55, -0.35, -0.75), (0.25, 0.25, 0.30)),
  ):
    light = spec.worldbody.add_light()
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.pos = [0.0, 0.0, 4.0]
    light.dir = list(direction)
    light.diffuse = list(diffuse)
    # Shadows off: the shadow map acne shows up as moire on the flat surfaces,
    # and relief is already legible from the shading.
    light.castshadow = False
  return spec


def _emit_patch(
    spec: mujoco.MjSpec,
    ref_body: mujoco.MjsBody,
    name: str,
    cls: type,
    difficulty: float,
    world: np.ndarray,
    size: tuple[float, float],
    mod,
    mesh_verts: dict[str, np.ndarray],
) -> Patch:
  """Call one sub-terrain, offset its geoms into ``world`` and check them.

  Args:
    spec: Shared spec (already owns the ``terrain`` body).
    ref_body: Body receiving the robot reference box.
    name: Column key.
    cls: Sub-terrain cfg class.
    difficulty: Difficulty in ``[0, 1]``.
    world: Patch corner offset, ``(3,)``.
    size: Patch ``(width, length)`` in metres.
    mod: The loaded ``terrains.py`` module (for feature descriptions).
    mesh_verts: Cache of mesh name -> vertices (filled in as patches are built).

  Returns:
    The :class:`Patch` record, with any geometry problems listed.
  """
  width, length = size
  cfg = cls(proportion=1.0, size=(width, length))
  output = cfg.function(difficulty, spec, np.random.default_rng(0))
  for mesh in spec.meshes:
    if mesh.name and mesh.name not in mesh_verts:
      mesh_verts[mesh.name] = np.asarray(mesh.uservert, dtype=float).reshape(-1, 3)

  problems: list[str] = []
  for entry in output.geometries:
    geom = entry.geom
    if geom is None:
      continue
    # Exactly what terrain_generator.py:311 does.
    geom.pos = np.array(geom.pos, dtype=float) + world

    pos = np.array(geom.pos, dtype=float)
    quat = np.array(geom.quat, dtype=float)
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(quat))):
      problems.append(f"non-finite transform (geom {geom.name!r})")
      continue
    if geom.type == int(mujoco.mjtGeom.mjGEOM_MESH):
      verts = mesh_verts.get(geom.meshname)
      if verts is None:
        problems.append(f"mesh {geom.meshname!r} has no vertices")
        continue
      if not np.allclose(quat, (1.0, 0.0, 0.0, 0.0)):
        verts = verts @ _quat_matrix(quat).T
      lo, hi = (verts + pos).min(axis=0), (verts + pos).max(axis=0)
    else:
      half = np.array(geom.size, dtype=float)
      if not np.all(np.isfinite(half)) or np.any(half <= 0.0):
        problems.append(f"non-positive size on {geom.name!r}: {half}")
        continue
      lo, hi = _box_aabb(pos, quat, half)

    tol = 1e-6
    if (
        lo[0] < world[0] - tol
        or hi[0] > world[0] + width + tol
        or lo[1] < world[1] - tol
        or hi[1] > world[1] + length + tol
    ):
      problems.append(
          f"{geom.name!r} leaves the patch: x[{lo[0]:.3f},{hi[0]:.3f}] "
          f"y[{lo[1]:.3f},{hi[1]:.3f}]"
      )

  origin = np.array(output.origin, dtype=float)
  if not np.all(np.isfinite(origin)):
    problems.append("origin is not finite")

  ref = ref_body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      name=f"ref_{name}_{int(round(difficulty * 100)):03d}",
      size=tuple(s / 2.0 for s in ROBOT_SIZE),
      pos=(origin[0] + world[0], origin[1] + world[1],
           origin[2] + world[2] + ROBOT_SIZE[2] / 2.0),
  )
  ref.rgba = (0.20, 0.85, 0.35, 1.0)

  return Patch(
      name=name,
      difficulty=difficulty,
      world=world,
      origin_local=origin,
      geom_count=len(output.geometries),
      feature=_describe(name, difficulty, mod),
      problems=problems,
  )


def build_columns(mod, stub) -> list[tuple[str, type]]:
  """Column list in generator order: flat first, then the custom skills."""
  columns: list[tuple[str, type]] = [("flat", stub["BoxFlatTerrainCfg"])]
  columns += [(key, cls) for key, cls, _ in mod.SUB_TERRAIN_SPECS]
  return columns


def build_single(
    mod, stub, name: str, cls: type, difficulty: float, size: tuple[float, float]
) -> tuple[mujoco.MjSpec, Patch]:
  """Build an isolated one-patch model (one terrain, one difficulty)."""
  spec = _new_spec()
  body = spec.worldbody.add_body(name="terrain")
  del body
  ref_body = spec.worldbody.add_body(name="robot_ref")
  patch = _emit_patch(
      spec, ref_body, name, cls, difficulty, np.zeros(3), size, mod, {}
  )
  return spec, patch


def build_grid(
    mod, stub, size: tuple[float, float]
) -> tuple[mujoco.MjSpec, list[Patch]]:
  """Build one model holding every (terrain, difficulty) patch, laid out as a grid."""
  width, length = size
  spec = _new_spec()
  spec.worldbody.add_body(name="terrain")
  ref_body = spec.worldbody.add_body(name="robot_ref")

  mesh_verts: dict[str, np.ndarray] = {}
  patches: list[Patch] = []
  for col, (name, cls) in enumerate(build_columns(mod, stub)):
    for row, difficulty in enumerate(DIFFICULTIES):
      world = np.array([col * (width + GAP_X), row * (length + GAP_Y), 0.0])
      patches.append(
          _emit_patch(
              spec, ref_body, name, cls, difficulty, world, size, mod, mesh_verts
          )
      )
  return spec, patches


def check_spawn_support(
    model: mujoco.MjModel, data: mujoco.MjData, patches: list[Patch]
) -> None:
  """Verify that ``origin.z`` is the surface under the spawn point.

  Args:
    model: Compiled model.
    data: Its data.
    patches: Patches to check; ``problems`` is appended to in place.
  """
  ref_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_ref")
  for patch in patches:
    origin = patch.origin_world
    distance, geom_id = _ray_down(
        model, data, float(origin[0]), float(origin[1]), float(origin[2]) + 0.5, ref_id
    )
    if distance < 0.0:
      patch.problems.append("spawn ray hit nothing (hole under the spawn point)")
      continue
    hit_z = origin[2] + 0.5 - distance
    patch.measured_z = hit_z
    if abs(hit_z - origin[2]) > ORIGIN_TOL:
      patch.problems.append(
          f"origin.z={origin[2]:.5f} but the surface under the spawn is "
          f"{hit_z:.5f} (geom {geom_id})"
      )


# --------------------------------------------------------------------------- #
# Rendering.
# --------------------------------------------------------------------------- #
def _camera(target: np.ndarray, distance: float, azimuth: float, elevation: float):
  """Build a free camera looking at ``target``."""
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.lookat[:] = target
  cam.distance = distance
  cam.azimuth = azimuth
  cam.elevation = elevation
  return cam


def _label(image: np.ndarray, lines: list[str]) -> np.ndarray:
  """Draw text lines in the top-left corner of an RGB image."""
  try:
    from PIL import Image, ImageDraw, ImageFont
  except ImportError:  # pragma: no cover - PIL ships with the tooling env
    return image

  canvas = Image.fromarray(image)
  draw = ImageDraw.Draw(canvas)
  try:
    font = ImageFont.load_default(size=19)
  except TypeError:  # Pillow < 10
    font = ImageFont.load_default()
  for index, text in enumerate(lines):
    draw.text(
        (10, 8 + index * 23),
        text,
        fill=(255, 255, 255),
        font=font,
        stroke_width=2,
        stroke_fill=(0, 0, 0),
    )
  return np.asarray(canvas)


def _save(path: Path, image: np.ndarray) -> None:
  """Write an RGB array as PNG (PIL if present, else a minimal encoder)."""
  try:
    from PIL import Image
  except ImportError:  # pragma: no cover
    Image = None
  if Image is not None:
    Image.fromarray(image).save(path)
    return
  import zlib  # pragma: no cover - fallback only

  height, width, _ = image.shape
  raw = b"".join(b"\x00" + image[y].tobytes() for y in range(height))

  def chunk(tag: bytes, payload: bytes) -> bytes:
    return (
        len(payload).to_bytes(4, "big")
        + tag
        + payload
        + zlib.crc32(tag + payload).to_bytes(4, "big")
    )

  png = b"\x89PNG\r\n\x1a\n"
  png += chunk(
      b"IHDR",
      width.to_bytes(4, "big")
      + height.to_bytes(4, "big")
      + bytes([8, 2, 0, 0, 0]),
  )
  png += chunk(b"IDAT", zlib.compress(raw, 6))
  png += chunk(b"IEND", b"")
  path.write_bytes(png)


def _render(model: mujoco.MjModel, cam, renderer=None) -> np.ndarray:
  """Render one frame with the given camera."""
  own = renderer is None
  if own:
    renderer = mujoco.Renderer(model, height=RENDER_HEIGHT, width=RENDER_WIDTH)
    for flag in ("mjRND_SHADOW",):
      try:
        renderer.scene.flags[getattr(mujoco.mjtRndFlag, flag)] = 1
      except (AttributeError, IndexError):  # pragma: no cover
        pass
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  renderer.update_scene(data, camera=cam)
  image = renderer.render()
  if own:
    renderer.close()
  return image


def render_details(
    mod, stub, size: tuple[float, float], out_dir: Path, verbose: bool
) -> tuple[list[Path], list[Patch]]:
  """Render one profile view per (terrain, difficulty) from isolated models."""
  written: list[Path] = []
  patches: list[Patch] = []
  width, length = size

  for name, cls in build_columns(mod, stub):
    for difficulty in DIFFICULTIES:
      spec, patch = build_single(mod, stub, name, cls, difficulty, size)
      model = spec.compile()
      data = mujoco.MjData(model)
      mujoco.mj_forward(model, data)
      check_spawn_support(model, data, [patch])
      patches.append(patch)

      # Side view: MuJoCo puts the camera at
      # lookat + distance * (cos(el)*cos(az), cos(el)*sin(az), sin(el)) and the
      # screen-right axis is up x forward, so azimuth ~ 180 sits on the -x side
      # with +y pointing right: the course reads left-to-right as
      # run-up -> feature -> landing, which is the direction it is traversed.
      target = np.array([width / 2.0, length / 2.0, 0.07])
      cam = _camera(target, distance=2.70, azimuth=168.0, elevation=-22.0)
      image = _render(model, cam)
      image = _label(
          image,
          [
              f"{name}   difficulty={difficulty:.2f}",
              patch.feature,
              f"origin.z={patch.origin_local[2] * 1000:+.1f} mm   "
              f"spawn surface={patch.measured_z * 1000:+.1f} mm   "
              f"geoms={patch.geom_count}",
              "green box = robot (62 mm tall)   course runs +y (away right)",
          ],
      )
      path = out_dir / f"{name}_d{int(round(difficulty * 100)):03d}.png"
      _save(path, image)
      written.append(path)
      if verbose:
        print(f"  wrote {path.name}")
  return written, patches


def render_overview(
    mod, stub, size: tuple[float, float], out_dir: Path, verbose: bool
) -> Path:
  """Render the whole column x row grid in one image."""
  width, length = size
  spec, patches = build_grid(mod, stub, size)
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  check_spawn_support(model, data, patches)

  grid_x = len(build_columns(mod, stub)) * (width + GAP_X)
  grid_y = len(DIFFICULTIES) * (length + GAP_Y)
  target = np.array([grid_x / 2.0 - GAP_X / 2.0, grid_y / 2.0 - GAP_Y / 2.0, 0.0])
  renderer = mujoco.Renderer(model, height=RENDER_HEIGHT, width=RENDER_WIDTH)
  try:
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
  except (AttributeError, IndexError):  # pragma: no cover
    pass
  cam = _camera(
      target,
      distance=1.05 * math.hypot(grid_x, grid_y) / 2.0 + 1.5,
      azimuth=-118.0,
      elevation=-34.0,
  )
  renderer.update_scene(data, camera=cam)
  image = renderer.render()
  renderer.close()

  names = [name for name, _ in build_columns(mod, stub)]
  legend = [
      "parkour terrain grid",
      f"x+ (upper right) = {' | '.join(names)}",
      f"y+ (lower right) = difficulty {' / '.join(f'{d:.1f}' for d in DIFFICULTIES)}",
  ]
  image = _label(image, legend)
  path = out_dir / "overview.png"
  _save(path, image)
  if verbose:
    print(f"  wrote {path.name}")
  return path


# --------------------------------------------------------------------------- #
# Entry point.
# --------------------------------------------------------------------------- #
def _print_table(patches: list[Patch]) -> int:
  """Print the per-patch check table; returns the number of problems."""
  header = (
      f"{'terrain':7s} {'d':>4s}  {'feature':31s} {'origin.z':>9s} "
      f"{'spawn z':>9s} {'geoms':>5s}"
  )
  print(header)
  print("-" * (len(header) + 8))
  failures = 0
  for patch in patches:
    status = "OK" if not patch.problems else "FAIL"
    print(
        f"{patch.name:7s} {patch.difficulty:4.2f}  {patch.feature:31s} "
        f"{patch.origin_local[2] * 1000:8.1f} {patch.measured_z * 1000:8.1f} "
        f"{patch.geom_count:5d}  {status}"
    )
    for problem in patch.problems:
      failures += 1
      print(f"        ! {problem}")
  print("(origin.z and spawn z in mm; they must be identical)")
  return failures


def main(argv: list[str] | None = None) -> int:
  """Build every terrain, self-check it, then render the previews."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--out", type=Path, default=OUT_DIR, help="output directory")
  parser.add_argument("--quiet", action="store_true", help="less console output")
  args = parser.parse_args(argv)
  verbose = not args.quiet

  if not TERRAINS_PY.exists():
    print(f"cannot find {TERRAINS_PY}", file=sys.stderr)
    return 2

  stub = _install_mjlab_stub()
  mod = _load_terrains_module()
  size = (float(mod.DEFAULT_SIZE[0]), float(mod.DEFAULT_SIZE[1]))

  args.out.mkdir(parents=True, exist_ok=True)
  detail_paths, detail_patches = render_details(
      mod, stub, size, args.out, verbose
  )
  overview_path = render_overview(mod, stub, size, args.out, verbose)

  print(
      f"\n{len(detail_patches)} patches "
      f"({len(detail_patches) // len(DIFFICULTIES)} terrains x "
      f"{len(DIFFICULTIES)} difficulties), patch {size[0]} x {size[1]} m"
  )
  failures = _print_table(detail_patches)

  summary = args.out / "_summary.md"
  lines = [
      "# Parkour terrain preview",
      "",
      f"Generated by `tools/preview_terrains.py`; patch {size[0]} x {size[1]} m.",
      "",
      "| terrain | difficulty | feature | origin.z (mm) | spawn surface (mm) "
      "| geoms | checks |",
      "| --- | --- | --- | --- | --- | --- | --- |",
  ]
  for patch in detail_patches:
    lines.append(
        f"| {patch.name} | {patch.difficulty:.2f} | {patch.feature} | "
        f"{patch.origin_local[2] * 1000:+.1f} | {patch.measured_z * 1000:+.1f} | "
        f"{patch.geom_count} | {'OK' if not patch.problems else 'FAIL'} |"
    )
  summary.write_text("\n".join(lines) + "\n", encoding="utf-8")

  print(f"\n{len(detail_paths) + 1} images -> {args.out}")
  print(f"  overview: {overview_path.name}, summary: {summary.name}")
  if failures:
    print(f"{failures} geometry problem(s) found", file=sys.stderr)
    return 1
  print("all geometry checks passed")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
