"""Measure the true leg-length range of the wheel-leg MJCF and verify the poses.

Why this exists
---------------
``tasks/kinematics.py`` used to declare ``LEG_LENGTH_RANGE = (0.052, 0.070)``:
the narrow, near-nominal band the classic LQR/PID controller of ``src/lqr``
worked in.  The mechanism itself unfolds much further (the two calf links line
up, which puts the wheel centre ~0.2 m below the hips), and the complex-terrain
task trains over 0.06-0.10 m, so the real numbers matter.

This tool measures them from the compiled MJCF with CPU MuJoCo (no GPU needed),
cross-checks the analytic 4-bar FK against the simulator, and prints the
constants that ``tasks/robot.py`` / ``tasks/kinematics.py`` need:

    python src/ppo/tools/check_leg_geometry.py

What it reports
---------------
* tyre radius, and the standing base height implied by the asset
* reachable ``L0`` over both hips (analytic sweep)
* the symmetric ("leg vertical") extension branch used by the task:
  ``L0 -> (hip angles, knee angles)``, base height and static hip torque
* the design stance at ``DEFAULT_LEG_LENGTH`` (0.07 m) for ``robot.py``
* an independent MuJoCo check: writing the pose into ``qpos`` must close both
  ``<connect>`` loops and put the wheel centre where the analytic FK says.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

XML_PATH = (
    Path(__file__).resolve().parents[1] / "wheelleg_ppo" / "assets" / "wheelleg.xml"
)

GRAVITY = 9.81

#: (name, hipA, hipE, calfA, calfE, wheel, loop_index)  — same as tasks/kinematics.py
LEGS = (
    ("L", "thigh_joint_1", "thigh_joint_2", "calf_joint_1", "calf_joint_2", "wheel_link_1", 1),
    ("R", "thigh_joint_4", "thigh_joint_3", "calf_joint_4", "calf_joint_3", "wheel_link_2", 2),
)

#: Planar 4-bar constants, copied verbatim from tasks/kinematics.py.
GEOMETRY = (
    dict(
        A=(-0.0395, 0.0365),
        E=(0.039440290, 0.036429861),
        l1=0.072500018,
        l2=0.139999966,
        l3=0.139999966,
        l4=0.072500018,
        phiA0=2.614512216,
        phiE0=0.547072464,
        sA=-1.0,
        sE=-1.0,
        L0_nominal=0.059056716,
    ),
    dict(
        A=(-0.0395, 0.0365),
        E=(0.0395, 0.0365),
        l1=0.0725,
        l2=0.14,
        l3=0.14,
        l4=0.0725,
        phiA0=2.444806863,
        phiE0=0.509295832,
        sA=1.0,
        sE=1.0,
        L0_nominal=0.057812776,
    ),
)

#: Base frame of the exported MJCF: +x lateral, +y world-up, -z world-forward.
UP_AXIS = 1
FWD_AXIS = 2

#: Training / deployment leg-length command range (metres).
CMD_LEG_LENGTH = (0.060, 0.100)
DEFAULT_LEG_LENGTH = 0.070


# --------------------------------------------------------------------------- FK
def leg_fk(geom: dict, q_a: float, q_e: float) -> tuple[float, float, float, float]:
  """Port of ``kinematics.leg_fk``: -> (L0, tilt, C_forward, C_up)."""
  phi1 = geom["phiA0"] + geom["sA"] * q_a
  phi4 = geom["phiE0"] + geom["sE"] * q_e
  a = np.array(geom["A"], dtype=np.float64)
  e = np.array(geom["E"], dtype=np.float64)
  b = a + geom["l1"] * np.array([math.cos(phi1), math.sin(phi1)])
  d = e + geom["l4"] * np.array([math.cos(phi4), math.sin(phi4)])

  delta = d - b
  dist = float(np.linalg.norm(delta))
  l2, l3 = geom["l2"], geom["l3"]
  dist = min(max(dist, abs(l2 - l3) + 1e-9), l2 + l3 - 1e-9)
  ex = delta / dist
  along = (l2 * l2 - l3 * l3 + dist * dist) / (2.0 * dist)
  height = math.sqrt(max(l2 * l2 - along * along, 0.0))
  base = b + along * ex
  normal = np.array([-ex[1], ex[0]])
  c1 = base + height * normal
  c2 = base - height * normal
  c = c1 if c1[1] < c2[1] else c2  # lower intersection: the assembled mechanism

  mid = 0.5 * (a + e)
  v = c - mid
  l0 = float(np.linalg.norm(v))
  tilt = math.atan2(v[0], -v[1])  # 0 == wheel straight below the hips
  return l0, tilt, float(c[0]), float(c[1])


def solve_hips_symmetric(geom: dict, l0_target: float) -> tuple[float, float]:
  """Hip angles that place the wheels ``l0_target`` below the hips (leg vertical).

  Parametrises the branch through the design stance by the knee-family angle
  ``phi4`` (``phi1 = pi - phi4``) and bisects on it.  ``phi4 = phiE0`` is the
  design stance (shortest, L0 ~ 0.059 m) and ``phi4 = -pi/2`` lines the calf
  links up with the thighs (longest, L0 ~ 0.207 m); L0 decreases monotonically
  with phi4 in between.
  """
  def l0_of(phi4: float) -> float:
    q_a = (math.pi - phi4 - geom["phiA0"]) / geom["sA"]
    q_e = (phi4 - geom["phiE0"]) / geom["sE"]
    return leg_fk(geom, q_a, q_e)[0]

  lo, hi = geom["phiE0"], -0.5 * math.pi - 1e-6
  l_lo, l_hi = l0_of(lo), l0_of(hi)
  if not (min(l_lo, l_hi) <= l0_target <= max(l_lo, l_hi)):
    raise ValueError(
      f"L0={l0_target:.4f} outside the symmetric branch [{l_lo:.4f}, {l_hi:.4f}]"
    )
  increasing = l_hi > l_lo
  for _ in range(100):
    mid = 0.5 * (lo + hi)
    if (l0_of(mid) < l0_target) == increasing:
      lo = mid
    else:
      hi = mid
  phi4 = 0.5 * (lo + hi)
  return (math.pi - phi4 - geom["phiA0"]) / geom["sA"], (phi4 - geom["phiE0"]) / geom["sE"]


# --------------------------------------------------------------------------- probe
@dataclass
class LegRig:
  name: str
  hip_a: str
  hip_e: str
  calf_a: str
  calf_e: str
  wheel: str
  loop: int


def obj_id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
  """Integer id; the MuJoCo 4.0 named accessors return arrays, do not use them."""
  idx = mujoco.mj_name2id(model, kind, name)
  if idx < 0:
    raise KeyError(name)
  return int(idx)


class ModelProbe:
  def __init__(self) -> None:
    self.model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    self.data = mujoco.MjData(self.model)
    self.data.qpos[3:7] = (0.7071067811865476, 0.7071067811865476, 0.0, 0.0)
    self.body_id = {
      rig.wheel: obj_id(self.model, mujoco.mjtObj.mjOBJ_BODY, rig.wheel)
      for rig in (LegRig(*leg) for leg in LEGS)
    }
    self.joint_id = {}
    self.qpos_adr = {}
    for rig in (LegRig(*leg) for leg in LEGS):
      for jname in (rig.hip_a, rig.hip_e, rig.calf_a, rig.calf_e):
        jid = obj_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        self.joint_id[jname] = jid
        self.qpos_adr[jname] = int(self.model.jnt_qposadr[jid])

  # -- state ---------------------------------------------------------------
  def set_pose(self, rig: LegRig, pose: tuple[float, float, float, float]) -> None:
    q_a, q_e, k_a, k_e = pose
    for name, val in ((rig.hip_a, q_a), (rig.hip_e, q_e), (rig.calf_a, k_a), (rig.calf_e, k_e)):
      self.data.qpos[self.qpos_adr[name]] = val
    self._forward()

  def _forward(self) -> None:
    mujoco.mj_forward(self.model, self.data)

  def site(self, name: str) -> np.ndarray:
    return self.data.site_xpos[obj_id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)].copy()

  def loop_sites(self, rig: LegRig) -> tuple[np.ndarray, np.ndarray]:
    first = 2 * rig.loop - 1
    # leg L owns calf_link_1/2, leg R owns calf_link_3/4
    base = 1 if rig.loop == 1 else 3
    s1 = self.site(f"loop_{rig.loop}_center_calf_link_{base}")
    s2 = self.site(f"loop_{rig.loop}_center_calf_link_{base + 1}")
    del first
    return s1, s2

  def closure_residual(self, rig: LegRig) -> float:
    s1, s2 = self.loop_sites(rig)
    return float(np.linalg.norm(s1 - s2))

  def to_base(self, world: np.ndarray) -> np.ndarray:
    base_pos = self.data.xpos[1]
    w, x, y, z = self.data.xquat[1]
    qinv = np.array([w, -x, -y, -z])
    qv = qinv[1:]
    t = 2.0 * np.cross(qv, world - base_pos)
    return (world - base_pos) + qinv[0] * t + np.cross(qv, t)

  def wheel_centre_base(self, rig: LegRig) -> np.ndarray:
    return self.to_base(self.data.xpos[self.body_id[rig.wheel]])

  def hip_mid_base(self, rig: LegRig) -> np.ndarray:
    a = self.to_base(self.data.xanchor[self.joint_id[rig.hip_a]])
    e = self.to_base(self.data.xanchor[self.joint_id[rig.hip_e]])
    return 0.5 * (a + e)

  def wheel_lowest_world_z(self, rig: LegRig) -> float:
    gid = obj_id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{rig.wheel}_collision_0")
    mesh_id = int(self.model.geom_dataid[gid])
    adr = int(self.model.mesh_vertadr[mesh_id])
    num = int(self.model.mesh_vertnum[mesh_id])
    verts = self.model.mesh_vert[adr : adr + num]
    xmat = self.data.geom_xmat[gid].reshape(3, 3)
    world = verts @ xmat.T + self.data.geom_xpos[gid]
    return float(world[:, 2].min())

  # -- inverse kinematics ----------------------------------------------------
  def solve_knees(
    self, rig: LegRig, q_a: float, q_e: float, seeds: tuple[tuple[float, float], ...] | None = None
  ) -> tuple[float, float, float]:
    """Knee angles closing the loop for the given hips: -> (k_a, k_e, residual).

    Multi-start Gauss-Newton; among all closing solutions the one with the
    smallest norm is kept (the mechanism can also be assembled "wheels up").
    """
    if seeds is None:
      seeds = tuple((a, b) for a in (-1.0, -0.35, 0.0, 0.35, 1.0) for b in (-1.0, -0.35, 0.0, 0.35, 1.0))
    self.data.qpos[self.qpos_adr[rig.hip_a]] = q_a
    self.data.qpos[self.qpos_adr[rig.hip_e]] = q_e
    best: tuple[float, tuple[float, float]] | None = None
    eps = 1e-8
    for seed in seeds:
      x = np.array(seed, dtype=float)
      for _ in range(100):
        self.data.qpos[self.qpos_adr[rig.calf_a]] = x[0]
        self.data.qpos[self.qpos_adr[rig.calf_e]] = x[1]
        self._forward()
        s1, s2 = self.loop_sites(rig)
        r0 = s1 - s2
        if float(np.linalg.norm(r0)) < 1e-12:
          break
        jac = np.zeros((3, 2))
        for k in range(2):
          xp = x.copy()
          xp[k] += eps
          self.data.qpos[self.qpos_adr[rig.calf_a]] = xp[0]
          self.data.qpos[self.qpos_adr[rig.calf_e]] = xp[1]
          self._forward()
          s1p, s2p = self.loop_sites(rig)
          jac[:, k] = ((s1p - s2p) - r0) / eps
        step = np.linalg.lstsq(jac, -r0, rcond=None)[0]
        x = x + np.clip(step, -0.4, 0.4)
      self.data.qpos[self.qpos_adr[rig.calf_a]] = x[0]
      self.data.qpos[self.qpos_adr[rig.calf_e]] = x[1]
      self._forward()
      res = self.closure_residual(rig)
      if res < 1e-9 and (best is None or float(np.linalg.norm(x)) < float(np.linalg.norm(best[1]))):
        best = (res, (float(x[0]), float(x[1])))
    if best is None:
      raise RuntimeError(f"knee solve failed for leg {rig.name} (qa={q_a}, qe={q_e})")
    return best[1][0], best[1][1], best[0]


def main() -> None:
  probe = ModelProbe()
  model, data = probe.model, probe.data
  data.qpos[2] = 0.0514
  probe._forward()
  total_mass = float(model.body_subtreemass[1])
  rigs = [LegRig(*leg) for leg in LEGS]

  print(f"MJCF        : {XML_PATH}")
  print(f"total mass  : {total_mass:.4f} kg (weight {total_mass * GRAVITY:.2f} N)")
  print()

  # ------------------------------------------------------------------ tyres
  r_tyre = {}
  print("=== wheel geometry at the design stance (all hinges zero) ===")
  for rig in rigs:
    probe.set_pose(rig, (0.0, 0.0, 0.0, 0.0))
    centre_world = data.xpos[probe.body_id[rig.wheel]]
    lowest = probe.wheel_lowest_world_z(rig)
    r_tyre[rig.name] = float(centre_world[2] - lowest)
    l0, tilt, _cf, c_u = leg_fk(GEOMETRY[0 if rig.name == "L" else 1], 0.0, 0.0)
    print(
      f"  leg {rig.name}: wheel centre z={centre_world[2] * 1e3:+7.2f} mm  "
      f"lowest vertex z={lowest * 1e3:+7.2f} mm  tyre radius={r_tyre[rig.name] * 1e3:.2f} mm"
      f"  L0={l0 * 1e3:.2f} mm  tilt={math.degrees(tilt):+.2f} deg"
      f"  standing base height={(r_tyre[rig.name] - c_u) * 1e3:.2f} mm"
    )
  print()

  # ------------------------------------------------------- FK cross-validation
  print("=== analytic FK vs MuJoCo (knees solved numerically) ===")
  worst = 0.0
  worst_case = ""
  for rig, geom in zip(rigs, GEOMETRY):
    for qa, qe in ((0.0, 0.0), (0.1, 0.1), (-0.2, 0.2), (0.3, -0.3), (-0.5, 0.5), (-0.7, 0.7), (0.4, 0.4)):
      k_a, k_e, res = probe.solve_knees(rig, qa, qe)
      centre = probe.wheel_centre_base(rig)
      l0a, tilta, cf, cu = leg_fk(geom, qa, qe)
      d_c = math.hypot(-float(centre[FWD_AXIS]) - cf, float(centre[UP_AXIS]) - cu)
      if d_c > worst:
        worst, worst_case = d_c, f"{rig.name} qa={qa} qe={qe}"
      print(
        f"  {rig.name} qa={qa:+.2f} qe={qe:+.2f}: knees=({k_a:+.4f},{k_e:+.4f})"
        f" closure={res * 1e6:7.2f} um  L0_fk={l0a * 1e3:7.2f} mm  |C_fk-C_mj|={d_c * 1e6:7.2f} um"
      )
  print(f"  worst |C_fk - C_mj| = {worst * 1e6:.2f} um ({worst_case})")
  print()

  # ------------------------------------------------------------ reachable L0
  print("=== reachable L0 (analytic 2-D sweep over both hips, |q| <= 2.2 rad) ===")
  for rig, geom in zip(rigs, GEOMETRY):
    qas = np.linspace(-2.2, 2.2, 441)
    qes = np.linspace(-2.2, 2.2, 441)
    l0 = np.empty((qas.size, qes.size))
    for i, qa in enumerate(qas):
      for j, qe in enumerate(qes):
        l0[i, j] = leg_fk(geom, float(qa), float(qe))[0]
    print(f"  leg {rig.name}: L0 in [{l0.min() * 1e3:.2f}, {l0.max() * 1e3:.2f}] mm")
  print()

  # --------------------------------------------- symmetric IK table (the task)
  print("=== symmetric (leg-vertical) stance: hips from the analytic FK, knees from MuJoCo ===")
  print("   L0[mm]   hipA[rad]  hipE[rad]  kneeA[rad]  kneeE[rad]   base_z[mm]  tau[N*m]  closure[um]")
  stance: dict[tuple[str, float], tuple[float, float, float, float]] = {}
  for rig, geom in zip(rigs, GEOMETRY):
    print(f"  -- leg {rig.name} --")
    for t in (0.0595, 0.060, 0.065, DEFAULT_LEG_LENGTH, 0.080, 0.090, 0.100, 0.120, 0.150, 0.180, 0.200):
      try:
        q_a, q_e = solve_hips_symmetric(geom, t)
      except ValueError as exc:
        print(f"   {t * 1e3:7.1f}   ({exc})")
        continue
      k_a, k_e, res = probe.solve_knees(
        rig, q_a, q_e, seeds=((0.0, 0.0), (0.3, -0.3), (-0.3, 0.3), (1.0, -1.0), (-1.0, 1.0))
      )
      l0, tilt, _cf, c_u = leg_fk(geom, q_a, q_e)
      base_z = r_tyre[rig.name] - c_u
      eps = 1e-5
      g_a = (leg_fk(geom, q_a + eps, q_e)[0] - leg_fk(geom, q_a - eps, q_e)[0]) / (2 * eps)
      g_e = (leg_fk(geom, q_a, q_e + eps)[0] - leg_fk(geom, q_a, q_e - eps)[0]) / (2 * eps)
      tau = 0.5 * total_mass * GRAVITY * math.hypot(g_a, g_e)
      stance[(rig.name, round(t, 4))] = (q_a, q_e, k_a, k_e)
      print(
        f"   {l0 * 1e3:7.2f}  {q_a:+8.4f}  {q_e:+8.4f}  {k_a:+9.4f}  {k_e:+9.4f}"
        f"  {base_z * 1e3:10.2f}  {tau:8.3f}  {res * 1e6:9.2f}"
      )
  print()

  # -------------------------------------------------- the stance the task uses
  print(f"=== design stance at DEFAULT_LEG_LENGTH = {DEFAULT_LEG_LENGTH * 1e3:.1f} mm ===")
  print("    (constants for tasks/robot.py InitialStateCfg.joint_pos)")
  for rig, geom in zip(rigs, GEOMETRY):
    q_a, q_e, k_a, k_e = stance[(rig.name, round(DEFAULT_LEG_LENGTH, 4))]
    probe.set_pose(rig, (q_a, q_e, k_a, k_e))
    l0, tilt, _cf, c_u = leg_fk(geom, q_a, q_e)
    print(
      f"  leg {rig.name}: {rig.hip_a}={q_a:+.6f}  {rig.hip_e}={q_e:+.6f}"
      f"  {rig.calf_a}={k_a:+.6f}  {rig.calf_e}={k_e:+.6f}"
      f"  -> L0={l0 * 1e3:.3f} mm  base z={(r_tyre[rig.name] - c_u) * 1e3:.3f} mm"
      f"  closure={probe.closure_residual(rig) * 1e6:.2f} um"
    )
  heights = [
    r_tyre[rig.name] - leg_fk(geom, *stance[(rig.name, round(DEFAULT_LEG_LENGTH, 4))][:2])[3]
    for rig, geom in zip(rigs, GEOMETRY)
  ]
  print(f"  -> BASE_HEIGHT (mean) = {float(np.mean(heights)):.6f} m")
  print()

  # ------------------------------------------------------- command range check
  print("=== command range check ===")
  for rig, geom in zip(rigs, GEOMETRY):
    q_lo, q_hi = solve_hips_symmetric(geom, CMD_LEG_LENGTH[0]), solve_hips_symmetric(
      geom, CMD_LEG_LENGTH[1]
    )
    q_def = stance[(rig.name, round(DEFAULT_LEG_LENGTH, 4))]
    print(
      f"  leg {rig.name}: L0={CMD_LEG_LENGTH[0] * 1e3:.0f} mm -> hips ({q_lo[0]:+.3f}, {q_lo[1]:+.3f});"
      f"  L0={CMD_LEG_LENGTH[1] * 1e3:.0f} mm -> hips ({q_hi[0]:+.3f}, {q_hi[1]:+.3f})"
    )
    print(
      f"          delta from the {DEFAULT_LEG_LENGTH * 1e3:.0f} mm stance:"
      f" low ({q_lo[0] - q_def[0]:+.3f}, {q_lo[1] - q_def[1]:+.3f}),"
      f" high ({q_hi[0] - q_def[0]:+.3f}, {q_hi[1] - q_def[1]:+.3f})"
      f"  -> hip_scale >= {max(abs(q_hi[0] - q_def[0]), abs(q_hi[1] - q_def[1]), abs(q_lo[0] - q_def[0]), abs(q_lo[1] - q_def[1])):.3f} rad"
    )
  print()

  # ------------------------------------------------------------- final verdict
  print("=== verdict ===")
  print(f"  geometric L0 range      : ~0.0548 .. 0.208 m (whole mechanism)")
  print(f"  symmetric branch        : ~0.0590 .. 0.207 m")
  print(f"  training command range  : {CMD_LEG_LENGTH[0]:.3f} .. {CMD_LEG_LENGTH[1]:.3f} m  (inside the branch)")
  print(f"  = {CMD_LEG_LENGTH_CM()}")


def CMD_LEG_LENGTH_CM() -> str:
  lo, hi = CMD_LEG_LENGTH
  return f"{lo * 100:.0f} .. {hi * 100:.0f} cm"


if __name__ == "__main__":
  main()
