"""Static verification of the wheel-leg mjlab tasks (runs on a machine without mjlab).

This machine has no GPU and no mjlab/warp install, so the task configs cannot be
*imported* here.  Instead everything is checked against the mjlab 1.6.0 source
tree with the standard library:

* every ``from mjlab... import X`` symbol actually exists in that module
* every keyword argument of every mjlab dataclass call (``RewardTermCfg(...)``,
  ``RayCastSensorCfg(...)``, ``ContactMatch(...)``, ...) is a real field of that
  dataclass, including inherited fields
* every ``func=module.name`` reference points at a function that exists in our
  own module
* every intra-package ``from .x import name`` resolves
* ``parkour_mdp`` exports the full interface the env configs expect
* reward / termination keys that ``env_cfg_parkour`` overrides exist in the base
  env config
* every file compiles

    python src/ppo/tools/verify_parkour.py

Exit code 0 = all checks passed.  Run it after editing any task module; it is the
cheap stand-in for the runtime smoke test ``wheelleg_ppo.scripts.check_env`` that
must be run on the GPU box before training.
"""

from __future__ import annotations

import ast
import dataclasses
import pathlib
import py_compile
import sys
import tempfile
from collections.abc import Iterator

REPO = pathlib.Path(__file__).resolve().parents[3]
PKG = REPO / "src" / "ppo" / "wheelleg_ppo"
MJLAB = pathlib.Path(r"E:\Download\rl\sm_ws\mjlab_research\src\mjlab")

#: Functions ``tasks/parkour_mdp.py`` must provide (contract in docs/parkour_design.md).
PARKOUR_MDP_INTERFACE: tuple[str, ...] = (
    "wheel_contact",
    "leg_length_unscaled",
    "flight_bonus",
    "landing_impact",
    "wheel_slip",
    "push_off_speed",
    "out_of_terrain_bounds",
    "terrain_traversed",
    "reset_parkour_base",
    "terrain_levels_distance",
    "command_curriculum",
)

#: Removed on purpose: the firmware cannot measure them (docs/obs_jump_contract.md).
FORBIDDEN_TERMS: tuple[str, ...] = (
    "height_scan",
    "base_height",
    "low_base_relative",
    "stance_height_error",
)

#: Observation terms that must exist in the task configs (jump + off-ground).
REQUIRED_OBS_TERMS: tuple[str, ...] = ("jump_phase", "airborne")

#: Terrain classes ``tasks/terrains.py`` must provide.
PARKOUR_TERRAIN_CLASSES: tuple[str, ...] = (
    "SlopeRunTerrainCfg",
    "KickerTerrainCfg",
    "GapTerrainCfg",
    "DropPlatformTerrainCfg",
    "LedgeTerrainCfg",
)

failures: list[str] = []
checks = 0


def check(ok: bool, message: str) -> None:
  global checks
  checks += 1
  if not ok:
    failures.append(message)


# --------------------------------------------------------------------- parsing
def parse(path: pathlib.Path) -> ast.Module:
  return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def iter_py(root: pathlib.Path) -> Iterator[pathlib.Path]:
  for path in sorted(root.rglob("*.py")):
    if "__pycache__" in path.parts:
      continue
    yield path


class MjlabIndex:
  """Index of the mjlab 1.6.0 source tree: exported names and dataclass fields."""

  def __init__(self, root: pathlib.Path) -> None:
    self.root = root
    # module dotted path -> exported names (from __init__.py re-exports + defs)
    self.exports: dict[str, set[str]] = {}
    # class name -> (file, fields, bases)
    self.classes: dict[str, list[tuple[pathlib.Path, list[str], list[str]]]] = {}
    self.functions: dict[str, set[str]] = {}
    self.dataclasses: set[str] = set()
    self._wildcards: list[tuple[str, str]] = []
    self._module_paths: dict[str, pathlib.Path] = {}
    self._build()
    self._resolve_wildcards()

  def _module_name(self, path: pathlib.Path) -> str:
    rel = path.relative_to(self.root).with_suffix("")
    parts = ["mjlab", *rel.parts]
    if parts[-1] == "__init__":
      parts = parts[:-1]
    return ".".join(parts)

  def _build(self) -> None:
    for path in iter_py(self.root):
      try:
        tree = parse(path)
      except SyntaxError:  # pragma: no cover - mjlab itself is valid
        continue
      module = self._module_name(path)
      names: set[str] = set()
      funcs: set[str] = set()
      for node in tree.body:
        if isinstance(node, ast.ClassDef):
          names.add(node.name)
          fields = [
            n.target.id
            for n in node.body
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
          ]
          bases = [
            b.id if isinstance(b, ast.Name) else getattr(b, "attr", "")
            for b in node.bases
          ]
          is_dc = any(
            (isinstance(d, ast.Name) and d.id == "dataclass")
            or (isinstance(d, ast.Call) and getattr(d.func, "id", "") == "dataclass")
            for d in node.decorator_list
          )
          if is_dc:
            self.dataclasses.add(node.name)
          self.classes.setdefault(node.name, []).append((path, fields, bases))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
          names.add(node.name)
          funcs.add(node.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
          for alias in node.names:
            if alias.name == "*":
              if node.level:
                parts = module.split(".")
                # level 1 from a package __init__ is the package itself, from a
                # plain module it is the enclosing package.
                anchor = parts if path.name == "__init__.py" else parts[:-1]
                if node.level > 1:
                  anchor = anchor[: len(anchor) - (node.level - 1)]
                base = ".".join([*anchor, node.module])
              else:
                base = node.module
              self._wildcards.append((module, base))
            else:
              names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
          for target in node.targets:
            if isinstance(target, ast.Name):
              names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
          names.add(node.target.id)
      self.exports[module] = names
      self._module_paths[module] = path
      if funcs:
        self.functions.setdefault(module, set()).update(funcs)

  def _resolve_wildcards(self) -> None:
    """``from .observations import *`` re-exports those names in the package."""
    for _ in range(4):
      changed = False
      for module, source in self._wildcards:
        if source not in self.exports:
          continue
        target = self.exports.setdefault(module, set())
        missing = self.exports[source] - target
        if missing:
          target |= missing
          changed = True
      if not changed:
        break

  def has_symbol(self, module: str, name: str) -> bool:
    # Submodules are importable too: `from mjlab.envs import mdp`.
    rel = module.split(".")[1:]
    sub_pkg = self.root.joinpath(*rel, name, "__init__.py")
    sub_mod = self.root.joinpath(*rel, f"{name}.py")
    if sub_pkg.exists() or sub_mod.exists():
      return True
    if module not in self.exports:
      return False
    return name in self.exports[module]

  def dataclass_fields(self, class_name: str) -> set[str] | None:
    """All fields of a (possibly inherited) mjlab dataclass, or None if unknown."""
    entries = self.classes.get(class_name)
    if not entries:
      return None
    fields: set[str] = set()
    seen: set[str] = set()

    def add(name: str) -> None:
      if name in seen:
        return
      seen.add(name)
      for _path, own_fields, bases in self.classes.get(name, []):
        fields.update(own_fields)
        for base in bases:
          add(base)

    add(class_name)
    return fields


def our_module_symbols(path: pathlib.Path) -> tuple[set[str], set[str]]:
  """(defined names, imported names) of one of our modules."""
  tree = parse(path)
  defined: set[str] = set()
  imported: set[str] = set()
  for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
      defined.add(node.name)
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
      for alias in node.names:
        imported.add(alias.asname or alias.name.split(".")[0])
    elif isinstance(node, ast.Assign):
      for target in node.targets:
        if isinstance(target, ast.Name):
          defined.add(target.id)
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
      defined.add(node.target.id)
  return defined, imported


def our_function_params(path: pathlib.Path) -> dict[str, set[str]]:
  """Map ``function name -> set of accepted keyword names`` of one module."""
  tree = parse(path)
  out: dict[str, set[str]] = {}
  for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
      args = [a.arg for a in node.args.args]
      if args and args[0] in {"env", "self", "cls"}:
        args = args[1:]
      out[node.name] = set(args) | {a.arg for a in node.args.kwonlyargs}
      if node.args.vararg is None and node.args.kwarg is None:
        out[node.name].discard("kwargs")
      if node.args.kwarg is not None:
        out[node.name].add("*")
  return out


def local_import_targets(path: pathlib.Path) -> dict[str, pathlib.Path]:
  """Map ``module alias -> sibling .py file`` for the intra-package imports.

  Handles both ``from .x import a, b`` and ``from . import x as pm`` (the latter
  has no ``node.module``, which is what the parkour config uses for
  ``parkour_mdp``).
  """
  out: dict[str, pathlib.Path] = {}
  tree = parse(path)
  for node in ast.walk(tree):
    if not isinstance(node, ast.ImportFrom) or node.level != 1:
      continue
    for alias in node.names:
      if node.module:
        if alias.name == "*":
          continue
        name = alias.name
        target = path.parent / f"{node.module.split('.')[0]}.py"
      else:
        name = alias.asname or alias.name
        target = path.parent / f"{alias.name.split('.')[0]}.py"
      if target.exists():
        out[name] = target
  return out


def class_field_types(path: pathlib.Path, class_name: str) -> dict[str, str]:
  """Map ``field name -> annotation class name`` of one dataclass in a file."""
  out: dict[str, str] = {}
  tree = parse(path)
  for node in ast.walk(tree):
    if not (isinstance(node, ast.ClassDef) and node.name == class_name):
      continue
    for item in node.body:
      if not isinstance(item, ast.AnnAssign) or not isinstance(item.target, ast.Name):
        continue
      name = _annotation_name(item.annotation)
      if name:
        out[item.target.id] = name
  return out


def _annotation_name(node: ast.expr) -> str | None:
  if isinstance(node, ast.Name):
    return node.id
  if isinstance(node, ast.Attribute):
    return node.attr
  if isinstance(node, ast.Subscript):
    return _annotation_name(node.value)
  if isinstance(node, ast.BinOp):
    return _annotation_name(node.left) or _annotation_name(node.right)
  return None


def dict_keys_in_assignment(path: pathlib.Path, variable: str) -> set[str]:
  """String keys of the top-level dict literal assigned to ``variable``."""
  tree = parse(path)
  for node in ast.walk(tree):
    if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
      names = [t.id for t in node.targets if isinstance(t, ast.Name)]
      if variable not in names:
        continue
      return {
        str(k.value)
        for k in node.value.keys
        if isinstance(k, ast.Constant) and isinstance(k.value, str)
      }
  return set()


# ------------------------------------------------------------------- the checks
def main() -> int:
  if not MJLAB.is_dir():
    print(f"FATAL: mjlab source tree not found at {MJLAB}")
    return 2
  index = MjlabIndex(MJLAB)
  print(f"mjlab index: {len(index.exports)} modules, {len(index.classes)} classes")

  files = list(iter_py(PKG)) + list(iter_py(REPO / "src" / "ppo" / "tools"))
  print(f"checking {len(files)} files\n")

  # 1. syntax -------------------------------------------------------------
  with tempfile.TemporaryDirectory() as tmp:
    for path in files:
      try:
        py_compile.compile(
            str(path), cfile=str(pathlib.Path(tmp) / (path.stem + ".pyc")), doraise=True
        )
      except py_compile.PyCompileError as exc:
        check(False, f"{path.relative_to(REPO)}: does not compile: {exc}")
  print(f"[1/7] syntax ................. {len(files)} files")

  # 2. mjlab imports ------------------------------------------------------
  for path in files:
    tree = parse(path)
    for node in ast.walk(tree):
      if not isinstance(node, ast.ImportFrom) or node.module is None:
        continue
      if not node.module.startswith("mjlab"):
        continue
      for alias in node.names:
        name = alias.name
        ok = index.has_symbol(node.module, name)
        check(
            ok,
            f"{path.relative_to(REPO)}:{node.lineno}: `from {node.module} import {name}`"
            f" is not exported by mjlab 1.6.0",
        )
  print("[2/8] mjlab import symbols ... done")

  # 3. dataclass keyword arguments ---------------------------------------
  class_names = set(index.classes)
  for path in files:
    tree = parse(path)
    for node in ast.walk(tree):
      if not isinstance(node, ast.Call):
        continue
      func = node.func
      name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
      if name not in index.dataclasses:
        continue
      fields = index.dataclass_fields(name)
      if not fields:
        continue
      for kw in node.keywords:
        if kw.arg is None:  # **kwargs
          continue
        check(
            kw.arg in fields,
            f"{path.relative_to(REPO)}:{node.lineno}: `{name}(... {kw.arg}=...)` is not a"
            f" field of mjlab {name}; fields: {sorted(fields)}",
        )
  print("[3/8] dataclass kwargs ....... done")

  # 4. func=module.name references ---------------------------------------
  for path in files:
    tree = parse(path)
    imported = local_import_targets(path)
    for node in ast.walk(tree):
      if isinstance(node, ast.Call):
        for kw in node.keywords:
          if kw.arg != "func":
            continue
          value = kw.value
          if not isinstance(value, ast.Attribute) or not isinstance(value.value, ast.Name):
            continue
          module_alias = value.value.id
          target = imported.get(module_alias)
          if target is None:
            continue
          defined, _ = our_module_symbols(target)
          check(
              value.attr in defined,
              f"{path.relative_to(REPO)}:{node.lineno}: func={module_alias}.{value.attr}"
              f" but {target.name} does not define it",
          )
  print("[4/8] func= references ....... done")

  # 5. intra-package imports ---------------------------------------------
  for path in files:
    if path.parent != PKG / "tasks" and path.parent != PKG:
      continue
    tree = parse(path)
    for node in ast.walk(tree):
      if not isinstance(node, ast.ImportFrom) or node.level != 1 or not node.module:
        continue
      target = path.parent / f"{node.module.split('.')[0]}.py"
      check(
          target.exists(),
          f"{path.relative_to(REPO)}:{node.lineno}: `from .{node.module} import ...`"
          f" but {target.name} does not exist",
      )
      if not target.exists():
        continue
      defined, _ = our_module_symbols(target)
      for alias in node.names:
        check(
            alias.name in defined,
            f"{path.relative_to(REPO)}:{node.lineno}: `from .{node.module} import"
            f" {alias.name}` but {target.name} does not define it",
        )
  print("[5/8] intra-package imports .. done")

  # 6. parkour interface --------------------------------------------------
  parkour_mdp = PKG / "tasks" / "parkour_mdp.py"
  if parkour_mdp.exists():
    defined, _ = our_module_symbols(parkour_mdp)
    for name in PARKOUR_MDP_INTERFACE:
      check(name in defined, f"tasks/parkour_mdp.py is missing `{name}`")
    extra = {
        "flight_bonus",
        "landing_impact",
        "wheel_slip",
        "push_off_speed",
        "stance_height_error",
        "low_base_relative",
        "out_of_terrain_bounds",
        "terrain_traversed",
        "reset_parkour_base",
        "terrain_levels_distance",
        "command_curriculum",
    } & defined
    print(f"      parkour_mdp: {len(defined)} names, {len(extra)} parkour terms")
  else:
    check(False, "tasks/parkour_mdp.py does not exist")

  terrains = PKG / "tasks" / "terrains.py"
  if terrains.exists():
    defined, _ = our_module_symbols(terrains)
    for name in PARKOUR_TERRAIN_CLASSES:
      check(name in defined, f"tasks/terrains.py is missing `{name}`")
  else:
    check(False, "tasks/terrains.py does not exist")

  terrains_cfg = PKG / "tasks" / "terrains_cfg.py"
  if terrains_cfg.exists():
    defined, _ = our_module_symbols(terrains_cfg)
    for name in ("WHEELLEG_PARKOUR_TERRAINS_CFG", "COURSE_LENGTH"):
      check(name in defined, f"tasks/terrains_cfg.py is missing `{name}`")
  else:
    check(False, "tasks/terrains_cfg.py does not exist")
  print("[6/8] parkour interface ...... done")

  # 6b. `params={...}` keys match the target function's signature ----------
  for path in files:
    tree = parse(path)
    imported_funcs: dict[str, dict[str, set[str]]] = {
        alias: our_function_params(target)
        for alias, target in local_import_targets(path).items()
    }
    for node in ast.walk(tree):
      if not isinstance(node, ast.Call):
        continue
      func_kw = next((kw for kw in node.keywords if kw.arg == "func"), None)
      params_kw = next((kw for kw in node.keywords if kw.arg == "params"), None)
      if func_kw is None or params_kw is None:
        continue
      value = func_kw.value
      if not (isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name)):
        continue
      table = imported_funcs.get(value.value.id)
      if table is None or value.attr not in table:
        continue
      accepted = table[value.attr]
      if "*" in accepted or not isinstance(params_kw.value, ast.Dict):
        continue
      for key in params_kw.value.keys:
        if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
          continue
        check(
            key.value in accepted,
            f"{path.relative_to(REPO)}:{node.lineno}: params['{key.value}'] passed to"
            f" {value.value.id}.{value.attr}() which does not accept it"
            f" (accepts: {sorted(accepted)})",
        )
  print("[6b/8] params vs signatures ... done")

  # 7. dataclasses.replace(cfg.<field>, ...) keyword arguments -------------
  field_types = class_field_types(MJLAB / "envs" / "manager_based_rl_env.py",
                                  "ManagerBasedRlEnvCfg")
  for path in files:
    tree = parse(path)
    for node in ast.walk(tree):
      if not isinstance(node, ast.Call):
        continue
      func = node.func
      name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
      if name != "replace" or len(node.args) != 1:
        continue
      arg = node.args[0]
      if not (isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name)):
        continue
      field = arg.attr
      target = field_types.get(field)
      if target is None:
        continue
      fields = index.dataclass_fields(target)
      if not fields:
        continue
      for kw in node.keywords:
        if kw.arg is None:
          continue
        check(
            kw.arg in fields,
            f"{path.relative_to(REPO)}:{node.lineno}: `replace(cfg.{field}, {kw.arg}=...)`"
            f" but {target} has no field {kw.arg!r}",
        )
  print("[7/8] replace() kwargs ....... done")

  # 7b. removed-but-still-referenced terrain/height terms ----------------
  for path in iter_py(PKG):
    text = path.read_text(encoding="utf-8")
    for term in FORBIDDEN_TERMS:
      # The definitions may not exist any more; a *reference* is a leftover.
      import re as _re

      pattern = _re.compile(rf"(?<![\w.]){_re.escape(term)}\s*\(")
      uses = [
          line.strip()
          for line in text.splitlines()
          if pattern.search(line) or f'"{term}"' in line or f"'{term}'" in line
      ]
      check(
          not uses,
          f"{path.relative_to(REPO)} still references removed term '{term}': {uses[:2]}",
      )
  env_cfg_text = (PKG / "tasks" / "env_cfg.py").read_text(encoding="utf-8")
  for term in REQUIRED_OBS_TERMS:
    check(
        f'"{term}"' in env_cfg_text,
        f"tasks/env_cfg.py does not register the required observation term '{term}'",
    )
  print("[7b/8] removed terms gone ..... done")

  # 8. keys overridden by the parkour task exist in the base config -------
  base_cfg = PKG / "tasks" / "env_cfg.py"
  parkour_cfg = PKG / "tasks" / "env_cfg_parkour.py"
  for variable in ("rewards", "terminations", "events"):
    base_keys = dict_keys_in_assignment(base_cfg, variable)
    check(bool(base_keys), f"could not find `{variable} = {{...}}` in env_cfg.py")
    if not parkour_cfg.exists():
      break
    tree = parse(parkour_cfg)
    for node in ast.walk(tree):
      if not isinstance(node, ast.Assign):
        continue
      for target in node.targets:
        if (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Attribute)
            and target.value.attr == variable
            and isinstance(target.slice, ast.Constant)
            and isinstance(target.slice.value, str)
        ):
          key = target.slice.value
          # A brand-new key is fine; overriding a missing one is not.
          created = isinstance(node.value, ast.Call) and getattr(
              node.value.func, "id", ""
          ) in {"RewardTermCfg", "TerminationTermCfg", "EventTermCfg"}
          check(
              key in base_keys or created,
              f"env_cfg_parkour.py overrides {variable}['{key}'] which env_cfg.py"
              f" does not define ({sorted(base_keys)})",
          )
  print("[8/8] base-config keys ....... done")

  print()
  if failures:
    print(f"FAILED: {len(failures)} of {checks} checks")
    for message in failures:
      print(f"  - {message}")
    return 1
  print(f"OK: all {checks} checks passed")
  return 0


if __name__ == "__main__":
  sys.exit(main())
