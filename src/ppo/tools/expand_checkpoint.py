"""Expand a legacy checkpoint so it can be fine-tuned with the current layout.

The 2026-12 task appends three observation terms after the legacy 39 dimensions
(jump phase + the two "off the ground" flags), so the current observation is
42-dimensional.  rsl_rl stores the observation dimension in
the first layer of the actor/critic and in the observation normaliser, so loading
the flat checkpoint there fails with a shape mismatch.

This tool works around that: it copies the old weights into the first 39 columns
and zero-pads the rest, which makes the new inputs have *no effect* at step 0 —
the exact behaviour of the pretrained policy — and then fine-tuning learns to use
them.  The normaliser statistics for the new dimensions get mean 0 / std 1 (they
are already scaled to O(1) by the observation terms).

It only ever writes a *new* file; the source checkpoint is opened read-only.

    # see what would change
    python src/ppo/tools/expand_checkpoint.py \
        --checkpoint src/ppo/logs/wheelleg_ppo/<run>/model_2997.pt \
        --to-obs-dim 42 --dry-run

    # write logs/wheelleg_ppo/<run>/model_2997_parkour163.pt
    python src/ppo/tools/expand_checkpoint.py \
        --checkpoint src/ppo/logs/wheelleg_ppo/<run>/model_2997.pt --to-obs-dim 42
"""

from __future__ import annotations

import argparse
import pathlib
import shutil

import torch

#: Observation layouts (docs/obs_jump_contract.md section 2).
FLAT_OBS_DIM = 39
"""Legacy layout: the old flat-task checkpoint (``model_2997.pt``)."""
CURRENT_OBS_DIM = 39 + 1 + 2
"""Current layout: 39 proprioceptive terms + jump phase + two airborne flags."""


def _pad_last_dim(tensor: torch.Tensor, old: int, new: int, fill: float) -> torch.Tensor:
  out = torch.full(
      (*tensor.shape[:-1], new), fill, dtype=tensor.dtype, device=tensor.device
  )
  out[..., :old] = tensor
  return out


def _pad_first_dim(tensor: torch.Tensor, old: int, new: int, fill: float) -> torch.Tensor:
  out = torch.full(
      (new, *tensor.shape[1:]), fill, dtype=tensor.dtype, device=tensor.device
  )
  out[:old] = tensor
  return out


def expand_state_dict(
    state: dict[str, torch.Tensor], old: int, new: int, label: str
) -> tuple[dict[str, torch.Tensor], list[str]]:
  """Zero-pad the observation dimension of one network state dict."""
  out: dict[str, torch.Tensor] = {}
  changes: list[str] = []
  for key, value in state.items():
    if not isinstance(value, torch.Tensor):
      out[key] = value
      continue
    if key == "mlp.0.weight" and value.ndim == 2 and value.shape[-1] == old:
      out[key] = _pad_last_dim(value, old, new, 0.0)
      changes.append(f"{label}.{key}: {tuple(value.shape)} -> {tuple(out[key].shape)} (zeros)")
    elif key.endswith("obs_normalizer._mean") and value.shape[-1] == old:
      out[key] = _pad_last_dim(value, old, new, 0.0)
      changes.append(f"{label}.{key}: {tuple(value.shape)} -> {tuple(out[key].shape)} (mean 0)")
    elif key.endswith("obs_normalizer._var") and value.shape[-1] == old:
      out[key] = _pad_last_dim(value, old, new, 1.0)
      changes.append(f"{label}.{key}: {tuple(value.shape)} -> {tuple(out[key].shape)} (var 1)")
    elif key.endswith("obs_normalizer._std") and value.shape[-1] == old:
      out[key] = _pad_last_dim(value, old, new, 1.0)
      changes.append(f"{label}.{key}: {tuple(value.shape)} -> {tuple(out[key].shape)} (std 1)")
    else:
      out[key] = value
  return out, changes


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", required=True, help="source .pt (read only)")
  parser.add_argument(
      "--out", default=None, help="output .pt (default: <source>_obs<DIM>.pt)"
  )
  parser.add_argument(
      "--from-obs-dim", type=int, default=FLAT_OBS_DIM, help="source observation dim"
  )
  parser.add_argument(
      "--to-obs-dim",
      type=int,
      default=CURRENT_OBS_DIM,
      help="target observation dim (default: current = 42)",
  )
  parser.add_argument("--dry-run", action="store_true", help="only print the changes")
  args = parser.parse_args()

  source = pathlib.Path(args.checkpoint)
  if not source.is_file():
    print(f"no such checkpoint: {source}")
    return 2
  out_path = (
      pathlib.Path(args.out)
      if args.out
      else source.with_name(f"{source.stem}_obs{args.to_obs_dim}.pt")
  )
  if out_path.resolve() == source.resolve():
    print("refusing to overwrite the source checkpoint; pass --out")
    return 2

  ckpt = torch.load(source, map_location="cpu", weights_only=False)
  print(f"source    : {source}  (iter {ckpt.get('iter', '?')})")

  changes: list[str] = []
  for label, key in (("actor", "actor_state_dict"), ("critic", "critic_state_dict")):
    state = ckpt.get(key)
    if not isinstance(state, dict):
      print(f"  {key} missing, skipped")
      continue
    ckpt[key], ch = expand_state_dict(state, args.from_obs_dim, args.to_obs_dim, label)
    changes.extend(ch)

  if not changes:
    print("nothing to expand: the checkpoint already matches? check --from-obs-dim")
    return 1

  # The optimiser state belongs to the old parameter shapes: start it fresh.
  had_optimizer = isinstance(ckpt.get("optimizer_state_dict"), dict) and bool(
      ckpt["optimizer_state_dict"]
  )
  ckpt["optimizer_state_dict"] = {}
  ckpt["expanded_from"] = str(source)
  ckpt["expanded_obs_dims"] = [args.from_obs_dim, args.to_obs_dim]

  print(f"target    : {out_path}")
  for line in changes:
    print(f"  {line}")
  if had_optimizer:
    print("  optimizer_state_dict: cleared (parameter shapes changed)")

  if args.dry_run:
    print("dry run: nothing written")
    out_path = None
  else:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
      backup = out_path.with_suffix(out_path.suffix + ".bak")
      shutil.copy2(out_path, backup)
      print(f"  existing target backed up to {backup.name}")
    torch.save(ckpt, out_path)
    print(f"written   : {out_path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
