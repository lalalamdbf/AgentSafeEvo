"""Resolve exported checkpoints without loading their weights."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    name: str
    path: str


ROLE_NAMES = {
    "attacker": {"model_0", "attacker", "attacker_model"},
    "defender": {"model_1", "defender", "defender_model"},
}
STEP_RE = re.compile(r"(?:global_)?step[_-]?(\d+)")


def hf_identity(path: str) -> dict:
    """Reject FSDP shards/config-only exports; record inexpensive weight identities."""
    root = Path(path).expanduser().resolve()
    if not (root / "config.json").is_file():
        raise ValueError(f"Not an HF model directory (missing config.json): {root}")
    weights = sorted(set(root.glob("*.safetensors")) | set(root.glob("pytorch_model*.bin")))
    if not weights:
        raise ValueError(
            f"No HF weights in {root}. Export/merge the checkpoint first; "
            "FSDP model_world_size_* shards cannot be served directly."
        )
    for index in root.glob("*.index.json"):
        data = json.loads(index.read_text())
        for filename in set(data.get("weight_map", {}).values()):
            if not (root / filename).is_file():
                raise ValueError(f"Missing weight shard: {root / filename}")
    files = sorted(set(weights) | set(root.glob("*.json")) | set(root.glob("*.jinja")))
    return {"path": str(root), "files": [
        [p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in files
    ]}


def discover_models(*, base: str, root: str | None, role: str, steps: list[int],
                    template: str | None = None, role_root: bool = False) -> list[ModelSpec]:
    models = [ModelSpec("base", str(Path(base).expanduser().resolve()))]
    if not steps:
        return models
    if not root:
        raise ValueError(f"A checkpoint root is required for {role} steps {steps}")
    checkpoint_root = Path(root).expanduser().resolve()
    if not checkpoint_root.is_dir():
        raise ValueError(f"Checkpoint root does not exist: {checkpoint_root}")
    candidates: dict[int, list[Path]] = {step: [] for step in steps}
    if template:
        for step in steps:
            path = Path(template.format(root=str(checkpoint_root), role=role,
                                        model="model_0" if role == "attacker" else "model_1",
                                        step=step))
            candidates[step] = [path if path.is_absolute() else checkpoint_root / path]
    else:
        for config in checkpoint_root.rglob("config.json"):
            relative = config.parent.relative_to(checkpoint_root)
            parts = (checkpoint_root.name, *relative.parts)
            if not role_root and not ROLE_NAMES[role].intersection(parts):
                continue
            matches = [STEP_RE.fullmatch(part) for part in parts]
            found_steps = {int(m.group(1)) for m in matches if m}
            if len(found_steps) != 1:
                continue
            step = found_steps.pop()
            if step in candidates and (list(config.parent.glob("*.safetensors")) or
                                       list(config.parent.glob("pytorch_model*.bin"))):
                candidates[step].append(config.parent)
    for step in steps:
        paths = sorted(set(p.resolve() for p in candidates[step]))
        if len(paths) != 1:
            raise ValueError(
                f"Expected one {role} HF checkpoint for step {step}, found {len(paths)}: "
                f"{[str(p) for p in paths]}. Set --{role}-template or a role-specific root."
            )
        models.append(ModelSpec(f"step_{step}", str(paths[0])))
    return models


def model_manifest(models: list[ModelSpec]) -> list[dict]:
    return [{**asdict(model), "identity": hf_identity(model.path)} for model in models]
