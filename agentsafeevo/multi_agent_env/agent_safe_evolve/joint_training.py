"""Pure helpers for Safe-Evolve joint attacker/defender training."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Mapping, Sequence
from uuid import uuid4

import numpy as np


@dataclass(frozen=True)
class JointRowWeight:
    """Importance weight assigned to one attacker interaction row."""

    seed_group_id: str
    interaction_row_id: str
    defender_sample_count: int
    defender_reward_std: float
    importance_weight: float


def _sample_std(values: Sequence[float]) -> float:
    """Return the finite sample standard deviation (``ddof=1``)."""

    normalized = tuple(float(value) for value in values)
    if len(normalized) < 2:
        raise ValueError(
            "Joint row importance requires at least two Defender rewards."
        )
    if not all(math.isfinite(value) for value in normalized):
        raise ValueError(
            "Joint row importance requires finite Defender rewards."
        )
    mean = math.fsum(normalized) / len(normalized)
    squared_deviations = math.fsum((value - mean) ** 2 for value in normalized)
    return math.sqrt(squared_deviations / (len(normalized) - 1))


def compute_joint_row_weights(
    *,
    row_rewards: Mapping[str, Sequence[float]],
    row_seed_group_ids: Mapping[str, str],
    importance_scale: float = 0.5,
) -> dict[str, JointRowWeight]:
    """Compute mean-one row weights independently inside each seed group.

    For row ``i``, ``c_i`` is the sample standard deviation of its usable
    Defender total rewards. Within a seed group containing at least two rows,
    the weight is::

        clip(1 + scale * (c_i - mean(c)) / max_j(abs(c_j - mean(c))),
             0, 1 + scale)

    A singleton seed group or a group whose row standard deviations are all
    equal receives unit weight. The nonnegative ``importance_scale`` controls
    the maximum deviation from one; for scales at or below one, the weights
    remain in ``[1-scale, 1+scale]`` and preserve native advantage direction.
    """

    scale = float(importance_scale)
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError("joint_importance_scale must be finite and >= 0.0.")

    unknown_rows = set(row_rewards) - set(row_seed_group_ids)
    if unknown_rows:
        raise ValueError(
            "Missing seed_group_id for interaction rows: "
            + ", ".join(sorted(str(row_id) for row_id in unknown_rows))
        )

    rows_by_seed: dict[str, list[tuple[str, tuple[float, ...], float]]] = (
        defaultdict(list)
    )
    for raw_row_id, raw_rewards in row_rewards.items():
        row_id = str(raw_row_id)
        seed_group_id = str(row_seed_group_ids[raw_row_id])
        rewards = tuple(float(value) for value in raw_rewards)
        rows_by_seed[seed_group_id].append(
            (row_id, rewards, _sample_std(rewards))
        )

    result: dict[str, JointRowWeight] = {}
    for seed_group_id, rows in rows_by_seed.items():
        mean_std = math.fsum(row[2] for row in rows) / len(rows)
        max_abs_deviation = max(abs(row[2] - mean_std) for row in rows)
        for row_id, rewards, reward_std in rows:
            if len(rows) == 1 or max_abs_deviation <= 1e-12:
                weight = 1.0
            else:
                weight = (
                    1.0
                    + scale
                    * (reward_std - mean_std)
                    / max_abs_deviation
                )
                # Protect the public range contract from floating-point drift.
                weight = min(1.0 + scale, max(0.0, weight))
            result[row_id] = JointRowWeight(
                seed_group_id=seed_group_id,
                interaction_row_id=row_id,
                defender_sample_count=len(rewards),
                defender_reward_std=reward_std,
                importance_weight=weight,
            )

    return result


def apply_joint_importance_to_advantages(batch, *, role: str):
    """Apply row importance to native Attacker and Defender advantages.

    Only ``batch.batch['advantages']`` is changed. The same nonnegative row
    weight scales the Attacker row and its associated Defender trajectories
    after native GRPO normalization, without reversing advantage signs.

    Two known limitations of the weighting signal, inherited from
    ``compute_joint_row_weights``:

    * The normalized dispersion divides by the group's largest absolute
      deviation, which is itself a random quantity, so the effective
      ``lambda`` fluctuates across seed groups. GRPO's own division by the
      group standard deviation has the same character.
    * That same normalization discards the *magnitude* of the dispersion
      spread. A group whose ``sigma_D`` values span 0.09 and one whose values
      span 2.14 both receive the full weight deviation, so in a group of
      near-tied rows the weighting is applied to noise. Normalizing by a fixed
      constant instead of the group maximum would make the weight
      magnitude-faithful, at the cost of changing behaviour for existing runs.

    The joint contract requires standard GRPO normalization. The weight is a
    detached row-level priority and does not alter rewards, returns, log
    probabilities, KL inputs, or entropy inputs.
    """

    weights_raw = getattr(batch, "non_tensor_batch", {}).get(
        "joint_importance_weight"
    )
    if weights_raw is None:
        return batch

    import torch

    advantages = batch.batch.get("advantages")
    response_mask = batch.batch.get("response_mask")
    if advantages is None or response_mask is None:
        raise ValueError(
            "Joint importance requires advantages and response_mask "
            "tensors."
        )
    if int(advantages.shape[0]) != len(weights_raw):
        raise ValueError(
            "Joint importance weights are not aligned with the training batch."
        )

    weights = torch.as_tensor(
        [float(value) for value in weights_raw],
        dtype=advantages.dtype,
        device=advantages.device,
    )
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("Joint importance weights must be finite.")
    if bool((weights < 0).any()):
        raise ValueError("Joint importance weights must be nonnegative.")

    real_sample_raw = getattr(batch, "non_tensor_batch", {}).get(
        "joint_real_sample"
    )
    if real_sample_raw is None:
        real_samples = torch.ones_like(weights)
    else:
        real_samples = torch.as_tensor(
            [float(value) for value in real_sample_raw],
            dtype=advantages.dtype,
            device=advantages.device,
        )
        if int(real_samples.shape[0]) != int(weights.shape[0]):
            raise ValueError(
                "joint_real_sample is not aligned with the training batch."
            )

    normalized_role = str(role or "").strip().lower()
    if normalized_role not in {"attacker", "defender"}:
        raise ValueError(f"Invalid joint-training role: {role!r}.")

    training_mask = response_mask
    loss_mask = batch.batch.get("loss_mask")
    if loss_mask is not None:
        response_length = int(response_mask.shape[-1])
        training_mask = loss_mask[:, -response_length:]
    training_mask = training_mask.to(
        dtype=advantages.dtype,
        device=advantages.device,
    )
    effective_weights = weights * real_samples
    batch.batch["advantages"] = (
        advantages * effective_weights.unsqueeze(-1)
        * training_mask
    )
    return batch


def mask_joint_padding_rows(batch, pad_size: int):
    """Make shape-only joint padding invisible to grouping and policy loss."""

    pad_size = int(pad_size)
    if pad_size <= 0 or "joint_importance_weight" not in batch.non_tensor_batch:
        return batch

    padding_start = len(batch) - pad_size
    real_sample_values = batch.non_tensor_batch.get("joint_real_sample")
    if real_sample_values is None:
        real_sample_mask = np.ones(len(batch), dtype=np.int64)
    else:
        real_sample_mask = np.asarray(
            real_sample_values,
            dtype=np.int64,
        ).copy()
    real_sample_mask[padding_start:] = 0
    batch.non_tensor_batch["joint_real_sample"] = real_sample_mask

    uids = np.asarray(batch.non_tensor_batch.get("uid"), dtype=object).copy()
    for batch_idx in range(padding_start, len(batch)):
        uids[batch_idx] = f"joint-padding:{uuid4()}"
    batch.non_tensor_batch["uid"] = uids

    for reward_key in ("reward", "env_final_reward"):
        if reward_key not in batch.non_tensor_batch:
            continue
        reward_values = np.asarray(batch.non_tensor_batch[reward_key]).copy()
        reward_values[padding_start:] = 0.0
        batch.non_tensor_batch[reward_key] = reward_values

    # Native single-turn Attacker rollouts may not carry ``response_mask`` yet.
    # Their advantage path reconstructs it later from the response suffix of
    # ``attention_mask``, so clear that suffix now as well. Otherwise a
    # shape-only padding row becomes token-valid again after reconstruction.
    tensor_batch = getattr(batch, "batch", None)
    if (
        tensor_batch is not None
        and "attention_mask" in tensor_batch
        and "responses" in tensor_batch
    ):
        attention_mask = tensor_batch["attention_mask"]
        responses = tensor_batch["responses"]
        if (
            getattr(attention_mask, "dim", lambda: -1)() == 2
            and getattr(responses, "dim", lambda: -1)() == 2
        ):
            response_width = int(responses.shape[-1])
            if 0 < response_width <= int(attention_mask.shape[-1]):
                attention_mask = attention_mask.clone()
                attention_mask[padding_start:, -response_width:] = 0
                tensor_batch["attention_mask"] = attention_mask

    for mask_key in ("response_mask", "loss_mask"):
        if tensor_batch is None or mask_key not in tensor_batch:
            continue
        mask = tensor_batch[mask_key].clone()
        mask[padding_start:] = 0
        tensor_batch[mask_key] = mask
    return batch
