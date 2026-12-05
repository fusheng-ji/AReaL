# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import torch

from areal.utils import stats_tracker
from areal.utils.data import TrajBatchMeta
from areal.utils.stats_tracker import ReduceType


def log_arena_stream_training_counts(
    meta: TrajBatchMeta, loss_mask: torch.Tensor
) -> None:
    """Count training inputs per Arena stream once per successful update.

    Export sums over the engine's DP group without model-parallel duplication.
    Names and definitions match the global PPO input denominators: n_groups
    counts input groups, n_seqs counts tensor rows, n_tokens includes all padded
    positions, and n_valid_tokens counts nonzero preprocessed loss-mask entries.
    Zero-advantage tokens still count; these are not gradient contribution counts.
    """
    if not meta.rollout_groups or not any(
        group is not None and group.arena_stream_name is not None
        for group in meta.rollout_groups
    ):
        return
    row_tokens = loss_mask.bool().sum(dim=-1, dtype=torch.float64)
    counts: dict[str, Counter[str]] = {}
    tokens: dict[str, torch.Tensor] = {}
    for group, group_tokens in zip(
        meta.rollout_groups, row_tokens.split(meta.traj_group_sizes), strict=True
    ):
        if group is None or group.arena_stream_name is None:
            continue
        name = group.arena_stream_name
        counts.setdefault(name, Counter()).update(
            n_groups=1,
            n_seqs=group_tokens.numel(),
            n_tokens=group_tokens.numel() * loss_mask.shape[-1],
        )
        total = group_tokens.sum().reshape(1)
        tokens[name] = tokens[name] + total if name in tokens else total
    for name, stream in counts.items():
        stats_tracker.stat_compact(
            torch.ones(1, dtype=torch.bool, device=loss_mask.device),
            ReduceType.SUM,
            **{
                f"stream/{name}/{key}": torch.tensor(
                    [value], dtype=torch.float64, device=loss_mask.device
                )
                for key, value in stream.items()
            },
            **{f"stream/{name}/n_valid_tokens": tokens[name]},
        )


def log_train_inference_stats(
    trainer_logp: torch.Tensor,
    rollout_logp: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    """Compare recomputed and original rollout logprobs before PPO overwrites them.

    Both inputs use next-token alignment. This includes policy drift for stale
    rollouts; it measures engine agreement only for matching policy versions.
    Ratio tails follow R3's extreme token fraction F(tau), Eq. (3) in
    https://arxiv.org/abs/2510.11370. Matching a live dashboard also requires
    matching its mask, sampling convention, and compared policy versions.
    """
    if trainer_logp.shape != rollout_logp.shape or trainer_logp.shape != mask.shape:
        raise ValueError("Trainer logprobs, rollout logprobs, and mask must match")
    with stats_tracker.scope("ppo_actor/train_infer"):
        mask = mask.bool()
        trainer_logp = trainer_logp.detach().double()
        rollout_logp = rollout_logp.detach().double()
        finite_logps = torch.isfinite(trainer_logp) & torch.isfinite(rollout_logp)
        delta = torch.where(mask, trainer_logp - rollout_logp, 0.0)
        stats_tracker.stat_compact(
            mask, ReduceType.SUM, n_valid_tokens=torch.ones_like(delta)
        )
        stats_tracker.stat_compact(
            mask,
            ReduceType.AVG_MIN_MAX,
            logp_diff=delta,
            logp_abs_diff=delta.abs(),
        )
        k3 = delta.expm1() - delta
        stats_tracker.stat_compact(
            mask,
            ReduceType.AVG,
            trainer_nll=torch.where(mask, -trainer_logp, 0.0),
            rollout_nll=torch.where(mask, -rollout_logp, 0.0),
            kl_k1=-delta,
            kl_k2=delta.square() / 2,
            kl_k3=k3,
            kl_k3_overflow_fraction=(~torch.isfinite(k3) & finite_logps).double(),
            logp_diff_squared=delta.square(),
            nonfinite_logp_fraction=(~finite_logps).double(),
        )
        for threshold in (1.5, 2, 3, 5, 10):
            stats_tracker.stat_compact(
                mask,
                ReduceType.AVG,
                **{
                    # A NaN comparison is false, which would otherwise turn
                    # corrupt valid tokens into apparently healthy zero tails.
                    f"ratio_outside_{threshold}": torch.where(
                        finite_logps,
                        (delta.abs() > math.log(threshold)).double(),
                        float("nan"),
                    )
                },
            )


# Cumulative |train logp - rollout logp| thresholds. Fixed values keep metric
# keys and the cross-worker reduction identical on every rank, and the
# fractions form an empirical CDF from which percentiles can be read.
_LOGP_ABS_DIFF_THRESHOLDS = (
    ("0", 0.0),
    ("1e_6", 1e-6),
    ("1e_4", 1e-4),
    ("1e_2", 1e-2),
    ("1", 1.0),
)


def _rows(value: torch.Tensor) -> torch.Tensor:
    return value.unsqueeze(0) if value.ndim == 1 else value


def rollout_train_version_masks(
    versions: torch.Tensor,
    current_version: int,
    mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Split supervised tokens by the policy version that generated them.

    ``versions`` is next-token aligned, with negative values for tokens that
    were not generated (prompts, padding). Only ``same_version`` tokens compare
    two log-probabilities from identical weights; ``stale`` tokens also include
    genuine policy change. ``mixed_seq_same_version`` are same-version tokens in
    sequences that span several versions, i.e. generation was interrupted by a
    weight update and resumed.
    """
    versions = versions.to(device=mask.device, dtype=torch.int64)
    generated = mask & (versions >= 0)
    same = generated & (versions == int(current_version))
    stale = generated & (versions < int(current_version))
    rows_generated = _rows(generated)
    rows_versions = _rows(versions)
    high = torch.where(rows_generated, rows_versions, torch.iinfo(torch.int64).min)
    low = torch.where(rows_generated, rows_versions, torch.iinfo(torch.int64).max)
    mixed_rows = rows_generated.any(dim=-1) & (high.amax(dim=-1) > low.amin(dim=-1))
    mixed = (rows_generated & mixed_rows.unsqueeze(-1)).reshape(generated.shape)
    return {
        "same_version": same,
        "stale": stale,
        "mixed_seq_same_version": same & mixed,
    }


def log_rollout_train_consistency_stats(
    train_logp: torch.Tensor,
    rollout_logp: torch.Tensor,
    mask: torch.Tensor,
    versions: torch.Tensor | None = None,
    current_version: int | None = None,
) -> None:
    """Log exact train/rollout log-probability agreement, split by policy version.

    All inputs use next-token alignment. ``mismatch_tokens`` counts tokens whose
    log-probabilities differ at all (``!=``, not a tolerance), so it measures
    bitwise agreement between the training and rollout engines. In asynchronous
    training only ``same_version`` tokens are expected to agree; ``stale`` tokens
    also include policy change. Without ``versions`` only totals are logged.

    Every key is recorded on every call, including empty splits, so that the
    collective cross-worker reduction sees the same keys on every rank.
    """
    if train_logp.shape != rollout_logp.shape or train_logp.shape != mask.shape:
        raise ValueError("Trainer logprobs, rollout logprobs, and mask must match")
    mask = mask.bool()
    delta = train_logp.detach().double() - rollout_logp.detach().double()
    finite = torch.isfinite(delta)
    abs_delta = torch.where(finite, delta.abs(), 0.0)
    ratio_dev = torch.where(finite, delta.expm1().abs(), 0.0)
    finite_ratio = finite & torch.isfinite(ratio_dev)
    ones = torch.ones_like(delta)
    # NaN != 0, so non-finite tokens also count as mismatches.
    mismatch = (delta != 0).double()

    splits: dict[str, torch.Tensor] = {"": mask}
    if versions is not None and current_version is not None:
        if versions.shape != mask.shape:
            raise ValueError("versions must match the logprob shape")
        splits.update(rollout_train_version_masks(versions, current_version, mask))

    with stats_tracker.scope("compute_logp"):
        with stats_tracker.scope("consistency"):
            stats_tracker.stat_compact(
                mask,
                ReduceType.SUM,
                n_valid_tokens=ones,
                mismatch_tokens=mismatch,
                nonfinite_tokens=(~finite).double(),
            )
            for name, split in splits.items():
                prefix = f"{name}_" if name else ""
                if name:
                    stats_tracker.stat_compact(
                        split,
                        ReduceType.SUM,
                        **{
                            f"n_{name}_tokens": ones,
                            f"{name}_mismatch_tokens": mismatch,
                        },
                    )
                stats_tracker.stat_compact(
                    split & finite,
                    ReduceType.AVG_MIN_MAX,
                    **{f"{prefix}logp_abs_diff": abs_delta},
                )
                stats_tracker.stat_compact(
                    split & finite_ratio,
                    ReduceType.AVG_MIN_MAX,
                    **{f"{prefix}importance_ratio_abs_dev": ratio_dev},
                )
                stats_tracker.stat_compact(
                    split & finite,
                    ReduceType.AVG,
                    **{
                        f"{prefix}logp_abs_diff_le_{tag}_fraction": (
                            abs_delta <= threshold
                        ).double()
                        for tag, threshold in _LOGP_ABS_DIFF_THRESHOLDS
                    },
                )


def infer_token_denominator(
    input_data: dict[str, Any],
    fallback: torch.Tensor,
) -> torch.Tensor:
    """Infer the full token mask for stats logging.

    Context parallelism may slice intermediate tensors such as ``loss_mask`` or
    model outputs, while the original micro-batch metadata still describes the
    full logical sequence. Prefer that metadata for ``n_tokens`` so statistics
    stay consistent with and without context parallelism.
    """
    common_kwargs = {"dtype": torch.bool, "device": fallback.device}

    attention_mask = input_data.get("attention_mask")
    if isinstance(attention_mask, torch.Tensor):
        return torch.ones_like(attention_mask, **common_kwargs)

    cu_seqlens = input_data.get("cu_seqlens")
    if isinstance(cu_seqlens, torch.Tensor) and cu_seqlens.numel() > 0:
        return torch.ones(int(cu_seqlens[-1].item()), **common_kwargs)

    input_ids = input_data.get("input_ids")
    # Tree-packed batches keep input_ids padded to tree size while token-level
    # stats stay at packed-token length. Only reuse input_ids when it already
    # matches the stat tensor shape.
    if isinstance(input_ids, torch.Tensor) and input_ids.shape == fallback.shape:
        return torch.ones_like(input_ids, **common_kwargs)

    return torch.ones_like(fallback, **common_kwargs)
