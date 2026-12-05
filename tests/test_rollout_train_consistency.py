"""Tests for exact rollout/train log-probability consistency metrics."""

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from areal.trainer.ppo.actor import PPOActor
from areal.trainer.ppo.stats import (
    log_rollout_train_consistency_stats,
    rollout_train_version_masks,
)
from areal.utils.stats_tracker import DistributedStatsTracker

PREFIX = "compute_logp/consistency/"


def _export(*calls):
    tracker = DistributedStatsTracker()
    with patch("areal.trainer.ppo.stats.stats_tracker", tracker):
        for args, kwargs in calls:
            log_rollout_train_consistency_stats(*args, **kwargs)
    return {
        key[len(PREFIX) :]: value
        for key, value in tracker.export().items()
        if key.startswith(PREFIX)
    }


def test_bitwise_equal_logprobs_have_no_mismatch():
    logp = torch.tensor([-0.5, -1.25, -3.0])
    stats = _export(((logp, logp.clone(), torch.ones(3).bool()), {}))

    assert stats["n_valid_tokens"] == 3
    assert stats["mismatch_tokens"] == 0
    assert stats["nonfinite_tokens"] == 0
    assert stats["logp_abs_diff/max"] == 0
    assert stats["importance_ratio_abs_dev/max"] == 0
    assert stats["logp_abs_diff_le_0_fraction"] == 1


def test_any_difference_counts_as_mismatch_and_feeds_the_cdf():
    train = torch.tensor([-1.0, -1.0, -1.0, -1.0], dtype=torch.float64)
    rollout = train + torch.tensor([0.0, 1e-8, 1e-3, 2.0], dtype=torch.float64)
    stats = _export(((train, rollout, torch.ones(4).bool()), {}))

    assert stats["mismatch_tokens"] == 3
    assert stats["logp_abs_diff/max"] == pytest.approx(2.0)
    assert stats["logp_abs_diff_le_0_fraction"] == 0.25
    assert stats["logp_abs_diff_le_1e_6_fraction"] == 0.5
    assert stats["logp_abs_diff_le_1e_4_fraction"] == 0.5
    assert stats["logp_abs_diff_le_1e_2_fraction"] == 0.75
    assert stats["logp_abs_diff_le_1_fraction"] == 0.75
    assert stats["importance_ratio_abs_dev/max"] == pytest.approx(abs(math.expm1(-2.0)))


def test_masked_tokens_are_ignored_even_when_nonfinite():
    train = torch.tensor([-1.0, float("nan")])
    rollout = torch.tensor([-1.0, float("inf")])
    stats = _export(((train, rollout, torch.tensor([True, False])), {}))

    assert stats["n_valid_tokens"] == 1
    assert stats["mismatch_tokens"] == 0
    assert stats["nonfinite_tokens"] == 0
    assert stats["logp_abs_diff/max"] == 0


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_valid_token_is_a_mismatch_but_not_a_magnitude(invalid):
    train = torch.tensor([invalid, -1.0])
    rollout = torch.tensor([-1.0, -1.5])
    stats = _export(((train, rollout, torch.ones(2).bool()), {}))

    assert stats["mismatch_tokens"] == 2
    assert stats["nonfinite_tokens"] == 1
    assert stats["logp_abs_diff/avg"] == pytest.approx(0.5)
    assert stats["logp_abs_diff_le_1_fraction"] == 1


def test_version_split_separates_same_version_from_stale_tokens():
    # Two sequences, current version 3. Prompt tokens have version -1.
    versions = torch.tensor([[-1, 3, 3, 3], [-1, 2, 2, 3]])
    mask = torch.tensor([[False, True, True, True], [False, True, True, True]])
    train = torch.full((2, 4), -1.0)
    rollout = train.clone()
    rollout[0, 2] = -1.5  # same-version mismatch (a real engine difference)
    rollout[1, 1] = -2.0  # stale mismatch (policy changed since generation)
    stats = _export(
        ((train, rollout, mask), {"versions": versions, "current_version": 3})
    )

    assert stats["n_valid_tokens"] == 6
    assert stats["mismatch_tokens"] == 2
    assert stats["n_same_version_tokens"] == 4
    assert stats["same_version_mismatch_tokens"] == 1
    assert stats["n_stale_tokens"] == 2
    assert stats["stale_mismatch_tokens"] == 1
    # Only the second sequence spans two versions.
    assert stats["n_mixed_seq_same_version_tokens"] == 1
    assert stats["mixed_seq_same_version_mismatch_tokens"] == 0
    assert stats["same_version_logp_abs_diff/max"] == pytest.approx(0.5)
    assert stats["same_version_logp_abs_diff_le_0_fraction"] == 0.75
    assert stats["stale_logp_abs_diff/max"] == pytest.approx(1.0)


def test_without_versions_only_totals_are_logged():
    logp = torch.tensor([-1.0, -2.0])
    stats = _export(((logp, logp, torch.ones(2).bool()), {"current_version": 3}))

    assert stats["n_valid_tokens"] == 2
    assert not any("same_version" in key or "stale" in key for key in stats)


def test_empty_splits_still_record_counts():
    versions = torch.tensor([1, 1])
    logp = torch.tensor([-1.0, -2.0])
    stats = _export(
        (
            (logp, logp, torch.ones(2).bool()),
            {"versions": versions, "current_version": 1},
        )
    )

    assert stats["n_same_version_tokens"] == 2
    assert stats["n_stale_tokens"] == 0
    assert stats["stale_mismatch_tokens"] == 0
    assert "stale_logp_abs_diff/avg" not in stats


def test_unequal_batches_are_token_weighted():
    stats = _export(
        ((torch.tensor([-1.0]), torch.tensor([-3.0]), torch.ones(1).bool()), {}),
        (
            (torch.full((3,), -1.0), torch.full((3,), -1.0), torch.ones(3).bool()),
            {},
        ),
    )

    assert stats["n_valid_tokens"] == 4
    assert stats["mismatch_tokens"] == 1
    assert stats["logp_abs_diff/avg"] == pytest.approx(0.5)
    assert stats["logp_abs_diff_le_0_fraction"] == 0.75


def test_shape_mismatches_raise():
    logp = torch.zeros(3)
    with pytest.raises(ValueError, match="must match"):
        log_rollout_train_consistency_stats(logp, torch.zeros(2), torch.ones(3).bool())
    with pytest.raises(ValueError, match="versions must match"):
        log_rollout_train_consistency_stats(
            logp,
            logp,
            torch.ones(3).bool(),
            versions=torch.zeros(2),
            current_version=0,
        )


def test_version_masks_handle_packed_one_dimensional_input():
    masks = rollout_train_version_masks(
        torch.tensor([-1, 4, 5, 5]), 5, torch.tensor([False, True, True, True])
    )

    assert masks["same_version"].tolist() == [False, False, True, True]
    assert masks["stale"].tolist() == [False, True, False, False]
    assert masks["mixed_seq_same_version"].tolist() == [False, False, True, True]


def test_actor_aligns_rollout_tensors_and_reads_engine_version():
    actor = object.__new__(PPOActor)
    actor.engine = SimpleNamespace(get_version=lambda: 7)
    # Raw AReaL layout: position i holds token i; train logp at i predicts i + 1.
    data = {
        "logprobs": torch.tensor([[0.0, -1.0, -2.0, -3.0]]),
        "loss_mask": torch.tensor([[0, 1, 1, 1]]),
        "versions": torch.tensor([[-1, 6, 7, 7]]),
    }
    train_logp = torch.tensor([[-1.0, -2.5, -3.0, 0.0]])
    tracker = DistributedStatsTracker()
    with (
        patch("areal.trainer.ppo.actor.stats_tracker", tracker),
        patch("areal.trainer.ppo.stats.stats_tracker", tracker),
    ):
        actor._log_r3_rollout_train_logp_stats(
            train_logp=train_logp, data=data, r3_enabled=False
        )
    stats = tracker.export()

    # Aligned positions 0..2 are valid; the last position is never compared.
    assert stats[PREFIX + "n_valid_tokens"] == 3
    assert stats[PREFIX + "mismatch_tokens"] == 1
    assert stats[PREFIX + "n_stale_tokens"] == 1
    assert stats[PREFIX + "n_same_version_tokens"] == 2
    assert stats[PREFIX + "same_version_mismatch_tokens"] == 1
    # The existing R3 metrics are still logged.
    assert stats["compute_logp/r3/n_valid_tokens"] == 3
