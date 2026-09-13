# ABOUTME: Tests the per-step GRPO rollout observability: the share of prompt groups with no reward
# ABOUTME: variance (split into all-correct and all-wrong), the sampled table rows, and the trainer hook.

import numpy as np
import pytest

from tuning.verl.rollout_metrics import group_outcome_fractions, sample_indices


def test_zero_variance_groups_are_split_by_direction():
    """A group whose samples all score the same carries no GRPO advantage; which way
    it collapsed says whether the pool is too easy or too hard for the policy."""
    uids = ["a"] * 4 + ["b"] * 4 + ["c"] * 4 + ["d"] * 4
    scores = [1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0]
    fractions = group_outcome_fractions(uids, scores)
    assert fractions == {
        "batch/frac_groups_zero_std": 0.5,
        "batch/frac_groups_all_correct": 0.25,
        "batch/frac_groups_all_wrong": 0.25,
    }


def test_penalised_truncations_still_count_as_wrong():
    """With an overlong penalty a wrong answer can score below zero; a group of such
    answers is still all wrong, and a mix of penalties still has variance."""
    uids = ["a", "a", "b", "b"]
    scores = [-0.5, -0.5, -0.25, 0.0]
    fractions = group_outcome_fractions(uids, scores)
    assert fractions["batch/frac_groups_all_wrong"] == 0.5
    assert fractions["batch/frac_groups_zero_std"] == 0.5


def test_samples_lead_with_groups_that_carry_signal_and_pair_best_with_worst():
    uids = ["flat"] * 3 + ["mixed"] * 4
    scores = [0, 0, 0, 0, 1, 0, 1]
    assert sample_indices(uids, scores, groups=1, per_group=2) == [4, 5]


def test_samples_fall_back_to_flat_groups_when_nothing_is_mixed():
    uids = ["a", "a", "b", "b"]
    assert sample_indices(uids, [0, 0, 1, 1], groups=2, per_group=1) == [0, 2]


def test_samples_never_repeat_when_a_group_is_smaller_than_asked():
    assert sample_indices(["a", "a"], [1, 0], groups=1, per_group=4) == [0, 1]


class _Tokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)


class _Batch:
    """The fields of verl's DataProto that the rollout hook reads."""

    def __init__(self, uids, scores):
        import torch
        n = len(uids)
        self.non_tensor_batch = {"uid": np.array(uids, dtype=object)}
        self.batch = {
            "prompts": torch.arange(n).unsqueeze(1),
            "responses": torch.arange(n).unsqueeze(1) + 100,
            "response_mask": torch.ones(n, 3),
            "token_level_scores": torch.tensor(scores, dtype=torch.float).unsqueeze(1),
        }


class _Wandb:
    def __init__(self):
        self.run = object()
        self.logged = []

    def log(self, data, step, commit):
        self.logged.append((data, step, commit))

    def Table(self, columns, data):
        return {"columns": columns, "data": data}


def _rollout_trainer(monkeypatch, step):
    pytest.importorskip("verl")
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from tuning.verl.budget_trainer import BudgetTrackedTrainer

    dumps = []
    monkeypatch.setattr(RayPPOTrainer, "_log_rollout_data",
                        lambda self, batch, extra, timing, path: dumps.append(path))
    fake_wandb = _Wandb()
    monkeypatch.setitem(__import__("sys").modules, "wandb", fake_wandb)
    trainer = object.__new__(BudgetTrackedTrainer)
    trainer.global_steps = step
    trainer.tokenizer = _Tokenizer()
    return trainer, dumps, fake_wandb


def test_every_step_logs_group_outcomes_into_the_steps_own_row(monkeypatch):
    trainer, dumps, fake_wandb = _rollout_trainer(monkeypatch, step=7)
    trainer._log_rollout_data(_Batch(["a", "a", "b", "b"], [1, 1, 0, 1]), {}, {}, "/dump")
    assert fake_wandb.logged == [({
        "batch/frac_groups_zero_std": 0.5,
        "batch/frac_groups_all_correct": 0.5,
        "batch/frac_groups_all_wrong": 0.0,
    }, 7, False)]
    assert dumps == []


def test_every_tenth_step_dumps_the_batch_and_logs_a_sample_table(monkeypatch):
    trainer, dumps, fake_wandb = _rollout_trainer(monkeypatch, step=20)
    trainer._log_rollout_data(_Batch(["a", "a", "b", "b"], [1, 1, 0, 1]), {}, {}, "/dump")
    assert dumps == ["/dump"]
    table, step, commit = fake_wandb.logged[1]
    assert (step, commit) == (20, False)
    rows = table["rollouts/samples"]["data"]
    assert rows[0] == ["b", "3", "103", 1.0, 3]
    assert rows[1] == ["b", "2", "102", 0.0, 3]


def test_build_config_dumps_rollouts_beside_the_runs_checkpoints(tmp_path):
    pytest.importorskip("verl")
    from tuning.verl.run_verl_grpo import build_config, parse_args

    args = parse_args([
        "--metadata-file", "m.json", "--claim-checkpoint", "/ckpt/a",
        "--budget-minutes", "16", "--bank-at", "8",
        "--config", "tuning/verl/configs/smoke_qwen3_grpo.yaml",
        "--wandb-project", "utilities", "--local-ckpt-root", str(tmp_path), "--trainer-impl", "v0",
    ])
    config = build_config(args, {"checkpoint_path": "/ckpt/a", "total_minutes": 4.0})
    assert config.trainer.rollout_data_dir == str(tmp_path / "a_B16" / "rollouts")
