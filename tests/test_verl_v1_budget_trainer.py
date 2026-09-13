# ABOUTME: Tests the GPU-minute budget trainer on verl's v1 (TransferQueue) trainer path:
# ABOUTME: registration, the per-step tick, clock persistence, banking, and the launcher flags.

import json
import os

import pytest

pytest.importorskip("verl")
pytest.importorskip("transfer_queue")

from omegaconf import OmegaConf  # noqa: E402

LAUNCH = [
    "--metadata-file", "m.json", "--claim-checkpoint", "/ckpt/a",
    "--budget-minutes", "16", "--bank-at", "8",
    "--config", "tuning/verl/configs/smoke_qwen3_grpo.yaml",
    "--wandb-project", "utilities",
]
ROW = {"checkpoint_path": "/ckpt/a", "total_minutes": 4.0}


class _Pool:
    def get_n_gpus(self):
        return 4


def _bare_trainer(cls, tmp_path, budget_minutes=16.0, marks=(8.0, 16.0), initial=4.0):
    """A trainer with the budget fields set and none of verl's workers built."""
    trainer = object.__new__(cls)
    trainer.config = OmegaConf.create({
        "trainer": {"save_freq": 20, "default_local_dir": str(tmp_path / "ckpts")},
        "actor_rollout_ref": {"model": {"path": str(tmp_path / "parent")}},
        "budget": {
            "budget_minutes": budget_minutes, "initial_total_minutes": initial,
            "metadata_path": str(tmp_path / "meta.json"), "models_dir": str(tmp_path / "models"),
            "bank_prefix": "parent", "sft_wandb_run_id": "sft123", "marks": list(marks),
        },
    })
    trainer.resource_pool_manager = _Pool()
    trainer.global_steps = 7
    trainer.total_training_steps = 10000
    trainer._init_budget(trainer.config)
    return trainer


def _classes():
    from tuning.verl.budget_trainer import BudgetTrackedTrainer
    from tuning.verl.budget_trainer_v1 import BudgetTrackedTrainerV1
    return [BudgetTrackedTrainer, BudgetTrackedTrainerV1]


def test_v1_trainer_is_registered_as_the_budget_sync_mode():
    from verl.trainer.ppo.v1 import PPOTrainerSync, get_trainer_cls
    from tuning.verl.budget_trainer_v1 import BudgetTrackedTrainerV1

    assert get_trainer_cls("budget_sync") is BudgetTrackedTrainerV1
    assert issubclass(BudgetTrackedTrainerV1, PPOTrainerSync)


@pytest.mark.parametrize("cls", _classes())
def test_tick_at_budget_ends_the_loop_and_forces_the_final_save(cls, tmp_path):
    """v1 decides is_last_step before on_step_begin, so the budget stop must both cap
    total_training_steps and pull the periodic save onto the step now starting."""
    trainer = _bare_trainer(cls, tmp_path)
    trainer._total_seconds = 16.0 * 60.0
    trainer._budget_tick()
    assert trainer.total_training_steps == 7
    assert trainer.config.trainer.save_freq == 1


@pytest.mark.parametrize("cls", _classes())
def test_tick_before_any_mark_leaves_the_save_cadence_alone(cls, tmp_path):
    trainer = _bare_trainer(cls, tmp_path)
    trainer._budget_tick()
    assert trainer.total_training_steps == 10000
    assert trainer.config.trainer.save_freq == 20
    assert trainer._pending_banks == []


@pytest.mark.parametrize("cls", _classes())
def test_tick_never_refires_marks_already_passed_on_resume(cls, tmp_path):
    trainer = _bare_trainer(cls, tmp_path, marks=(8.0, 16.0), initial=9.0)
    trainer._budget_tick()
    assert trainer._pending_banks == []
    assert trainer._engine.target_total_minutes == [16.0]


@pytest.mark.parametrize("cls", _classes())
def test_save_persists_the_clock_and_banks_pending_marks(cls, tmp_path, monkeypatch):
    trainer = _bare_trainer(cls, tmp_path)
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "config.json").write_text("{}")

    def fake_upstream_save(self):
        hf = tmp_path / "ckpts" / "global_step_7" / "actor" / "huggingface"
        hf.mkdir(parents=True)
        (hf / "model.safetensors").write_bytes(b"w")

    for base in cls.__mro__[1:]:
        if "_save_checkpoint" in vars(base):
            monkeypatch.setattr(base, "_save_checkpoint", fake_upstream_save)
            break
    trainer._budget_tick()  # step 6 started at 4m
    trainer._total_seconds = 8.5 * 60.0
    trainer._budget_tick()  # step 7 starts past the 8m mark
    assert trainer.config.trainer.save_freq == 1
    trainer._save_checkpoint()

    clock = json.load(open(tmp_path / "ckpts" / "global_step_7" / "budget_clock.json"))
    assert clock["total_seconds"] >= 8.5 * 60.0
    banks = os.listdir(tmp_path / "models")
    assert banks == ["parent_rl-8m_step-7"]
    assert os.path.exists(tmp_path / "models" / banks[0] / "config.json")
    rows = [json.loads(l) for l in open(tmp_path / "meta.json") if l.strip()]
    assert rows[0]["threshold_value"] == 8.0 and rows[0]["eval_only"] is True
    assert trainer.config.trainer.save_freq == 20
    assert trainer._pending_banks == []


@pytest.mark.parametrize("cls", _classes())
def test_load_restores_the_persisted_clock(cls, tmp_path, monkeypatch):
    trainer = _bare_trainer(cls, tmp_path)

    def fake_upstream_load(self):
        self.global_steps = 3

    for base in cls.__mro__[1:]:
        if "_load_checkpoint" in vars(base):
            monkeypatch.setattr(base, "_load_checkpoint", fake_upstream_load)
            break
    step_dir = tmp_path / "ckpts" / "global_step_3"
    step_dir.mkdir(parents=True)
    (step_dir / "budget_clock.json").write_text(json.dumps({"total_seconds": 600.0}))
    trainer._load_checkpoint()
    assert trainer.global_steps == 3
    assert trainer.total_minutes() == 10.0


@pytest.mark.parametrize("step, dumped", [(19, False), (20, True)])
def test_v1_dumps_rollouts_only_every_tenth_step(tmp_path, monkeypatch, step, dumped):
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer
    from tuning.verl.budget_trainer_v1 import BudgetTrackedTrainerV1

    dumps = []
    monkeypatch.setattr(PPOTrainer, "_log_rollout_data",
                        lambda self, batch, timing, path: dumps.append(path))
    trainer = _bare_trainer(BudgetTrackedTrainerV1, tmp_path)
    trainer.global_steps = step
    trainer._log_rollout_data(None, {}, "/dump")
    assert dumps == (["/dump"] if dumped else [])


def test_build_config_defaults_to_the_v1_budget_trainer(tmp_path):
    from tuning.verl.run_verl_grpo import build_config, parse_args

    config = build_config(parse_args(LAUNCH + ["--local-ckpt-root", str(tmp_path)]), ROW)
    assert config.trainer.use_v1 is True
    assert config.trainer.v1.trainer_mode == "budget_sync"
    assert config.transfer_queue.enable is True


def test_build_config_keeps_the_v0_trainer_for_legacy_checkpoint_trees(tmp_path):
    from tuning.verl.run_verl_grpo import build_config, parse_args

    args = parse_args(LAUNCH + ["--local-ckpt-root", str(tmp_path), "--trainer-impl", "v0"])
    config = build_config(args, ROW)
    assert config.trainer.use_v1 is False


def test_v1_task_runner_survives_rays_by_value_class_transfer():
    import ray.cloudpickle as cloudpickle
    from tuning.verl.budget_trainer_v1 import BudgetTaskRunnerV1

    wrapper = BudgetTaskRunnerV1.__ray_metadata__.modified_class
    reloaded = cloudpickle.loads(cloudpickle.dumps(wrapper))
    runner = reloaded()
    assert runner.trainer is None
    assert reloaded.run.__qualname__.startswith("_BudgetTaskRunnerV1.run")
