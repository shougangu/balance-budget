# ABOUTME: Budget-clock binding for verl's v1 (TransferQueue) trainer, registered as the
# ABOUTME: "budget_sync" trainer mode, plus the Ray task runner that runs under it.

import ray

from verl.trainer import main_ppo
from verl.trainer.ppo.v1 import PPOTrainerSync, get_trainer_cls, register_trainer

from tuning.verl.budget_trainer import BudgetClock

TRAINER_MODE = "budget_sync"


@register_trainer(TRAINER_MODE)
class BudgetTrackedTrainerV1(BudgetClock, PPOTrainerSync):
    """PPOTrainerSync on the budget clock.

    v1's fit() fixes is_last_step before on_step_begin, so the tick's cap on
    total_training_steps alone would end the loop without a final save; the tick's
    save_freq=1 is what makes the step now starting save, and fit() reads save_freq
    after the step. Dynamic sampling (algorithm.filter_groups) is the replay
    buffer's business and needs nothing here.
    """

    def __init__(self, config):
        super().__init__(config)
        self._init_budget(config)

    def on_step_begin(self):
        self._budget_tick()
        super().on_step_begin()

    def _save_checkpoint(self):
        # Fold the step just finished into the clock so the persisted clock and any
        # banked row describe the weights being saved.
        self._advance_clock()
        super()._save_checkpoint()
        self._finish_save()

    def _load_checkpoint(self):
        super()._load_checkpoint()
        self._restore_clock()

    def _log_rollout_data(self, batch, timing_raw, rollout_data_dir):
        # verl calls this every step once trainer.rollout_data_dir is set.
        if self._is_rollout_sample_step():
            super()._log_rollout_data(batch, timing_raw, rollout_data_dir)


class _BudgetTaskRunnerV1(main_ppo.TaskRunnerV1.__ray_actor_class__):
    """Upstream TaskRunnerV1.run, with this module imported in the actor process so
    the budget_sync mode is registered where get_trainer_cls looks it up.

    Subclasses the undecorated class behind ray.remote: TaskRunnerV1's methods carry
    no zero-arg super(), so the by-value copy ray ships to the actor reconstructs.
    """

    def run(self, config):
        assert get_trainer_cls(TRAINER_MODE) is BudgetTrackedTrainerV1
        upstream = main_ppo.TaskRunnerV1.__ray_actor_class__.run
        return upstream(self, config)


BudgetTaskRunnerV1 = ray.remote(_BudgetTaskRunnerV1)
