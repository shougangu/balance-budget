# ABOUTME: GPU-minute budget clock for verl trainers: ticks a wall x nGPU clock once per
# ABOUTME: step, banks HF checkpoints + metadata rows at marks, stops at budget; v0 binding.

import json
import os
import shutil
import time

import ray

# verl 0.9.0 (pinned; see SETUP.md). The v0 stack is deprecated upstream but is the
# battle-tested synchronous colocate path; budget_trainer_v1 binds the same clock to
# the v1 (TransferQueue) trainer, which is where dynamic sampling lives.
from verl.trainer import main_ppo_v0
from verl.trainer.ppo.ray_trainer import RayPPOTrainer

from tuning.training.passk.decisions import CheckpointDecisionEngine
from tuning.training.pipeline.checkpoint_metadata import append_metadata_row
from tuning.verl.export import carry_parent_config
from tuning.verl.rollout_metrics import group_outcome_fractions, sample_indices

CLOCK_FILENAME = "budget_clock.json"
# Steps between full rollout dumps (JSONL on disk) and wandb sample tables; one dump of
# a 64x8 batch at 16k tokens is ~15 MB.
ROLLOUT_SAMPLE_EVERY = 10
SAMPLE_GROUPS = 4
SAMPLE_PER_GROUP = 4


class BudgetClock:
    """Stopping condition and banking for a verl trainer that spends a GPU-minute budget.

    Mixed into a trainer class. The clock advances by (wall seconds since the previous
    tick) x nGPU, seeded with the claimed SFT mark's total_minutes, so
    train/total_minutes is the cumulative cell budget exactly as on the SFT side.
    The host trainer calls _budget_tick once at the start of every step, brackets its
    own end-of-step save with _advance_clock and _finish_save so the banked weights,
    dataloader state, step label and persisted clock all agree, and calls
    _restore_clock after loading a checkpoint. A decided mark or the budget end pulls
    trainer.save_freq to 1 so the save lands on the step now starting, and the budget
    end also caps total_training_steps so the loop ends after that step.
    """

    def _init_budget(self, config):
        budget = config.budget
        self._budget_minutes = float(budget.budget_minutes)
        self._total_seconds = float(budget.initial_total_minutes) * 60.0
        self._metadata_path = budget.metadata_path
        self._models_dir = budget.models_dir
        self._bank_prefix = budget.bank_prefix
        self._sft_wandb_run_id = budget.get("sft_wandb_run_id", "")
        self._engine = CheckpointDecisionEngine(
            target_thresholds=[],
            early_tuples=None,
            max_checkpoint_gap=None,
            target_total_minutes=list(budget.marks),
        )
        self._tick = None
        self._pending_banks = []
        self._native_save_freq = config.trainer.save_freq
        assert self._native_save_freq > 0, (
            "budget banking rides on verl's end-of-step save; set trainer.save_freq > 0"
        )

    # -- clock ---------------------------------------------------------------

    def _n_gpus(self):
        return self.resource_pool_manager.get_n_gpus()

    def total_minutes(self):
        return self._total_seconds / 60.0

    def _advance_clock(self):
        now = time.perf_counter()
        if self._tick is not None:
            self._total_seconds += (now - self._tick) * self._n_gpus()
        self._tick = now

    def _budget_tick(self):
        if self._tick is None:
            # First step (fresh or resumed): never re-fire marks already passed.
            self._engine.target_total_minutes = [
                t for t in self._engine.target_total_minutes if t > self.total_minutes()
            ]
        self._advance_clock()

        total_minutes = self.total_minutes()
        self._log_total_minutes(total_minutes)

        decisions = self._engine.decide(
            primary_metric=0.0, history=[], data_points_seen=0,
            last_checkpoint_data_points=0, total_minutes=total_minutes,
        )
        if decisions:
            for decision in decisions:
                print(f"[Budget] {decision.metadata_value:g}m mark crossed "
                      f"(actual {total_minutes:.2f}m); banking at this step's save")
            self._pending_banks.extend(decisions)
            # Pull verl's periodic save onto this step; _finish_save restores it.
            self.config.trainer.save_freq = 1

        if total_minutes >= self._budget_minutes:
            # Make the step now starting the last one and make sure it saves.
            print(f"[Budget] budget {self._budget_minutes:g}m reached at "
                  f"{total_minutes:.2f}m; stopping after this step")
            self.total_training_steps = min(self.total_training_steps, self.global_steps)
            self.config.trainer.save_freq = 1

    def _log_total_minutes(self, total_minutes):
        self._log_into_step({"train/total_minutes": total_minutes})

    def _log_into_step(self, data):
        """Stage data in the wandb row verl commits at the end of the current step."""
        import wandb
        if wandb.run is not None:
            wandb.log(data, step=self.global_steps, commit=False)

    def _is_rollout_sample_step(self):
        return self.global_steps % ROLLOUT_SAMPLE_EVERY == 0

    # -- banking on verl's own save -------------------------------------------

    def _global_step_dir(self):
        return os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}",
        )

    def _finish_save(self):
        with open(os.path.join(self._global_step_dir(), CLOCK_FILENAME), "w") as fh:
            json.dump({"total_seconds": self._total_seconds}, fh)
        for decision in self._pending_banks:
            self._bank(decision)
        self._pending_banks = []
        self.config.trainer.save_freq = self._native_save_freq

    def _bank(self, decision):
        source = os.path.join(self._global_step_dir(), "actor", "huggingface")
        import wandb
        run_id = wandb.run.id if wandb.run is not None else ""
        name = f"{self._bank_prefix}_rl-{decision.label}_step-{self.global_steps}"
        if run_id:
            name = f"{name}_{run_id}"
        destination = os.path.join(self._models_dir, name)
        # Banked marks live on /project; verl's own checkpoint tree stays on scratch.
        shutil.copytree(source, destination, dirs_exist_ok=True)
        carry_parent_config(self.config.actor_rollout_ref.model.path, destination)
        append_metadata_row(self._metadata_path, {
            "global_step": self.global_steps,
            "checkpoint_path": destination,
            "total_minutes": self.total_minutes(),
            "threshold_type": decision.metadata_type,
            "threshold_value": decision.metadata_value,
            # RL checkpoints are evaluated offline but never seed another worker.
            "eval_only": True,
            "claimed": True,
            "wandb_run_id": run_id,
            "rl_wandb_run_id": run_id,
            "sft_wandb_run_id": self._sft_wandb_run_id,
        })
        print(f"[Budget] banked {destination}")

    def _restore_clock(self):
        if self.global_steps <= 0:
            return
        clock_path = os.path.join(self._global_step_dir(), CLOCK_FILENAME)
        if os.path.isfile(clock_path):
            with open(clock_path) as fh:
                self._total_seconds = float(json.load(fh)["total_seconds"])
            print(f"[Budget] resumed clock at {self.total_minutes():.2f}m "
                  f"(step {self.global_steps})")


class BudgetTrackedTrainer(BudgetClock, RayPPOTrainer):
    """RayPPOTrainer on the budget clock.

    _get_gen_batch runs once per step at step start, before fit() decides
    is_last_step, so the tick's cap on total_training_steps makes the step now
    starting the last one; _save_checkpoint is verl's own end-of-step save.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_budget(self.config)

    def _get_gen_batch(self, batch):
        self._budget_tick()
        return super()._get_gen_batch(batch)

    def _save_checkpoint(self):
        # Fold the step just finished into the clock so the persisted clock and any
        # banked row describe the weights being saved.
        self._advance_clock()
        super()._save_checkpoint()
        self._finish_save()

    def _load_checkpoint(self):
        super()._load_checkpoint()
        self._restore_clock()

    def _log_rollout_data(self, batch, reward_extra_infos_dict, timing_raw, rollout_data_dir):
        # verl calls this every step once trainer.rollout_data_dir is set, after the
        # update and before the step's metrics are committed.
        uids = batch.non_tensor_batch["uid"].tolist()
        scores = batch.batch["token_level_scores"].sum(-1).tolist()
        self._log_into_step(group_outcome_fractions(uids, scores))
        if not self._is_rollout_sample_step():
            return
        super()._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)
        import wandb
        lengths = batch.batch["response_mask"].sum(-1).tolist()
        rows = [
            [uids[i],
             self.tokenizer.decode(batch.batch["prompts"][i], skip_special_tokens=True),
             self.tokenizer.decode(batch.batch["responses"][i], skip_special_tokens=True),
             float(scores[i]), int(lengths[i])]
            for i in sample_indices(uids, scores, SAMPLE_GROUPS, SAMPLE_PER_GROUP)
        ]
        columns = ["uid", "prompt", "response", "score", "response_tokens"]
        self._log_into_step({"rollouts/samples": wandb.Table(columns=columns, data=rows)})


class _BudgetTaskRunner(main_ppo_v0.BaseTaskRunner):
    """Upstream TaskRunner.run with BudgetTrackedTrainer in place of RayPPOTrainer.

    Not a subclass of the upstream TaskRunner: ray.remote copies every method into
    its actor wrapper and ships the wrapper to the actor process by value, and the
    copied __init__ then carries a by-value clone of TaskRunner in its super()
    closure that is not the class in the actor's MRO. Instead run() resolves the
    upstream function inside the actor, where main_ppo_v0 is the real module, and
    rebinds the module-level RayPPOTrainer name that the upstream body constructs.
    """

    def run(self, config):
        upstream = main_ppo_v0.TaskRunner.__ray_actor_class__.run
        assert main_ppo_v0.RayPPOTrainer is RayPPOTrainer, (
            "verl no longer builds RayPPOTrainer by that name in main_ppo_v0; "
            "re-diff TaskRunner.run against the pinned release"
        )
        main_ppo_v0.RayPPOTrainer = BudgetTrackedTrainer
        return upstream(self, config)


BudgetTaskRunner = ray.remote(_BudgetTaskRunner)
