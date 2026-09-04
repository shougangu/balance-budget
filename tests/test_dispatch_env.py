# ABOUTME: Tests that live-dispatched sbatch workers do not inherit the SFT job's wandb run
# ABOUTME: identity, which would make a worker log into the SFT run instead of its own.

from unittest.mock import patch

import tuning.training.pipeline.orchestrator as orch


def _submit_and_capture_env(monkeypatch):
    monkeypatch.setenv("WANDB_RUN_ID", "l8bv216kf3")
    monkeypatch.setenv("WANDB_API_KEY", "key-stays")
    seen = {}

    def fake_run(cmd, capture_output, text, env):
        seen["env"] = env
        class Result:
            returncode = 0
            stdout = "Submitted batch job 123\n"
            stderr = ""
        return Result()

    with patch.object(orch.subprocess, "run", side_effect=fake_run):
        job_id = orch._submit_sbatch_worker("worker.sh", ["--x"])
    assert job_id == "123"
    return seen["env"]


def test_worker_env_drops_the_parent_wandb_run_id(monkeypatch):
    env = _submit_and_capture_env(monkeypatch)
    assert "WANDB_RUN_ID" not in env


def test_worker_env_keeps_the_wandb_credentials(monkeypatch):
    env = _submit_and_capture_env(monkeypatch)
    assert env["WANDB_API_KEY"] == "key-stays"
