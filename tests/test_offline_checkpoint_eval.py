# ABOUTME: Tests the offline checkpoint eval wrapper and the metadata-watching submitter.
# ABOUTME: Covers budget-position readback, W&B grouping/flattening, and exactly-once submission.

import json
import sys
from pathlib import Path
from unittest.mock import patch

from transformers import TrainerState

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import offline_checkpoint_eval as oce  # noqa: E402
import submit_offline_evals as soe  # noqa: E402


def _write_trainer_state(checkpoint_dir, total_minutes):
    state = TrainerState()
    state.stateful_callbacks = {
        "OffsetAwareWandbCallback": {
            "args": {"initial_global_step": 0},
            "attributes": {"total_seconds": total_minutes * 60.0},
        }
    }
    state.save_to_json(str(checkpoint_dir / "trainer_state.json"))


def test_checkpoint_total_minutes_reads_the_saved_clock(tmp_path):
    _write_trainer_state(tmp_path, total_minutes=7680.0)
    assert oce.checkpoint_total_minutes(str(tmp_path)) == 7680.0


def test_total_minutes_argument_wins_over_the_saved_clock(tmp_path):
    """RL marks exported by verl carry no trainer_state.json; the row's value is passed in."""
    args = oce.parse_args([
        "--checkpoint", str(tmp_path), "--model-family", "qwen3-8B",
        "--wandb-project", "longcot", "--total-minutes", "11520",
    ])
    assert oce.resolve_total_minutes(args) == 11520.0


def test_total_minutes_falls_back_to_the_saved_clock(tmp_path):
    _write_trainer_state(tmp_path, total_minutes=7680.0)
    args = oce.parse_args([
        "--checkpoint", str(tmp_path), "--model-family", "qwen3-8B",
        "--wandb-project", "longcot",
    ])
    assert oce.resolve_total_minutes(args) == 7680.0


def _write_tokenizer_config(checkpoint_dir, chat_template):
    (checkpoint_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": chat_template}))


def test_template_auto_follows_the_checkpoints_saved_template(tmp_path):
    from tuning.utils.utils import SIMPLE_TEMPLATE

    simple = tmp_path / "simple"
    simple.mkdir()
    _write_tokenizer_config(simple, SIMPLE_TEMPLATE)
    family = tmp_path / "family"
    family.mkdir()
    _write_tokenizer_config(family, "{{ bos_token }}<|im_start|>{{ messages }}")

    assert oce.resolve_template(str(simple), "auto") == "simple"
    assert oce.resolve_template(str(family), "auto") == "repo"
    assert oce.resolve_template(str(family), "native") == "native"


def test_template_auto_refuses_a_checkpoint_without_a_template(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        oce.resolve_template(str(tmp_path), "auto")


def test_wandb_group_is_the_run_id_suffix():
    path = "/models/qwen3-8B_budget-7680m_sft-123456_ab12cd34"
    assert oce.wandb_group_from_checkpoint(path) == "ab12cd34"


def test_flatten_report_prefixes_benchmark_and_metric():
    report = {"benchmarks": {"aime25": {"pass_at_1": 0.4, "maj_at_32": 0.6}}}
    flat = oce.flatten_report(report)
    assert flat == {"eval/aime25/pass_at_1": 0.4, "eval/aime25/maj_at_32": 0.6}


def test_calibration_argv_round_trips_through_its_parser(tmp_path):
    import external_eval_calibration as cal

    args = oce.parse_args([
        "--checkpoint", str(tmp_path), "--model-family", "qwen3-8B",
        "--wandb-project", "longcot", "--tensor-parallel-size", "2",
        "--template", "repo",
    ])
    calib = cal.parse_args(oce.build_calibration_argv(args, template="repo"))
    assert calib.model == str(tmp_path)
    assert calib.template == "repo"
    assert calib.max_tokens == 32768
    assert calib.max_model_len == 36864
    assert calib.tensor_parallel_size == 2
    assert calib.n_samples == 1
    assert calib.amc_n_samples == 8
    assert calib.aime_n_samples == 16
    assert calib.save_generations is True
    assert calib.benchmarks == oce.DEFAULT_BENCHMARKS


def test_default_suite_leads_with_the_hard_math_sets():
    """AIME26 waits on a contamination check of the SFT corpus; OlympiadBench is
    the low-variance hard set; MATH-500 and GSM8K trail as saturating references."""
    assert oce.DEFAULT_BENCHMARKS == (
        "olympiadbench,amc,aime24,aime25,hmmt_feb25,gsm8k,math500")


def test_only_the_small_competition_sets_are_sample_averaged():
    """AIME/HMMT are 30 problems and AMC 83, so their pass@1 needs averaging over
    samples; OlympiadBench, MATH-500 and GSM8K are large enough to read at n=1."""
    args = oce.parse_args([
        "--checkpoint", "/ckpt", "--model-family", "qwen3-8B",
        "--wandb-project", "longcot",
    ])
    assert args.n_samples == 1
    assert args.amc_n_samples == 8
    assert args.aime_n_samples == 16
    assert max(args.k_values) <= args.aime_n_samples


def _metadata_file(tmp_path, rows):
    path = tmp_path / "marks.json"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def _watch_args(tmp_path, metadata_file):
    return soe.parse_args([
        "--metadata-files", metadata_file,
        "--model-family", "qwen3-8B", "--wandb-project", "longcot",
    ])


def test_pending_rows_skip_submitted_and_missing_checkpoints(tmp_path):
    real = tmp_path / "ckpt_a"
    real.mkdir()
    metadata_file = _metadata_file(tmp_path, [
        {"checkpoint_path": str(real)},
        {"checkpoint_path": str(real), "eval_submitted": True},
        {"checkpoint_path": str(tmp_path / "missing")},
    ])
    rows = soe.pending_rows(metadata_file)
    assert [r.get("eval_submitted") for r in rows] == [None]


def test_submit_marks_the_row_and_calls_sbatch_once(tmp_path):
    real = tmp_path / "ckpt_a"
    real.mkdir()
    metadata_file = _metadata_file(
        tmp_path, [{"checkpoint_path": str(real), "sft_wandb_run_id": "ab12cd34",
                    "total_minutes": 7680.0}])
    args = _watch_args(tmp_path, metadata_file)

    with patch.object(soe.subprocess, "run") as run:
        run.return_value.stdout = "Submitted batch job 1\n"
        submitted = soe.scan_once(args)

    assert submitted == 1
    command = run.call_args.args[0]
    assert command[0] == "sbatch"
    assert "--wandb-group" in command and "ab12cd34" in command
    assert command[command.index("--total-minutes") + 1] == "7680.0"
    rows = [json.loads(l) for l in open(metadata_file)]
    assert rows[0]["eval_submitted"] is True

    with patch.object(soe.subprocess, "run") as run2:
        assert soe.scan_once(args) == 0
    run2.assert_not_called()


def test_default_allocation_is_one_h100_for_twelve_hours(tmp_path):
    """One GPU matches the eval's tensor_parallel_size of 1, and 12h fits the
    b2 partition tier."""
    real = tmp_path / "ckpt_a"
    real.mkdir()
    metadata_file = _metadata_file(tmp_path, [{"checkpoint_path": str(real)}])
    args = _watch_args(tmp_path, metadata_file)

    with patch.object(soe.subprocess, "run") as run:
        run.return_value.stdout = "Submitted batch job 1\n"
        soe.scan_once(args)

    command = run.call_args.args[0]
    assert "--gres=gpu:h100:1" in command
    assert "--time=12:00:00" in command


def test_sbatch_script_defaults_match_the_watcher():
    """A hand-submitted eval must get the same allocation as a watched one."""
    script = open(soe.OFFLINE_EVAL_SBATCH).read()
    assert "#SBATCH --gres=gpu:h100:1" in script
    assert "#SBATCH --time=12:00:00" in script


def test_watcher_partition_flag_reaches_sbatch(tmp_path):
    real = tmp_path / "ckpt_a"
    real.mkdir()
    metadata_file = _metadata_file(tmp_path, [{"checkpoint_path": str(real)}])
    args = soe.parse_args([
        "--metadata-files", metadata_file, "--model-family", "qwen3-8B",
        "--wandb-project", "longcot", "--partition", "gpubase_l40s_b1",
    ])
    with patch.object(soe.subprocess, "run") as run:
        run.return_value.stdout = "Submitted batch job 1\n"
        soe.scan_once(args)
    command = run.call_args.args[0]
    assert "--partition=gpubase_l40s_b1" in command
    assert command.index("--partition=gpubase_l40s_b1") < command.index(args.sbatch_script)


def test_decode_temperature_reaches_the_sampler_and_names_the_run(tmp_path):
    """RL policies are trained at temperature 1.0; scoring them at the suite's
    0.5 as well needs the temperature to pass through and the two runs to be
    told apart by name."""
    import external_eval_calibration as cal

    default = oce.parse_args([
        "--checkpoint", str(tmp_path / "ckpt"), "--model-family", "llama3-8B",
        "--wandb-project", "longcot",
    ])
    hot = oce.parse_args([
        "--checkpoint", str(tmp_path / "ckpt"), "--model-family", "llama3-8B",
        "--wandb-project", "longcot", "--temperature", "1.0",
    ])
    assert cal.parse_args(oce.build_calibration_argv(default, template="repo")).temperature == 0.5
    assert cal.parse_args(oce.build_calibration_argv(hot, template="repo")).temperature == 1.0
    assert oce.eval_run_name(default) == "eval_ckpt"
    assert oce.eval_run_name(hot) == "eval_ckpt_T1"


def _fake_wandb(init, run_state, run_config=None):
    """A wandb stand-in whose public API reports the named training run in run_state."""
    module = type(sys)("wandb")
    module.init = init

    class Api:
        default_entity = "team"

        def run(self, path):
            Api.looked_up = path
            return type("Run", (), {"state": run_state, "config": run_config or {}})()

    module.Api = Api
    return module


def test_eval_logs_into_the_training_run_when_one_is_named(tmp_path):
    """One run per eval buries the project; naming the training run folds the
    point onto that run's own budget axis instead."""
    args = oce.parse_args([
        "--checkpoint", str(tmp_path / "ckpt"), "--model-family", "llama3-8B",
        "--wandb-project", "longcot", "--wandb-run-id", "l8bv216kf3",
        "--wandb-group", "l8bv216kf3",
    ])
    seen = {}

    class FakeRun:
        def define_metric(self, *a, **k): seen.setdefault("metrics", []).append((a, k))
        def log(self, row): seen["row"] = row
        def finish(self): seen["finished"] = True

    def fake_init(**kwargs):
        seen["init"] = kwargs
        return FakeRun()

    with patch.dict(sys.modules, {"wandb": _fake_wandb(fake_init, run_state="failed")}):
        oce.log_to_wandb(args, {"benchmarks": {"math500": {"pass_at_1": 0.5}}}, total_minutes=3846.1)

    assert seen["init"]["id"] == "l8bv216kf3"
    assert seen["init"]["resume"] == "allow"
    assert "name" not in seen["init"]
    assert seen["row"]["train/total_minutes"] == 3846.1
    assert seen["row"]["eval/math500/pass_at_1"] == 0.5
    assert seen["finished"] is True


def test_eval_leaves_the_training_runs_own_metadata_alone(tmp_path):
    """Resuming with job_type/tags/group/config rewrites the training run: wandb
    replaces its tags and merges the eval's temperature into its config."""
    args = oce.parse_args([
        "--checkpoint", str(tmp_path / "ckpt"), "--model-family", "llama3-8B",
        "--wandb-project", "longcot", "--wandb-run-id", "tfusjukd",
        "--wandb-group", "l8bv216kf3", "--temperature", "0.5",
    ])
    seen = {}

    class FakeRun:
        def define_metric(self, *a, **k): pass
        def log(self, row): pass
        def finish(self): pass

    def fake_init(**kwargs):
        seen["init"] = kwargs
        return FakeRun()

    with patch.dict(sys.modules, {"wandb": _fake_wandb(fake_init, run_state="finished")}):
        oce.log_to_wandb(args, {"benchmarks": {"math500": {"pass_at_1": 0.5}}}, total_minutes=3914.3)

    assert seen["init"]["id"] == "tfusjukd"
    for key in ("job_type", "tags", "group", "config"):
        assert key not in seen["init"], key


def test_a_standalone_eval_run_carries_its_own_metadata(tmp_path):
    args = oce.parse_args([
        "--checkpoint", str(tmp_path / "ckpt"), "--model-family", "llama3-8B",
        "--wandb-project", "longcot", "--wandb-group", "l8bv216kf3",
    ])
    seen = {}

    class FakeRun:
        def define_metric(self, *a, **k): pass
        def log(self, row): pass
        def finish(self): pass

    def fake_init(**kwargs):
        seen["init"] = kwargs
        return FakeRun()

    with patch.dict(sys.modules, {"wandb": _fake_wandb(fake_init, run_state="finished")}):
        oce.log_to_wandb(args, {"benchmarks": {"math500": {"pass_at_1": 0.5}}}, total_minutes=100.0)

    assert seen["init"]["job_type"] == "offline-eval"
    assert seen["init"]["tags"] == ["offline-eval"]
    assert seen["init"]["group"] == "l8bv216kf3"
    assert seen["init"]["config"]["temperature"] == args.temperature


def test_eval_still_makes_its_own_run_when_no_training_run_is_named(tmp_path):
    args = oce.parse_args([
        "--checkpoint", str(tmp_path / "ckpt"), "--model-family", "llama3-8B",
        "--wandb-project", "longcot",
    ])
    seen = {}

    class FakeRun:
        def define_metric(self, *a, **k): pass
        def log(self, row): pass
        def finish(self): pass

    def fake_init(**kwargs):
        seen["init"] = kwargs
        return FakeRun()

    with patch.dict(sys.modules, {"wandb": type(sys)("wandb")}):
        sys.modules["wandb"].init = fake_init
        oce.log_to_wandb(args, {"benchmarks": {"math500": {"pass_at_1": 0.5}}}, total_minutes=1.0)

    assert seen["init"]["name"] == "eval_ckpt"
    assert "id" not in seen["init"]


def test_hot_decode_points_are_namespaced_so_both_temperatures_plot(tmp_path):
    """Merged onto one run, T=0.5 and T=1.0 readings must not overwrite each other."""
    hot = oce.parse_args([
        "--checkpoint", str(tmp_path / "ckpt"), "--model-family", "llama3-8B",
        "--wandb-project", "longcot", "--wandb-run-id", "r1", "--temperature", "1.0",
    ])
    assert oce.metric_prefix(hot) == "evalT1"
    cool = oce.parse_args([
        "--checkpoint", str(tmp_path / "ckpt"), "--model-family", "llama3-8B",
        "--wandb-project", "longcot", "--wandb-run-id", "r1",
    ])
    assert oce.metric_prefix(cool) == "eval"


def test_submitter_points_each_eval_at_the_run_that_trained_the_checkpoint(tmp_path):
    """SFT marks carry wandb_run_id, RL banks also carry rl_wandb_run_id; the eval
    joins whichever run actually produced those weights."""
    metadata = tmp_path / "marks.json"
    metadata.write_text("")
    args = soe.parse_args([
        "--metadata-files", str(metadata), "--model-family", "llama3-8B",
        "--wandb-project", "longcot",
    ])
    captured = []

    class Result:
        stdout = "Submitted batch job 1\n"

    def fake_run(command, **kwargs):
        captured.append(command)
        return Result()

    mark = {"checkpoint_path": str(tmp_path / "m"), "wandb_run_id": "sftrun",
            "sft_wandb_run_id": "sftrun", "total_minutes": 240.0}
    bank = {"checkpoint_path": str(tmp_path / "b"), "wandb_run_id": "rlrun",
            "rl_wandb_run_id": "rlrun", "sft_wandb_run_id": "sftrun", "total_minutes": 960.0}
    with patch.object(soe.subprocess, "run", side_effect=fake_run), \
         patch.object(soe, "mark_eval_submitted"):
        soe.submit_eval(str(metadata), mark, args)
        soe.submit_eval(str(metadata), bank, args)

    assert captured[0][captured[0].index("--wandb-run-id") + 1] == "sftrun"
    assert captured[1][captured[1].index("--wandb-run-id") + 1] == "rlrun"


def test_hot_decode_reports_do_not_overwrite_the_suite_report(tmp_path):
    """Both temperatures score the same checkpoint dir; the T=1.0 report and its
    generations must land beside the T=0.5 ones, not on top of them."""
    base = ["--checkpoint", str(tmp_path), "--model-family", "llama3-8B", "--wandb-project", "p"]
    assert oce.parse_args(base).out == str(tmp_path / "offline_eval.json")
    assert oce.parse_args(base + ["--temperature", "1.0"]).out == str(tmp_path / "offline_eval_T1.json")


def test_seed_sweep_draws_seeded_single_sample_passes(tmp_path):
    """One n>1 vLLM request lengthens every sample; consecutive-seed n=1 passes
    reproduce the n=1 protocol, so multi-sample MATH-500 goes through the sweep."""
    import external_eval_calibration as cal

    base = ["--checkpoint", str(tmp_path), "--model-family", "llama3-8B", "--wandb-project", "p"]
    plain = cal.parse_args(oce.build_calibration_argv(oce.parse_args(base), template="repo"))
    swept = cal.parse_args(oce.build_calibration_argv(
        oce.parse_args(base + ["--n-samples", "4", "--seed-sweep"]), template="repo"))
    assert plain.seed_sweep is False
    assert swept.seed_sweep is True
    assert swept.n_samples == 4


def test_eval_makes_its_own_run_while_the_training_run_is_still_writing(tmp_path):
    """An SFT mark or an intermediate RL bank is scored while its training run is
    live; resuming that run from a second process would interleave two writers."""
    args = oce.parse_args([
        "--checkpoint", str(tmp_path / "ckpt"), "--model-family", "llama3-8B",
        "--wandb-project", "longcot", "--wandb-run-id", "l8bv216kf3",
    ])
    seen = {}

    class FakeRun:
        def define_metric(self, *a, **k): pass
        def log(self, row): seen["row"] = row
        def finish(self): pass

    def fake_init(**kwargs):
        seen["init"] = kwargs
        return FakeRun()

    fake = _fake_wandb(fake_init, run_state="running")
    with patch.dict(sys.modules, {"wandb": fake}):
        oce.log_to_wandb(args, {"benchmarks": {"math500": {"pass_at_1": 0.5}}}, total_minutes=1.0)

    assert fake.Api.looked_up == "team/longcot/l8bv216kf3"
    assert seen["init"]["name"] == "eval_ckpt"
    assert "id" not in seen["init"]
    assert seen["row"]["eval/math500/pass_at_1"] == 0.5


def test_training_run_can_declare_the_namespace_its_eval_points_go_under(tmp_path):
    """A run whose eval/ keys are unusable (l8bv216kf3 carries misplaced points
    there) names another namespace in its config; later evals follow it."""
    args = oce.parse_args([
        "--checkpoint", str(tmp_path / "ckpt"), "--model-family", "llama3-8B",
        "--wandb-project", "longcot", "--wandb-run-id", "l8bv216kf3", "--temperature", "1.0",
    ])
    seen = {}

    class FakeRun:
        def define_metric(self, *a, **k): seen.setdefault("metrics", []).append(a)
        def log(self, row): seen["row"] = row
        def finish(self): pass

    def fake_init(**kwargs):
        seen["init"] = kwargs
        return FakeRun()

    fake = _fake_wandb(fake_init, run_state="crashed", run_config={"eval_namespace": "mark_eval"})
    with patch.dict(sys.modules, {"wandb": fake}):
        oce.log_to_wandb(args, {"benchmarks": {"math500": {"pass_at_1": 0.7}}}, total_minutes=11527.5)

    assert seen["init"]["id"] == "l8bv216kf3"
    assert seen["row"]["mark_evalT1/math500/pass_at_1"] == 0.7
    assert ("mark_evalT1/*",) in seen["metrics"]


def _write_tokenizer(checkpoint_dir):
    """A whitespace word-level tokenizer.json, so response lengths are word counts."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    words = ["<unk>", "the", "answer", "is", "4", "5", "Problem"]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(checkpoint_dir / "tokenizer.json"))


def _write_eval_outputs(checkpoint_dir, out_name="offline_eval_T1.json"):
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    _write_tokenizer(checkpoint_dir)
    report = checkpoint_dir / out_name
    report.write_text(json.dumps({"benchmarks": {"math500": {"pass_at_1": 0.5}}}))
    stem = out_name[:-len(".json")]
    (checkpoint_dir / f"{stem}.math500.generations.jsonl").write_text(
        json.dumps({"prompt": "Problem 2+2", "responses": ["the answer is 4", "the answer is 5 5 5"],
                    "per_response_correct": [True, False]}) + "\n")
    return report


def test_sample_rows_record_each_responses_length_and_whether_it_hit_the_cap(tmp_path):
    report = _write_eval_outputs(tmp_path)
    from tokenizers import Tokenizer
    rows = oce.sample_rows(str(tmp_path / "offline_eval_T1.math500.generations.jsonl"),
                           Tokenizer.from_file(str(tmp_path / "tokenizer.json")), cap=5)
    assert report.exists()
    assert rows == [[0, 0, True, 4, False, "Problem 2+2"], [0, 1, False, 6, True, "Problem 2+2"]]


def test_eval_outputs_travel_with_the_scores_as_one_artifact(tmp_path):
    """The generations behind a score are what you open when a point looks wrong;
    they go up next to the report, with a per-sample table wandb can filter."""
    import wandb
    checkpoint = tmp_path / "llama3-8B_rl-7737m_step-111_abc"
    _write_eval_outputs(checkpoint)
    args = oce.parse_args([
        "--checkpoint", str(checkpoint), "--model-family", "llama3-8B",
        "--wandb-project", "longcot", "--temperature", "1.0",
    ])
    artifact = oce.eval_outputs_artifact(wandb, args, "evalT1", total_minutes=7737.9)
    assert artifact.type == "eval-outputs"
    assert artifact.name.startswith("evals-llama3-8B_rl-7737m_step-111_abc-evalT1")
    assert artifact.metadata["total_minutes"] == 7737.9
    assert set(artifact.manifest.entries) == {
        "reports/offline_eval_T1.json",
        "generations/offline_eval_T1.math500.generations.jsonl",
        "samples_math500.table.json",
    }


def test_eval_outputs_of_a_checkpoint_on_another_cluster_take_the_tokenizer_from_elsewhere(tmp_path):
    """Reports copied home from the cluster that holds the checkpoint still go up under that
    checkpoint's name; the tokenizer that measures response lengths comes from a local copy."""
    import wandb
    copied = tmp_path / "reports" / "llama3-8B_rl-7737m_step-111_abc"
    _write_eval_outputs(copied)
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    (copied / "tokenizer.json").rename(tokenizer_dir / "tokenizer.json")
    args = oce.parse_args([
        "--checkpoint", "/elsewhere/llama3-8B_rl-7737m_step-111_abc", "--out", str(copied / "offline_eval_T1.json"),
        "--model-family", "llama3-8B", "--wandb-project", "longcot", "--temperature", "1.0",
    ])
    artifact = oce.eval_outputs_artifact(wandb, args, "evalT1", total_minutes=7737.9,
                                         tokenizer_dir=str(tokenizer_dir))
    assert artifact.name.startswith("evals-llama3-8B_rl-7737m_step-111_abc-evalT1")
    assert artifact.metadata["checkpoint"] == "/elsewhere/llama3-8B_rl-7737m_step-111_abc"
    assert "samples_math500.table.json" in artifact.manifest.entries


def test_eval_without_a_report_on_disk_uploads_nothing(tmp_path):
    import wandb
    args = oce.parse_args([
        "--checkpoint", str(tmp_path / "ckpt"), "--model-family", "llama3-8B", "--wandb-project", "p",
    ])
    assert oce.eval_outputs_artifact(wandb, args, "eval", total_minutes=1.0) is None


def test_eval_logs_its_outputs_artifact_onto_the_run_it_scores_into(tmp_path):
    import wandb
    checkpoint = tmp_path / "ckpt"
    _write_eval_outputs(checkpoint, out_name="offline_eval.json")
    args = oce.parse_args([
        "--checkpoint", str(checkpoint), "--model-family", "llama3-8B",
        "--wandb-project", "longcot", "--wandb-run-id", "r1",
    ])
    seen = {}

    class FakeRun:
        def define_metric(self, *a, **k): pass
        def log(self, row): pass
        def log_artifact(self, artifact): seen["artifact"] = artifact
        def finish(self): seen["finished_after"] = "artifact" in seen

    fake = _fake_wandb(lambda **kwargs: FakeRun(), run_state="finished")
    # Artifact and Table are real; their internals import more of wandb by name.
    fake.__getattr__ = lambda name: getattr(wandb, name)
    with patch.dict(sys.modules, {"wandb": fake}):
        oce.log_to_wandb(args, {"benchmarks": {"math500": {"pass_at_1": 0.5}}}, total_minutes=1.0)

    assert "reports/offline_eval.json" in seen["artifact"].manifest.entries
    assert seen["finished_after"] is True


def test_resume_reaches_the_calibration_run(tmp_path):
    args = oce.parse_args(["--checkpoint", str(tmp_path), "--model-family", "llama3-8B",
                           "--wandb-project", "longcot", "--resume"])
    assert "--resume" in oce.build_calibration_argv(args, "simple")
    plain = oce.parse_args(["--checkpoint", str(tmp_path), "--model-family", "llama3-8B",
                            "--wandb-project", "longcot"])
    assert "--resume" not in oce.build_calibration_argv(plain, "simple")


def test_finished_eval_removes_its_progress_file(tmp_path, monkeypatch):
    import external_eval_calibration as calibration
    out = tmp_path / "offline_eval_T1.json"
    progress = tmp_path / "offline_eval_T1.json.progress.json"
    progress.write_text("{}")
    monkeypatch.setattr(calibration, "run", lambda a: {"benchmarks": {"amc": {"pass_at_1": 0.5}}})
    oce.main(["--checkpoint", str(tmp_path), "--model-family", "llama3-8B", "--wandb-project", "longcot",
              "--template", "simple",
              "--total-minutes", "100", "--out", str(out), "--no-wandb", "--resume"])
    assert json.loads(out.read_text())["benchmarks"]["amc"]["pass_at_1"] == 0.5
    assert not progress.exists()


def test_legs_chain_resuming_evals_that_run_only_if_the_previous_leg_did_not_finish(tmp_path, capsys):
    real = tmp_path / "ckpt_a"
    real.mkdir()
    metadata_file = _metadata_file(tmp_path, [{"checkpoint_path": str(real), "total_minutes": 960.0}])
    args = soe.parse_args(["--metadata-files", metadata_file, "--model-family", "llama3-8B",
                           "--wandb-project", "longcot", "--time", "03:00:00", "--legs", "3"])
    with patch.object(soe.subprocess, "run") as run:
        run.side_effect = [type("R", (), {"stdout": f"{j}\n"})() for j in (101, 102, 103)]
        soe.scan_once(args)

    commands = [c.args[0] for c in run.call_args_list]
    assert len(commands) == 3
    assert all("--parsable" in c and "--resume" in c for c in commands)
    assert not any(a.startswith("--dependency") for a in commands[0])
    assert "--dependency=afternotok:101" in commands[1] and "--kill-on-invalid-dep=yes" in commands[1]
    # Leg 3 waits for legs 1 and 2 both to end unfinished. With only leg 2 named, a leg 1 that finishes gets leg 2
    # cancelled, a cancelled leg counts as not ok, and leg 3 reruns the whole suite.
    assert "--dependency=afternotok:101:102" in commands[2]
    assert "Submitted batch job 101 chain 101 102 103" in capsys.readouterr().out
    assert json.loads(open(metadata_file).readline())["eval_submitted"] is True
