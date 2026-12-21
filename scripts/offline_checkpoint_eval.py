# ABOUTME: Evaluates one banked budget-mark checkpoint offline on the math suite at long
# ABOUTME: generation caps, logging scores to W&B grouped under the parent training run.

import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_BENCHMARKS = "olympiadbench,amc,aime24,aime25,hmmt_feb25,gsm8k,math500"
DEFAULT_TEMPERATURE = 0.5
TEMPLATES = ("auto", "simple", "repo", "native")


def checkpoint_total_minutes(checkpoint: str) -> float:
    """Budget position of the checkpoint, read from its saved trainer state."""
    from tuning.training.callback_utils import load_total_seconds_from_checkpoint
    return load_total_seconds_from_checkpoint(checkpoint, warn=False) / 60.0


def resolve_total_minutes(args) -> float:
    """The metadata row's value when the submitter passed it (verl's HF export
    saves no trainer state), else the clock saved inside the checkpoint."""
    if args.total_minutes is not None:
        return float(args.total_minutes)
    return checkpoint_total_minutes(args.checkpoint)


def resolve_template(checkpoint: str, template: str) -> str:
    """Map --template auto onto the template the checkpoint was trained with.

    The saved tokenizer carries the training template: ours ("simple") or the
    model family's ("repo", what --no-simple-template trains with).
    """
    if template != "auto":
        return template
    from tuning.utils.utils import on_disk_template_is_simple
    is_simple = on_disk_template_is_simple(checkpoint)
    if is_simple is None:
        raise ValueError(
            f"{checkpoint} saves no chat_template; pass --template explicitly")
    return "simple" if is_simple else "repo"


def wandb_group_from_checkpoint(checkpoint: str) -> str:
    """The parent run id save_sweetspot_checkpoint suffixes onto the dir name."""
    name = os.path.basename(os.path.normpath(checkpoint))
    return name.rsplit("_", 1)[-1] if "_" in name else ""


def flatten_report(report: dict) -> dict:
    """One flat eval/<benchmark>/<metric> mapping for a single W&B log call."""
    return {
        f"eval/{benchmark}/{metric}": value
        for benchmark, scores in report["benchmarks"].items()
        for metric, value in scores.items()
    }


def build_calibration_argv(args, template: str) -> list[str]:
    """Arguments for external_eval_calibration.run, which owns the vLLM loop."""
    argv = [
        "--model", args.checkpoint,
        "--model-family", args.model_family,
        "--benchmarks", args.benchmarks,
        "--template", template,
        "--prompt-style", "ours",
        "--max-tokens", str(args.max_tokens),
        "--max-model-len", str(args.max_model_len),
        "--tensor-parallel-size", str(args.tensor_parallel_size),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--temperature", str(args.temperature),
        "--n-samples", str(args.n_samples),
        "--amc-n-samples", str(args.amc_n_samples),
        "--aime-n-samples", str(args.aime_n_samples),
        "--k-values", *[str(k) for k in args.k_values],
        "--out", args.out,
    ]
    if args.num_prompts is not None:
        argv += ["--num-prompts", str(args.num_prompts)]
    if args.seed_sweep:
        argv.append("--seed-sweep")
    if args.save_generations:
        argv.append("--save-generations")
    if args.resume:
        argv.append("--resume")
    return argv


def eval_run_name(args) -> str:
    """eval_<checkpoint>, with the decode temperature appended when it is not the suite's."""
    name = f"eval_{os.path.basename(os.path.normpath(args.checkpoint))}"
    if args.temperature != DEFAULT_TEMPERATURE:
        name += f"_T{args.temperature:g}"
    return name


def metric_prefix(args, namespace: str = "eval") -> str:
    """Namespace for the scores, so both decode temperatures coexist on one run."""
    return namespace if args.temperature == DEFAULT_TEMPERATURE else f"{namespace}T1"


def training_run(wandb, project: str, run_id: str):
    """The training run as the public API sees it, or None when it cannot be read."""
    try:
        api = wandb.Api()
        return api.run(f"{api.default_entity}/{project}/{run_id}")
    except Exception as exc:  # noqa: BLE001 - any lookup failure means "don't touch it"
        print(f"[offline-eval] could not read run {run_id} ({exc!r}); "
              "logging to a separate eval run")
        return None


def training_run_is_live(run) -> bool:
    """True while another process may still be writing the run, or when its state
    cannot be read; resuming a live run from here would interleave two writers."""
    return run is None or run.state == "running"


def sample_rows(generations_path: str, tokenizer, cap: int) -> list[list]:
    """One row per sampled response: problem index, sample index, graded correct,
    response tokens, whether it hit the generation cap, and the prompt's head."""
    rows = []
    with open(generations_path) as fh:
        for problem, line in enumerate(fh):
            item = json.loads(line)
            responses = item["responses"]
            lengths = [len(e.ids) for e in tokenizer.encode_batch(responses)] if responses else []
            for sample, (length, correct) in enumerate(zip(lengths, item["per_response_correct"])):
                rows.append([problem, sample, bool(correct), length, length >= cap, item["prompt"][:160]])
    return rows


def eval_outputs_artifact(wandb, args, prefix: str, total_minutes: float, tokenizer_dir: str | None = None):
    """The report, every benchmark's generations and a per-sample table as one
    artifact, or None when there is no report on disk to go with the scores.
    tokenizer_dir holds the tokenizer.json that measures response lengths, when the
    checkpoint itself is not on this machine."""
    if not os.path.exists(args.out):
        return None
    from tokenizers import Tokenizer

    checkpoint = re.sub(r"[^A-Za-z0-9_.-]", "-", os.path.basename(os.path.normpath(args.checkpoint)))
    artifact = wandb.Artifact(
        f"evals-{checkpoint[:100]}-{prefix}", type="eval-outputs",
        metadata={"checkpoint": args.checkpoint, "total_minutes": total_minutes,
                  "prefix": prefix, "temperature": args.temperature},
    )
    artifact.add_file(args.out, name=f"reports/{os.path.basename(args.out)}")
    tokenizer = Tokenizer.from_file(os.path.join(tokenizer_dir or args.checkpoint, "tokenizer.json"))
    columns = ["problem", "sample", "correct", "response_tokens", "hit_cap", "prompt_head"]
    for path in sorted(glob.glob(f"{os.path.splitext(args.out)[0]}.*.generations.jsonl")):
        benchmark = os.path.basename(path).split(".")[-3]
        artifact.add_file(path, name=f"generations/{os.path.basename(path)}")
        rows = sample_rows(path, tokenizer, cap=args.max_tokens)
        artifact.add(wandb.Table(columns=columns, data=rows), f"samples_{benchmark}")
    return artifact


def log_to_wandb(args, report: dict, total_minutes: float) -> None:
    import wandb

    settings = dict(project=args.wandb_project)
    target = training_run(wandb, args.wandb_project, args.wandb_run_id) if args.wandb_run_id else None
    # A run can name the namespace its eval points go under (config key eval_namespace).
    namespace = (target.config.get("eval_namespace") if target is not None else None) or "eval"
    if args.wandb_run_id and not training_run_is_live(target):
        # One point on the training run's own curve; a run per eval buries the project.
        # Only the id: wandb would replace the run's tags and merge this eval's settings
        # (temperature, total_minutes) into the training run's config.
        settings.update(id=args.wandb_run_id, resume="allow")
    else:
        settings.update(
            name=eval_run_name(args),
            group=args.wandb_group,
            job_type="offline-eval",
            tags=["offline-eval"],
            config={
                "checkpoint_path": args.checkpoint,
                "sft_wandb_run_id": args.wandb_group,
                "total_minutes": total_minutes,
                "model_family": args.model_family,
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
                "benchmarks": args.benchmarks,
            },
        )
    run = wandb.init(**settings)
    prefix = metric_prefix(args, namespace)
    # Late logging at the parent's budget position: eval curves share the
    # training runs' x-axis instead of this run's own step counter.
    run.define_metric("train/total_minutes")
    run.define_metric(f"{prefix}/*", step_metric="train/total_minutes")
    scores = {f"{prefix}/{k[len('eval/'):]}": v for k, v in flatten_report(report).items()}
    run.log({**scores, "train/total_minutes": total_minutes})
    artifact = eval_outputs_artifact(wandb, args, prefix, total_minutes)
    if artifact is not None:
        run.log_artifact(artifact)
    run.finish()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Offline eval of one banked checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="HF-format checkpoint dir")
    parser.add_argument("--model-family", required=True, help="e.g. qwen3-8B")
    parser.add_argument("--wandb-project", required=True)
    parser.add_argument("--wandb-run-id", default=None,
                        help="Log onto this existing training run instead of creating "
                             "one run per eval; points land on its train/total_minutes axis")
    parser.add_argument("--wandb-group", default=None,
                        help="Parent training run id; default parsed from the checkpoint name")
    parser.add_argument("--benchmarks", default=DEFAULT_BENCHMARKS)
    parser.add_argument("--template", default="auto", choices=TEMPLATES,
                        help="Chat template for prompts; auto reads the checkpoint's saved one")
    parser.add_argument("--total-minutes", type=float, default=None,
                        help="Budget position to log at; default reads the checkpoint's "
                             "trainer state (absent on verl-exported RL marks)")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE,
                        help="Decode temperature; the suite scores at 0.5, RL trains at 1.0")
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--max-model-len", type=int, default=36864)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--n-samples", type=int, default=1,
                        help="Samples per problem on the large sets (OlympiadBench, "
                             "MATH-500, GSM8K), which read cleanly without averaging.")
    parser.add_argument("--amc-n-samples", type=int, default=8)
    parser.add_argument("--aime-n-samples", type=int, default=16,
                        help="Samples for the 30-problem sets (AIME 24/25/26, HMMT).")
    parser.add_argument("--k-values", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--seed-sweep", action="store_true",
                        help="Draw each benchmark's samples as consecutive-seed n=1 passes; "
                             "one n>1 request lengthens every sample")
    parser.add_argument("--num-prompts", type=int, default=None)
    parser.add_argument("--save-generations", action=argparse.BooleanOptionalAction,
                        default=True, help="Keep generations.jsonl beside the report for regrading")
    parser.add_argument("--out", default=None,
                        help="Report path; default <checkpoint>/offline_eval.json, "
                             "offline_eval_T<temperature>.json off the suite's temperature")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Continue a suite an earlier leg of a time-limited chain started.")
    args = parser.parse_args(argv)
    if args.out is None:
        report = "offline_eval.json"
        if args.temperature != DEFAULT_TEMPERATURE:
            report = f"offline_eval_T{args.temperature:g}.json"
        args.out = os.path.join(args.checkpoint, report)
    if args.wandb_group is None:
        args.wandb_group = wandb_group_from_checkpoint(args.checkpoint)
    return args


def main(argv=None):
    args = parse_args(argv)
    import external_eval_calibration as calibration

    total_minutes = resolve_total_minutes(args)
    template = resolve_template(args.checkpoint, args.template)
    print(f"[offline-eval] checkpoint={args.checkpoint} total_minutes={total_minutes:.1f} "
          f"template={template} group={args.wandb_group}")
    report = calibration.run(calibration.parse_args(build_calibration_argv(args, template)))
    report["total_minutes"] = total_minutes
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2)
    if not args.no_wandb:
        log_to_wandb(args, report, total_minutes)
    # Only now is the suite safely recorded; until here a later leg may still need the progress.
    progress = calibration.progress_path(args.out)
    if os.path.exists(progress):
        os.remove(progress)
    return report


if __name__ == "__main__":
    main()
