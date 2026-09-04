# ABOUTME: Builds the instruction-following budget grid with per-seed and per-prompt error bars.
# ABOUTME: Rescores each seeded pass separately, so the spread comes from the saved generations.

"""Report the [1]if-g12b budget grid on IFEval and IFBench with error bars.

Each cell was evaluated as several single-sample passes on consecutive seeds
(see scripts/submit_if_grid_eval.py). Scoring one pass at a time recovers a
score per seed, which gives two different error bars:

  se_seed    spread across seeds -- how well the run reproduces itself
  se_prompt  standard error over the benchmark's prompts -- the usual "+-"

The generations on disk carry `per_response_instructions` from the *cross*
scorer, because cross_score re-runs scoring with the strictness flipped, so
this rescores from the raw responses under each benchmark's primary scorer.
"""

import argparse
import json
import os

import numpy as np

from submit_if_grid_eval import CELLS, OUT_DIR, cell_name

# (strategy, strict, num_prompts) as the calibration run scored each benchmark.
BENCHMARKS = {"ifeval": ("IFEvalStrategy", False, 541),
              "ifbench": ("IFBenchStrategy", True, 300)}


def summarize(by_seed_prompt) -> dict:
    """Score and error bars from a [seed, prompt] matrix of per-prompt scores."""
    by_seed_prompt = np.asarray(by_seed_prompt, dtype=float)
    k, n_prompts = by_seed_prompt.shape
    seed_scores = by_seed_prompt.mean(axis=1)
    per_prompt = by_seed_prompt.mean(axis=0)
    return {
        "score": float(per_prompt.mean() * 100),
        "se_seed": (float(seed_scores.std(ddof=1) / np.sqrt(k) * 100) if k > 1 else None),
        "se_prompt": float(per_prompt.std(ddof=1) / np.sqrt(n_prompts) * 100),
        "k": int(k),
        "n_prompts": int(n_prompts),
        "seed_scores": [float(x * 100) for x in seed_scores],
        "per_prompt": per_prompt,
    }


def score_cell(cell: str, benchmark: str, tokenizer) -> dict | None:
    """Rescore one cell's saved generations, one seeded pass at a time."""
    path = f"{OUT_DIR}/{cell}.{benchmark}.generations.jsonl"
    if not os.path.exists(path):
        return None
    from tuning.training import eval_strategy as es

    name, strict, num_prompts = BENCHMARKS[benchmark]
    strategy_cls = getattr(es, name)
    rows = [json.loads(line) for line in open(path)]
    k = min(len(r["responses"]) for r in rows)

    by_seed_prompt = []
    for i in range(k):
        sliced = [{"prompt": r["prompt"], "responses": [r["responses"][i]]} for r in rows]
        strategy = strategy_cls(k_values=[1], n_samples=1, num_prompts=num_prompts,
                                strict=strict)
        strategy.score_responses(sliced, tokenizer)
        by_seed_prompt.append([np.mean(item["per_response_instructions"][0])
                               for item in sliced])
    return summarize(by_seed_prompt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", default=None,
                        help="Tokenizer for response lengths; defaults to any grid cell.")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    import tuning.config as tuning_config
    from transformers import AutoTokenizer

    tuning_config.set_chat_template("gemma3-12B", simple=False)
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer or next(iter(CELLS.values())), trust_remote_code=True)

    budgets = sorted({b for b, _ in CELLS})
    fractions = sorted({f for _, f in CELLS})
    table, missing = {}, []
    for budget in budgets:
        for fraction in fractions:
            cell = cell_name(budget, fraction)
            entry = {}
            for benchmark in BENCHMARKS:
                scored = score_cell(cell, benchmark, tokenizer)
                if scored is not None:
                    entry[benchmark] = scored
            if entry:
                table[cell] = entry
            else:
                missing.append(cell)

    for benchmark in BENCHMARKS:
        print(f"\n{benchmark.upper()}  (score +- prompt SE; k seeds)")
        header = "  ".join(f"{f'{f}%':>13}" for f in fractions)
        print(f"{'budget':>7}  {header}")
        for budget in budgets:
            cells = []
            for fraction in fractions:
                s = table.get(cell_name(budget, fraction), {}).get(benchmark)
                cells.append(f"{s['score']:>6.1f}+-{s['se_prompt']:<5.2f}" if s
                             else f"{'--':>13}")
            print(f"{f'{budget}h':>7}  " + "  ".join(cells))

    if missing:
        print(f"\nnot yet evaluated ({len(missing)}): {' '.join(missing)}")

    if args.json_out:
        serializable = {
            c: {b: {k: v for k, v in s.items() if k != "per_prompt"}
                for b, s in entry.items()}
            for c, entry in table.items()
        }
        with open(args.json_out, "w") as fh:
            json.dump(serializable, fh, indent=2)
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
