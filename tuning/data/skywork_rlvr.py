# ABOUTME: Prompt-only Skywork-OR1-RL-Data math split for GRPO/RLVR training, kept to a
# ABOUTME: difficulty band and cleared of near-duplicates of our math evaluation benchmarks.

import json

from datasets import Dataset

from tuning.data.config import COMPMATH_STRING, SYSTEM_MESSAGE_OPENMATH
from tuning.data.hf_dataset import HFDataset
from tuning.data.near_duplicates import nearest_neighbours

HF_PATH = "Skywork/Skywork-OR1-RL-Data"
# Skywork labels every problem with the failures out of 16 samples for three
# R1-distilled models. The 1.5B distill is the closest in strength to our
# Llama-3.1-8B after long-CoT SFT, so its label is the one we band on.
DIFFICULTY_MODEL = "DeepSeek-R1-Distill-Qwen-1.5B"
# Keep problems that model still solves at least 4 times in 16; harder ones give
# GRPO all-zero groups for a weaker policy.
MAX_DIFFICULTY = 12
CONTAMINATION_THRESHOLD = 0.7
# A few hundred source rows carry a leftover translation instruction after the problem.
TRANSLATION_MARKER = "Translate the above text into English"


def remove_benchmark_near_duplicates(rows, benchmark_prompts, threshold=CONTAMINATION_THRESHOLD):
    """Drop rows whose rendered prompt is within `threshold` Jaccard of any benchmark prompt."""
    prompts = [row["prompt"][-1]["content"] for row in rows]
    nearest = nearest_neighbours(benchmark_prompts, prompts)
    kept = [row for row, (score, _) in zip(rows, nearest) if score < threshold]
    print(f"[skywork] decontamination: dropped {len(rows) - len(kept)} of {len(rows)} rows "
          f"at threshold {threshold}")
    return kept


def benchmark_prompts():
    """Rendered prompts of every math benchmark the ladder evaluates on."""
    from tuning.data import test_dataset

    getters = [
        test_dataset.get_math500_test_dataset,
        test_dataset.get_math_test_dataset,
        test_dataset.get_gsm8k_test_dataset,
        test_dataset.get_minervamath_test_dataset,
        test_dataset.get_amc_test_dataset,
        test_dataset.get_aime24_test_dataset,
        test_dataset.get_aime25_test_dataset,
        test_dataset.get_aime26_test_dataset,
        test_dataset.get_hmmt_feb25_test_dataset,
        test_dataset.get_olympiadbench_test_dataset,
    ]
    prompts = []
    for getter in getters:
        prompts.extend(getter()["prompt"])
    return prompts


def dataset_name(max_difficulty):
    """On-disk name; the band appears only when it differs from the default."""
    if max_difficulty == MAX_DIFFICULTY:
        return "rlvr-skywork"
    return f"rlvr-skywork-d{max_difficulty}"


class SkyworkRLVR(HFDataset):
    def __init__(self, max_difficulty=MAX_DIFFICULTY):
        super().__init__("skywork")
        self.max_difficulty = max_difficulty

    def _get_rows(self, dataset, max_difficulty=MAX_DIFFICULTY):
        seen = set()
        rows = []
        for row in dataset:
            if row["extra_info"]["model_difficulty"][DIFFICULTY_MODEL] > max_difficulty:
                continue
            problem = row["prompt"][-1]["content"]
            if TRANSLATION_MARKER in problem:
                continue
            answers = json.loads(row["reward_model"]["ground_truth"])
            if len(answers) != 1:
                continue
            formatted = COMPMATH_STRING.format(problem=problem)
            if formatted in seen:
                continue
            seen.add(formatted)
            rows.append({
                "prompt": [
                    {"role": "system", "content": SYSTEM_MESSAGE_OPENMATH},
                    {"role": "user", "content": formatted},
                ],
                "reference_answer": answers[0],
            })
        return rows

    def format_dataset(self):
        rows = remove_benchmark_near_duplicates(
            self._get_rows(self._dataset, self.max_difficulty), benchmark_prompts()
        )
        formatted_dataset = Dataset.from_list(rows).train_test_split(
            test_size=min(100, len(rows) - 1), shuffle=False
        )
        print(f"Skywork-OR1 RLVR Dataset - {formatted_dataset}")
        print(f"Example row - {formatted_dataset['train'][0]}")
        self._dataset = formatted_dataset


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build the Skywork-OR1 RLVR dataset.")
    parser.add_argument("--max-difficulty", type=int, default=MAX_DIFFICULTY,
                        help=f"Keep rows the {DIFFICULTY_MODEL} distill failed at most this "
                             "many times out of 16")
    cli = parser.parse_args()
    name = dataset_name(cli.max_difficulty)
    skywork = SkyworkRLVR(max_difficulty=cli.max_difficulty)
    skywork.load_from_huggingface(HF_PATH, split="math")
    skywork.format_dataset()
    skywork.clear_old_datasets(prefix=name)
    skywork.save_dataset_to_disk(save_name=name)
