# ABOUTME: Tests Skywork-OR1 RLVR row formatting: difficulty band, answer unwrapping,
# ABOUTME: prompt rendering, dedupe, junk-row removal and benchmark decontamination.

from tuning.data.config import COMPMATH_STRING, SYSTEM_MESSAGE_OPENMATH
from tuning.data.skywork_rlvr import (
    DIFFICULTY_MODEL,
    SkyworkRLVR,
    remove_benchmark_near_duplicates,
)


def _row(problem, answers='["4"]', difficulty=3):
    return {
        "data_source": "train-math-numinamath1.5_olympiads",
        "prompt": [{"role": "user", "content": problem}],
        "ability": "math",
        "reward_model": {"ground_truth": answers, "style": "rule"},
        "extra_info": {
            "index": 0,
            "model_difficulty": {
                DIFFICULTY_MODEL: difficulty,
                "DeepSeek-R1-Distill-Qwen-7B": 0,
                "DeepSeek-R1-Distill-Qwen-32B": 0,
            },
        },
    }


def test_rows_render_the_openmath_prompt_and_unwrap_the_answer_list():
    rows = SkyworkRLVR()._get_rows([_row("What is 2+2?", '["4"]')], max_difficulty=12)
    assert len(rows) == 1
    assert rows[0]["reference_answer"] == "4"
    assert rows[0]["prompt"] == [
        {"role": "system", "content": SYSTEM_MESSAGE_OPENMATH},
        {"role": "user", "content": COMPMATH_STRING.format(problem="What is 2+2?")},
    ]


def test_rows_above_the_difficulty_band_are_dropped():
    rows = SkyworkRLVR()._get_rows(
        [_row("easy", difficulty=0), _row("edge", difficulty=12), _row("hard", difficulty=13)],
        max_difficulty=12,
    )
    assert [r["prompt"][-1]["content"] for r in rows] == [
        COMPMATH_STRING.format(problem="easy"),
        COMPMATH_STRING.format(problem="edge"),
    ]


def test_rows_with_several_reference_answers_are_dropped():
    rows = SkyworkRLVR()._get_rows([_row("multi", '["1", "2"]'), _row("single", '["1"]')])
    assert [r["reference_answer"] for r in rows] == ["1"]


def test_translation_instruction_rows_are_dropped():
    junk = (
        "If $x=1$, find $2x$.\n\nTranslate the above text into English, please retain the "
        "original text's line breaks and format, and output the translation result directly."
    )
    rows = SkyworkRLVR()._get_rows([_row(junk), _row("If $x=1$, find $3x$.")])
    assert len(rows) == 1
    assert "find $3x$" in rows[0]["prompt"][-1]["content"]


def test_identical_prompts_are_deduped():
    rows = SkyworkRLVR()._get_rows([_row("Q1"), _row("Q1"), _row("Q2")])
    assert len(rows) == 2


def test_benchmark_near_duplicates_are_removed():
    benchmark = "Find the sum of all positive divisors of 50 that are also divisors of 15."
    contaminated = "Find the sum of all positive divisors of 50 that are also divisors of 15 ."
    clean = "How many six-digit numbers are there in which all digits are odd?"
    rows = SkyworkRLVR()._get_rows([_row(contaminated), _row(clean)])
    benchmark_prompts = [COMPMATH_STRING.format(problem=benchmark)]
    kept = remove_benchmark_near_duplicates(rows, benchmark_prompts, threshold=0.7)
    assert [r["prompt"][-1]["content"] for r in kept] == [COMPMATH_STRING.format(problem=clean)]


def test_builder_applies_its_own_difficulty_band(monkeypatch):
    monkeypatch.setattr("tuning.data.skywork_rlvr.benchmark_prompts", lambda: [])
    builder = SkyworkRLVR(max_difficulty=6)
    builder._dataset = [_row("easy", difficulty=6), _row("hard", difficulty=7)] + [
        _row(f"filler {i}", difficulty=0) for i in range(3)
    ]
    builder.format_dataset()
    prompts = [r["prompt"][-1]["content"] for split in builder._dataset.values() for r in split]
    assert COMPMATH_STRING.format(problem="easy") in prompts
    assert COMPMATH_STRING.format(problem="hard") not in prompts


def test_dataset_name_encodes_a_non_default_band():
    from tuning.data.skywork_rlvr import dataset_name
    assert dataset_name(12) == "rlvr-skywork"
    assert dataset_name(6) == "rlvr-skywork-d6"
