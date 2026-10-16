from datasets import Dataset
from tuning.data.config import SYSTEM_MESSAGE_INSTRUCTION_FOLLOWING, SYSTEM_MESSAGE_GSM8K, GSM8K_STRING, SYSTEM_MESSAGE_COMPMATH, SYSTEM_MESSAGE_OPENMATH, COMPMATH_STRING
from pathlib import Path
import random
import json

RESAMPLE = False

BASE_DIR = Path(__file__).resolve().parent.parent.parent  # Goes up to balance-budget directory
IFEVAL_INPUT_PATH = BASE_DIR / "instruction_following_eval/data/input_data.jsonl"

def random_subset(dataset, n=1000):
    random_subset = random.sample(range(len(dataset)), n)
    return dataset.select(random_subset)

def get_ifeval_test_dataset():
    with open(IFEVAL_INPUT_PATH, "r") as f:
        ifeval_prompts = [json.loads(line) for line in f]

    messages = [
        [
            {"role": "system", "content": SYSTEM_MESSAGE_INSTRUCTION_FOLLOWING},
            {"role": "user", "content": prompt["prompt"]},
        ]
        for prompt in ifeval_prompts
    ]



    prompts = [prompt["prompt"] for prompt in ifeval_prompts]
    dataset = Dataset.from_dict({"messages": messages, "prompt": prompts})
    return dataset


def get_gsm8k_test_dataset(num_prompts=None):
    """Load GSM8K test set with messages, prompt, and reference_answer columns."""
    from datasets import load_dataset
    gsm8k = load_dataset("openai/gsm8k", "main", split="test")

    messages_list = []
    prompts = []
    reference_answers = []

    for row in gsm8k:
        question = row["question"]
        # Reference answer is the number after ####
        answer_text = row["answer"]
        ref_answer = answer_text.split("####")[-1].strip()

        prompt = GSM8K_STRING.format(question=question)
        messages_list.append([
            {"role": "system", "content": SYSTEM_MESSAGE_GSM8K},
            {"role": "user", "content": prompt},
        ])
        prompts.append(prompt)
        reference_answers.append(ref_answer)

    dataset = Dataset.from_dict({
        "messages": messages_list,
        "prompt": prompts,
        "reference_answer": reference_answers,
    })

    if num_prompts is not None:
        dataset = dataset.select(range(min(num_prompts, len(dataset))))

    return dataset


def get_ifbench_test_dataset(num_prompts=None):
    """Load IFBench test set with messages, prompt, instruction_id_list, and kwargs columns."""
    from datasets import load_dataset
    ifbench = load_dataset("allenai/IFBench_test", split="train")

    messages_list = []
    prompts = []
    instruction_id_lists = []
    kwargs_lists = []

    for row in ifbench:
        prompt_text = row["prompt"]
        messages_list.append([
            {"role": "system", "content": SYSTEM_MESSAGE_INSTRUCTION_FOLLOWING},
            {"role": "user", "content": prompt_text},
        ])
        prompts.append(prompt_text)
        instruction_id_lists.append(row["instruction_id_list"])
        kwargs_lists.append(row["kwargs"])

    dataset = Dataset.from_dict({
        "messages": messages_list,
        "prompt": prompts,
        "instruction_id_list": instruction_id_lists,
        "kwargs": kwargs_lists,
    })

    if num_prompts is not None:
        dataset = dataset.select(range(min(num_prompts, len(dataset))))

    return dataset


AMC_NUM_PROMPTS = 40


def get_amc_test_dataset(num_prompts=AMC_NUM_PROMPTS):
    """Load AMC test set with messages, prompt, and reference_answer columns.

    Source is the 2023 AMC 12 (A and B) competition problems with integer answers,
    scored with the same math-verify path as MATH-500. Uses the OPENMATH system
    prompt which asks the model to output $\\boxed{answer}$.
    """
    from datasets import load_dataset
    amc = load_dataset("math-ai/amc23", split="test")

    messages_list = []
    prompts = []
    reference_answers = []

    for row in amc:
        problem = row["question"]
        ref_answer = str(row["answer"])

        prompt = COMPMATH_STRING.format(problem=problem)
        messages_list.append([
            {"role": "system", "content": SYSTEM_MESSAGE_OPENMATH},
            {"role": "user", "content": prompt},
        ])
        prompts.append(prompt)
        reference_answers.append(ref_answer)

    dataset = Dataset.from_dict({
        "messages": messages_list,
        "prompt": prompts,
        "reference_answer": reference_answers,
    })

    if num_prompts is not None:
        dataset = dataset.select(range(min(num_prompts, len(dataset))))

    return dataset


# def get_amc_test_dataset(num_prompts=AMC_NUM_PROMPTS):
#     """Load AMC test set with messages, prompt, and reference_answer columns.
#
#     Source is AMC 10/12 competition problems with integer answers, scored with the
#     same math-verify path as MATH-500. The source is ordered AMC-10 first then
#     AMC-12, so it is shuffled with a fixed seed to give a level-balanced subset.
#     Uses the OPENMATH system prompt which asks the model to output $\\boxed{answer}$.
#     """
#     from datasets import load_dataset
#     amc = load_dataset("kaggle-aimo/amc_filtered", split="train").shuffle(seed=0)
#
#     messages_list = []
#     prompts = []
#     reference_answers = []
#
#     for row in amc:
#         problem = row["task"]
#         ref_answer = str(row["answer"])
#
#         prompt = COMPMATH_STRING.format(problem=problem)
#         messages_list.append([
#             {"role": "system", "content": SYSTEM_MESSAGE_OPENMATH},
#             {"role": "user", "content": prompt},
#         ])
#         prompts.append(prompt)
#         reference_answers.append(ref_answer)
#
#     dataset = Dataset.from_dict({
#         "messages": messages_list,
#         "prompt": prompts,
#         "reference_answer": reference_answers,
#     })
#
#     if num_prompts is not None:
#         dataset = dataset.select(range(min(num_prompts, len(dataset))))
#
#     return dataset


def get_math500_test_dataset(num_prompts=None):
    """Load MATH-500 test set with messages, prompt, and reference_answer columns.

    Uses COMPMATH system prompt which asks the model to output $\\boxed{answer}$.
    """
    from datasets import load_dataset
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")

    messages_list = []
    prompts = []
    reference_answers = []

    for row in math500:
        problem = row["problem"]
        ref_answer = row["answer"]

        prompt = COMPMATH_STRING.format(problem=problem)
        messages_list.append([
            {"role": "system", "content": SYSTEM_MESSAGE_OPENMATH},
            {"role": "user", "content": prompt},
        ])
        prompts.append(prompt)
        reference_answers.append(ref_answer)

    dataset = Dataset.from_dict({
        "messages": messages_list,
        "prompt": prompts,
        "reference_answer": reference_answers,
    })

    if num_prompts is not None:
        dataset = dataset.select(range(min(num_prompts, len(dataset))))

    return dataset


def get_minervamath_test_dataset(num_prompts=None):
    """Load Minerva Math test set with messages, prompt, and reference_answer columns.

    Source is math-ai/minervamath (272 quantitative-reasoning problems, mostly
    physics/chemistry/math word problems from Lewkowycz et al. 2022), scored
    with the same math-verify path as MATH-500. Uses the OPENMATH system prompt
    which asks the model to output $\\boxed{answer}$.
    """
    from datasets import load_dataset
    minerva = load_dataset("math-ai/minervamath", split="test")

    messages_list = []
    prompts = []
    reference_answers = []

    for row in minerva:
        problem = row["question"]
        ref_answer = str(row["answer"])

        prompt = COMPMATH_STRING.format(problem=problem)
        messages_list.append([
            {"role": "system", "content": SYSTEM_MESSAGE_OPENMATH},
            {"role": "user", "content": prompt},
        ])
        prompts.append(prompt)
        reference_answers.append(ref_answer)

    dataset = Dataset.from_dict({
        "messages": messages_list,
        "prompt": prompts,
        "reference_answer": reference_answers,
    })

    if num_prompts is not None:
        dataset = dataset.select(range(min(num_prompts, len(dataset))))

    return dataset


def get_olympiadbench_test_dataset(num_prompts=None):
    """Load OlympiadBench (open-ended text-only math, English competition subset)
    with messages, prompt, and reference_answer columns.

    Source is Hothan/OlympiadBench config OE_TO_maths_en_COMP, filtered to
    single-answer problems (the split is already text-only). The first
    final_answer entry is the reference, scored with the same math-verify path
    as MATH-500. Uses the OPENMATH system prompt which asks the model to output
    $\\boxed{answer}$.
    """
    from datasets import load_dataset
    olympiad = load_dataset("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", split="train")

    messages_list = []
    prompts = []
    reference_answers = []

    for row in olympiad:
        if row["is_multiple_answer"]:
            continue
        if not row["final_answer"]:
            continue
        problem = row["question"]
        ref_answer = str(row["final_answer"][0])

        prompt = COMPMATH_STRING.format(problem=problem)
        messages_list.append([
            {"role": "system", "content": SYSTEM_MESSAGE_OPENMATH},
            {"role": "user", "content": prompt},
        ])
        prompts.append(prompt)
        reference_answers.append(ref_answer)

    dataset = Dataset.from_dict({
        "messages": messages_list,
        "prompt": prompts,
        "reference_answer": reference_answers,
    })

    if num_prompts is not None:
        dataset = dataset.select(range(min(num_prompts, len(dataset))))

    return dataset


def last_boxed_content(text: str) -> str:
    """Return the contents of the last \\boxed{...} in text, honouring nested braces."""
    start = text.rfind("\\boxed{")
    if start == -1:
        raise ValueError(f"no \\boxed{{}} in {text!r}")
    i = start + len("\\boxed{")
    depth = 1
    while i < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    if depth:
        raise ValueError(f"unbalanced \\boxed{{}} in {text!r}")
    return text[start + len("\\boxed{"): i - 1]


def _boxed_math_dataset(problems, answers, num_prompts=None):
    """Wrap (problem, answer) pairs in the OPENMATH prompt as an eval dataset."""
    prompts = [COMPMATH_STRING.format(problem=problem) for problem in problems]
    messages_list = [
        [
            {"role": "system", "content": SYSTEM_MESSAGE_OPENMATH},
            {"role": "user", "content": prompt},
        ]
        for prompt in prompts
    ]
    dataset = Dataset.from_dict({
        "messages": messages_list,
        "prompt": prompts,
        "reference_answer": [str(answer) for answer in answers],
    })
    if num_prompts is not None:
        dataset = dataset.select(range(min(num_prompts, len(dataset))))
    return dataset


MATH_SUBJECTS = (
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
    "number_theory", "prealgebra", "precalculus",
)


def get_math_test_dataset(num_prompts=None):
    """Load the full MATH test set (5000 problems, Hendrycks et al. 2021).

    This is the "MATH" benchmark OpenMathInstruct-2 reports on. The reference
    answer is the last \\boxed{} of the ground-truth solution, scored with the
    same math-verify path as MATH-500.
    """
    from datasets import load_dataset
    problems, answers = [], []
    for subject in MATH_SUBJECTS:
        for row in load_dataset("EleutherAI/hendrycks_math", subject, split="test"):
            problems.append(row["problem"])
            answers.append(last_boxed_content(row["solution"]))
    return _boxed_math_dataset(problems, answers, num_prompts)


def get_aime24_test_dataset(num_prompts=None):
    """Load AIME 2024 (30 problems, math-ai/aime24) with integer reference answers."""
    from datasets import load_dataset
    aime = load_dataset("math-ai/aime24", split="test")
    return _boxed_math_dataset(
        aime["problem"], [last_boxed_content(s) for s in aime["solution"]], num_prompts)


def get_aime25_test_dataset(num_prompts=None):
    """Load AIME 2025 (30 problems, math-ai/aime25); answers are a direct column."""
    from datasets import load_dataset
    aime = load_dataset("math-ai/aime25", split="test")
    return _boxed_math_dataset(aime["problem"], aime["answer"], num_prompts)


def get_aime26_test_dataset(num_prompts=None):
    """Load AIME 2026 (30 problems, MathArena/aime_2026) with integer answers."""
    from datasets import load_dataset
    aime = load_dataset("MathArena/aime_2026", split="train")
    return _boxed_math_dataset(aime["problem"], aime["answer"], num_prompts)


def get_hmmt_feb25_test_dataset(num_prompts=None):
    """Load HMMT February 2025 (30 problems, MathArena/hmmt_feb_2025)."""
    from datasets import load_dataset
    hmmt = load_dataset("MathArena/hmmt_feb_2025", split="train")
    return _boxed_math_dataset(hmmt["problem"], hmmt["answer"], num_prompts)


def get_hmmt_feb26_test_dataset(num_prompts=None):
    """Load HMMT February 2026 (33 problems, MathArena/hmmt_feb_2026)."""
    from datasets import load_dataset
    hmmt = load_dataset("MathArena/hmmt_feb_2026", split="train")
    return _boxed_math_dataset(hmmt["problem"], hmmt["answer"], num_prompts)


def get_hmmt_nov25_test_dataset(num_prompts=None):
    """Load HMMT November 2025 (30 problems, MathArena/hmmt_nov_2025)."""
    from datasets import load_dataset
    hmmt = load_dataset("MathArena/hmmt_nov_2025", split="train")
    return _boxed_math_dataset(hmmt["problem"], hmmt["answer"], num_prompts)


def get_beyond_aime_test_dataset(num_prompts=None):
    """Load BeyondAIME (100 integer-answer problems above AIME difficulty, ByteDance-Seed/BeyondAIME)."""
    from datasets import load_dataset
    beyond = load_dataset("ByteDance-Seed/BeyondAIME", split="test")
    return _boxed_math_dataset(beyond["problem"], beyond["answer"], num_prompts)


def get_imo_answerbench_test_dataset(num_prompts=None):
    """Load IMO-AnswerBench (400 olympiad problems with short answers, Hwilner/imo-answerbench)."""
    from datasets import load_dataset
    imo = load_dataset("Hwilner/imo-answerbench", split="train")
    return _boxed_math_dataset(imo["Problem"], imo["Short Answer"], num_prompts)
