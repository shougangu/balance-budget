# ABOUTME: Tests for the hard competition math test sets (AIME 25/26, HMMT Feb 2025, OlympiadBench).
# ABOUTME: Verifies each loads into the OPENMATH prompt format with string reference answers.

from unittest.mock import patch

from datasets import Dataset

from tuning.data.config import COMPMATH_STRING


def _fake_rows():
    return Dataset.from_dict({
        "problem": ["Compute 1+1.", "Compute 2+2."],
        "answer": [2, 4],
    })


def _check_boxed_format(dataset):
    assert dataset["prompt"][0] == COMPMATH_STRING.format(problem="Compute 1+1.")
    assert dataset["reference_answer"] == ["2", "4"]
    assert dataset["messages"][0][0]["role"] == "system"


def test_aime25_dataset_format():
    from tuning.data.test_dataset import get_aime25_test_dataset
    with patch("datasets.load_dataset", return_value=_fake_rows()) as load:
        dataset = get_aime25_test_dataset()
    assert load.call_args.args[0] == "math-ai/aime25"
    _check_boxed_format(dataset)


def test_aime26_dataset_format():
    from tuning.data.test_dataset import get_aime26_test_dataset
    with patch("datasets.load_dataset", return_value=_fake_rows()) as load:
        dataset = get_aime26_test_dataset()
    assert load.call_args.args[0] == "MathArena/aime_2026"
    _check_boxed_format(dataset)


def test_hmmt_feb25_dataset_format():
    from tuning.data.test_dataset import get_hmmt_feb25_test_dataset
    with patch("datasets.load_dataset", return_value=_fake_rows()) as load:
        dataset = get_hmmt_feb25_test_dataset(num_prompts=1)
    assert load.call_args.args[0] == "MathArena/hmmt_feb_2025"
    assert len(dataset) == 1


def test_hard_math_eval_strategies_delegate_to_their_datasets():
    import tuning.training.eval_strategy as es
    fake = object()
    cases = [
        ("AIME25EvalStrategy", "get_aime25_test_dataset", "aime25"),
        ("AIME26EvalStrategy", "get_aime26_test_dataset", "aime26"),
        ("HMMTFeb25EvalStrategy", "get_hmmt_feb25_test_dataset", "hmmt_feb25"),
        ("OlympiadBenchEvalStrategy", "get_olympiadbench_test_dataset", "olympiadbench"),
    ]
    for cls_name, getter_name, benchmark in cases:
        cls = getattr(es, cls_name)
        assert cls.benchmark == benchmark
        with patch.object(es, getter_name, return_value=fake) as getter:
            result = cls.load_test_dataset(object.__new__(cls), num_prompts=7)
        assert result is fake
        assert getter.call_args.kwargs["num_prompts"] == 7


def test_hmmt_feb26_dataset_format():
    from tuning.data.test_dataset import get_hmmt_feb26_test_dataset
    with patch("datasets.load_dataset", return_value=_fake_rows()) as load:
        dataset = get_hmmt_feb26_test_dataset()
    assert load.call_args.args[0] == "MathArena/hmmt_feb_2026"
    _check_boxed_format(dataset)


def test_hmmt_nov25_dataset_format():
    from tuning.data.test_dataset import get_hmmt_nov25_test_dataset
    with patch("datasets.load_dataset", return_value=_fake_rows()) as load:
        dataset = get_hmmt_nov25_test_dataset()
    assert load.call_args.args[0] == "MathArena/hmmt_nov_2025"
    _check_boxed_format(dataset)


def test_beyond_aime_dataset_format():
    from tuning.data.test_dataset import get_beyond_aime_test_dataset
    with patch("datasets.load_dataset", return_value=_fake_rows()) as load:
        dataset = get_beyond_aime_test_dataset()
    assert load.call_args.args[0] == "ByteDance-Seed/BeyondAIME"
    assert load.call_args.kwargs["split"] == "test"
    _check_boxed_format(dataset)


def test_imo_answerbench_dataset_format():
    from tuning.data.test_dataset import get_imo_answerbench_test_dataset
    rows = Dataset.from_dict({
        "Problem": ["Compute 1+1.", "Compute 2+2."],
        "Short Answer": ["2", "4"],
    })
    with patch("datasets.load_dataset", return_value=rows) as load:
        dataset = get_imo_answerbench_test_dataset()
    assert load.call_args.args[0] == "Hwilner/imo-answerbench"
    _check_boxed_format(dataset)


def test_unsaturated_math_eval_strategies_delegate_to_their_datasets():
    import tuning.training.eval_strategy as es
    fake = object()
    cases = [
        ("HMMTFeb26EvalStrategy", "get_hmmt_feb26_test_dataset", "hmmt_feb26"),
        ("HMMTNov25EvalStrategy", "get_hmmt_nov25_test_dataset", "hmmt_nov25"),
        ("BeyondAIMEEvalStrategy", "get_beyond_aime_test_dataset", "beyond_aime"),
        ("IMOAnswerBenchEvalStrategy", "get_imo_answerbench_test_dataset", "imo_answerbench"),
    ]
    for cls_name, getter_name, benchmark in cases:
        cls = getattr(es, cls_name)
        assert cls.benchmark == benchmark
        with patch.object(es, getter_name, return_value=fake) as getter:
            result = cls.load_test_dataset(object.__new__(cls), num_prompts=7)
        assert result is fake
        assert getter.call_args.kwargs["num_prompts"] == 7
