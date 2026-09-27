# ABOUTME: Tests full fine-tuning SFT: config flag, PEFT-free model loading, and
# ABOUTME: vLLM eval runners serving full-model checkpoints instead of base+LoRA.

import sys
from types import ModuleType
from unittest.mock import MagicMock

# Stub unsloth before importing config (crashes without GPU)
if "unsloth" not in sys.modules:
    _stub = ModuleType("unsloth")
    _stub.is_bfloat16_supported = lambda: True
    sys.modules["unsloth"] = _stub

sys.modules.setdefault("vllm", MagicMock())
sys.modules.setdefault("vllm.lora.request", MagicMock())
sys.modules.setdefault("instruction_following_eval", MagicMock())
sys.modules.setdefault("instruction_following_eval.evaluation_lib", MagicMock())

import pytest

from tuning.training.config_training import (
    LoraConfig, ModelLoadConfig, TrainingArgumentsConfig,
)
from tuning.training.pipeline.cli import _parse_args


# ---------------------------------------------------------------------------
# Config flag
# ---------------------------------------------------------------------------

def test_full_finetune_defaults_false():
    assert TrainingArgumentsConfig().full_finetune is False


def test_to_hf_args_pops_full_finetune():
    config = TrainingArgumentsConfig(full_finetune=True)
    d = config.to_hf_args(output_dir="/tmp/test")
    assert "full_finetune" not in d


def test_to_hf_args_pops_gpu_minute_multiplier():
    config = TrainingArgumentsConfig(gpu_minute_multiplier=8.0)
    d = config.to_hf_args(output_dir="/tmp/test")
    assert "gpu_minute_multiplier" not in d


def test_to_hf_args_passes_fsdp_fields_through():
    config = TrainingArgumentsConfig(
        fsdp="full_shard",
        fsdp_config={"fsdp_version": 2, "activation_checkpointing": True},
    )
    d = config.to_hf_args(output_dir="/tmp/test")
    assert d["fsdp"] == "full_shard"
    assert d["fsdp_config"]["fsdp_version"] == 2


def test_to_hf_args_pops_sft_batching_fields():
    """packing/padding_free are SFTConfig-only; DPOConfig/GRPOConfig reject them."""
    config = TrainingArgumentsConfig(packing=True, padding_free=True)
    d = config.to_hf_args(output_dir="/tmp/test")
    assert "packing" not in d
    assert "packing_strategy" not in d
    assert "padding_free" not in d


# ---------------------------------------------------------------------------
# Model loading without PEFT wrapping
# ---------------------------------------------------------------------------

@pytest.fixture
def hf_load_mocks(monkeypatch, tmp_path):
    """Patch HF/PEFT entry points used by the non-unsloth load branch."""
    import transformers
    import peft

    model = MagicMock(name="base_model")
    tokenizer = MagicMock(name="tokenizer")
    from_pretrained_model = MagicMock(return_value=model)
    from_pretrained_tok = MagicMock(return_value=tokenizer)
    get_peft_model = MagicMock(side_effect=AssertionError(
        "get_peft_model must not be called for full fine-tuning"))

    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", from_pretrained_model)
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", from_pretrained_tok)
    monkeypatch.setattr(peft, "get_peft_model", get_peft_model)

    (tmp_path / "config.json").write_text("{}")
    return model, tokenizer, str(tmp_path)


def test_load_full_finetune_skips_peft(hf_load_mocks):
    from tuning.training.model_utils import load_model_with_lora

    base_model, base_tokenizer, model_path = hf_load_mocks
    model, tokenizer = load_model_with_lora(
        model_path=model_path,
        model_name="gemma3-12B",
        model_load_config=ModelLoadConfig(),
        lora_config=LoraConfig(),
        use_unsloth=False,
        full_finetune=True,
    )
    assert model is base_model
    assert tokenizer is base_tokenizer
    model.gradient_checkpointing_enable.assert_called_once()


def test_load_full_finetune_uses_fp32_master_weights(hf_load_mocks):
    import torch
    import transformers
    from tuning.training.model_utils import load_model_with_lora

    _, _, model_path = hf_load_mocks
    load_model_with_lora(
        model_path=model_path,
        model_name="llama3-8B",
        model_load_config=ModelLoadConfig(),
        lora_config=LoraConfig(),
        use_unsloth=False,
        full_finetune=True,
    )
    kwargs = transformers.AutoModelForCausalLM.from_pretrained.call_args.kwargs
    assert kwargs["torch_dtype"] is torch.float32


def test_load_lora_keeps_bf16_weights(hf_load_mocks, monkeypatch):
    import torch
    import transformers
    import peft
    from tuning.training.model_utils import load_model_with_lora

    monkeypatch.setattr(peft, "get_peft_model", MagicMock())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    _, _, model_path = hf_load_mocks
    load_model_with_lora(
        model_path=model_path,
        model_name="llama3-8B",
        model_load_config=ModelLoadConfig(),
        lora_config=LoraConfig(),
        use_unsloth=False,
        full_finetune=False,
    )
    kwargs = transformers.AutoModelForCausalLM.from_pretrained.call_args.kwargs
    assert kwargs["torch_dtype"] is torch.bfloat16


def test_load_full_finetune_rejects_unsloth(hf_load_mocks):
    from tuning.training.model_utils import load_model_with_lora

    _, _, model_path = hf_load_mocks
    with pytest.raises(ValueError, match="unsloth"):
        load_model_with_lora(
            model_path=model_path,
            model_name="gemma3-12B",
            model_load_config=ModelLoadConfig(),
            lora_config=LoraConfig(),
            use_unsloth=True,
            full_finetune=True,
        )


def test_load_full_finetune_rejects_4bit(hf_load_mocks):
    from tuning.training.model_utils import load_model_with_lora

    _, _, model_path = hf_load_mocks
    with pytest.raises(ValueError, match="4bit|4-bit"):
        load_model_with_lora(
            model_path=model_path,
            model_name="gemma3-12B",
            model_load_config=ModelLoadConfig(load_in_4bit=True),
            lora_config=LoraConfig(),
            use_unsloth=False,
            full_finetune=True,
        )


# ---------------------------------------------------------------------------
# Runner checkpoint resolution: adapter vs full checkpoint
# ---------------------------------------------------------------------------

def _runner_config():
    from tuning.training.passk.runners import RunnerConfig
    return RunnerConfig(
        base_model_hf="base/model",
        vllm_gpu_memory_utilization=0.4,
        lora_max_rank=32,
        chat_template="{{ messages }}",
        temperature=0.5,
        max_tokens=64,
        available_gpus=["0"],
        num_inference_gpus=1,
    )


def test_resolve_checkpoint_adapter(tmp_path):
    from tuning.training.passk.runners import _resolve_checkpoint

    (tmp_path / "adapter_config.json").write_text("{}")
    model_path, lora_path = _resolve_checkpoint("base/model", str(tmp_path))
    assert model_path == "base/model"
    assert lora_path == str(tmp_path)


def test_resolve_checkpoint_full_model(tmp_path):
    from tuning.training.passk.runners import _resolve_checkpoint

    (tmp_path / "config.json").write_text("{}")
    model_path, lora_path = _resolve_checkpoint("base/model", str(tmp_path))
    assert model_path == str(tmp_path)
    assert lora_path is None


def test_resolve_checkpoint_none():
    from tuning.training.passk.runners import _resolve_checkpoint

    assert _resolve_checkpoint("base/model", None) == ("base/model", None)


def test_make_llm_full_checkpoint_disables_lora(tmp_path):
    import vllm
    from tuning.training.passk.runners import _make_llm

    vllm.LLM.reset_mock()
    _make_llm(_runner_config(), model_path=str(tmp_path), enable_lora=False)
    kwargs = vllm.LLM.call_args.kwargs
    assert kwargs["model"] == str(tmp_path)
    assert not kwargs.get("enable_lora", False)


def test_make_llm_default_serves_base_with_lora():
    import vllm
    from tuning.training.passk.runners import _make_llm

    vllm.LLM.reset_mock()
    _make_llm(_runner_config())
    kwargs = vllm.LLM.call_args.kwargs
    assert kwargs["model"] == "base/model"
    assert kwargs["enable_lora"] is True


def test_make_llm_serves_one_gpu_by_default():
    import vllm
    from tuning.training.passk.runners import _make_llm

    vllm.LLM.reset_mock()
    _make_llm(_runner_config())
    assert vllm.LLM.call_args.kwargs["tensor_parallel_size"] == 1


def test_make_llm_shards_across_tensor_parallel_gpus(tmp_path):
    import dataclasses
    import vllm
    from tuning.training.passk.runners import _make_llm

    vllm.LLM.reset_mock()
    config = dataclasses.replace(_runner_config(), tensor_parallel_size=2)
    _make_llm(config, model_path=str(tmp_path), enable_lora=False)
    assert vllm.LLM.call_args.kwargs["tensor_parallel_size"] == 2


def test_make_llm_captures_cuda_graphs_for_a_full_checkpoint(tmp_path):
    import vllm
    from tuning.training.passk.runners import _make_llm

    vllm.LLM.reset_mock()
    _make_llm(_runner_config(), model_path=str(tmp_path), enable_lora=False)
    assert vllm.LLM.call_args.kwargs["enforce_eager"] is False


def test_make_llm_stays_eager_when_swapping_lora_adapters():
    import vllm
    from tuning.training.passk.runners import _make_llm

    vllm.LLM.reset_mock()
    _make_llm(_runner_config())
    assert vllm.LLM.call_args.kwargs["enforce_eager"] is True


def test_persistent_runner_rejects_full_checkpoint(tmp_path):
    from tuning.training.passk.runners import PersistentVLLMRunner

    (tmp_path / "config.json").write_text("{}")
    runner = PersistentVLLMRunner(_runner_config())
    with pytest.raises(RuntimeError, match="full"):
        runner.run(MagicMock(), MagicMock(), str(tmp_path))


# ---------------------------------------------------------------------------
# Eval checkpoint save: full checkpoints need the base model's processor files
# ---------------------------------------------------------------------------

class _FakeEval:
    n_samples = 1
    label_prefix = "p@1"
    id = "math500"

    def get_test_messages(self):
        return [[{"role": "user", "content": "hi"}]]

    def get_test_prompts(self):
        return ["hi"]

    def stopping_metric(self):
        return "pass_at_1"


def _make_passk_callback():
    from tuning.training.config_training import PassAtKConfig
    from tuning.training.passk.callback import PassAtKStoppingCallback

    tokenizer = MagicMock()
    tokenizer.chat_template = "t"
    tokenizer.apply_chat_template.return_value = "rendered"
    config = PassAtKConfig(
        target_pass_at_k=[1.1], enabled=True,
        use_persistent_vllm=False, num_inference_gpus=1,
    )
    return PassAtKStoppingCallback(
        config=config, tokenizer=tokenizer, model_name="m",
        base_model_hf="base/model", primary_eval=_FakeEval(),
    )


def test_full_checkpoint_eval_save_includes_base_processor(tmp_path, monkeypatch):
    import transformers

    processor = MagicMock()
    from_pretrained = MagicMock(return_value=processor)
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", from_pretrained)

    callback = _make_passk_callback()
    model = MagicMock()  # plain model: save_pretrained writes no adapter_config.json
    callback._save_eval_checkpoint(model, str(tmp_path))

    from_pretrained.assert_called_once_with("base/model")
    processor.save_pretrained.assert_called_once_with(str(tmp_path))


def test_adapter_eval_save_skips_base_processor(tmp_path, monkeypatch):
    import transformers

    from_pretrained = MagicMock()
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", from_pretrained)

    callback = _make_passk_callback()
    model = MagicMock()
    model.save_pretrained.side_effect = (
        lambda d, **k: (tmp_path / "adapter_config.json").write_text("{}")
    )
    callback._save_eval_checkpoint(model, str(tmp_path))

    from_pretrained.assert_not_called()


# ---------------------------------------------------------------------------
# CLI plumbing
# ---------------------------------------------------------------------------

def test_cli_full_finetune_defaults_off():
    args = _parse_args(["--model", "gemma3-12B", "--wandb-project", "test"])
    assert args.sft_full_finetune is False
    assert args.sft_optim == "adamw_8bit"


def test_cli_full_finetune_flag():
    args = _parse_args([
        "--model", "gemma3-12B", "--wandb-project", "test",
        "--sft-full-finetune", "--sft-optim", "paged_adamw_8bit",
    ])
    assert args.sft_full_finetune is True
    assert args.sft_optim == "paged_adamw_8bit"


def test_cli_full_finetune_defaults_to_paged_optimizer():
    args = _parse_args([
        "--model", "gemma3-12B", "--wandb-project", "test",
        "--sft-full-finetune",
    ])
    assert args.sft_optim == "paged_adamw_8bit"


def test_cli_full_finetune_allows_nonpaged_optimizer_override():
    args = _parse_args([
        "--model", "gemma3-12B", "--wandb-project", "test",
        "--sft-full-finetune", "--sft-optim", "adamw_8bit",
    ])
    assert args.sft_optim == "adamw_8bit"


# ---------------------------------------------------------------------------
# Plain-HF paths (FSDP2 / budget marks) never load unsloth
# ---------------------------------------------------------------------------

def _cli(*extra):
    return ["--model", "qwen3-8B", "--wandb-project", "test", *extra]


def test_multi_gpu_sft_requires_full_finetune():
    with pytest.raises(SystemExit):
        _parse_args(_cli("--sft-num-gpus", "8"))
    args = _parse_args(_cli("--sft-num-gpus", "8", "--sft-full-finetune"))
    assert args.sft_num_gpus == 8


def test_budget_marks_require_full_finetune():
    with pytest.raises(SystemExit):
        _parse_args(_cli("--sft-budget-marks", "3840"))
    args = _parse_args(_cli("--sft-budget-marks", "3840", "--sft-full-finetune"))
    assert args.sft_budget_marks == [3840.0]


def test_entry_shim_skips_unsloth_only_on_plain_hf_sft():
    from tuning.training.pipeline.cli import sft_skips_unsloth

    assert sft_skips_unsloth(["--run-sft", "--sft-budget-marks", "3840"])
    assert sft_skips_unsloth(["--run-sft", "--sft-num-gpus", "8"])
    assert not sft_skips_unsloth(["--run-sft", "--sft-num-gpus", "1"])
    assert not sft_skips_unsloth(["--run-sft", "--sft-full-finetune"])
    assert not sft_skips_unsloth(["--run-sft"])
