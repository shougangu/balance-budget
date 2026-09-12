# ABOUTME: Tests exporting a sharded FSDP trainer checkpoint (torch DCP) to an HF safetensors dir,
# ABOUTME: round-tripping a tiny real Llama through DCP save, export, and from_pretrained.

import json
import sys
import warnings
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import export_fsdp_checkpoint as efc  # noqa: E402


def _tiny_llama():
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False,
                         torch_dtype="bfloat16")
    return LlamaForCausalLM(config)


def _trainer_checkpoint(tmp_path, model):
    """What accelerate's FSDP SHARDED_STATE_DICT save leaves: fp32 tensors under a
    `model.` prefix in pytorch_model_fsdp_0, next to the trainer state."""
    checkpoint = tmp_path / "checkpoint-1100"
    state = {f"model.{k}": v.float().clone() for k, v in model.state_dict().items()}
    with warnings.catch_warnings():
        for note in efc.DCP_SINGLE_PROCESS_NOTES:
            warnings.filterwarnings("ignore", message=note, category=UserWarning)
        dcp.save(state, checkpoint_id=str(checkpoint / "pytorch_model_fsdp_0"), no_dist=True)
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 1100}))
    return checkpoint


def _reference_mark(tmp_path, model):
    reference = tmp_path / "mark"
    model.save_pretrained(reference)
    (reference / "chat_template.jinja").write_text("{{ messages }}")
    (reference / "trainer_state.json").write_text(json.dumps({"global_step": 835}))
    return reference


def test_export_round_trips_every_weight_in_bf16(tmp_path):
    model = _tiny_llama()
    checkpoint = _trainer_checkpoint(tmp_path, model)
    reference = _reference_mark(tmp_path, model)
    out = tmp_path / "export"

    efc.export(str(checkpoint), str(reference), str(out), keys_per_load=3)

    loaded = LlamaForCausalLM.from_pretrained(out, torch_dtype=torch.bfloat16)
    expected = model.state_dict()
    for key, value in loaded.state_dict().items():
        assert value.dtype == torch.bfloat16, key
        assert torch.equal(value, expected[key].float().to(torch.bfloat16)), key
    assert set(loaded.state_dict()) == set(expected)


def test_export_carries_the_marks_files_but_the_checkpoints_own_trainer_state(tmp_path):
    """Tokenizer and chat template come from a banked mark of the same run; the
    budget position (read back from trainer_state.json) must be the checkpoint's."""
    model = _tiny_llama()
    checkpoint = _trainer_checkpoint(tmp_path, model)
    reference = _reference_mark(tmp_path, model)
    out = tmp_path / "export"

    efc.export(str(checkpoint), str(reference), str(out))

    assert (out / "chat_template.jinja").read_text() == "{{ messages }}"
    assert (out / "config.json").exists()
    assert json.loads((out / "trainer_state.json").read_text())["global_step"] == 1100
