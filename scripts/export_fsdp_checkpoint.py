# ABOUTME: Exports a sharded FSDP trainer checkpoint (torch DCP, pytorch_model_fsdp_0) to an HF
# ABOUTME: safetensors dir, so a mid-run SFT checkpoint that never banked as a mark can be scored.

import argparse
import os
import shutil
import warnings

import torch
import torch.distributed.checkpoint as dcp
from huggingface_hub import save_torch_state_dict
from torch.distributed.checkpoint import FileSystemReader

DCP_SUBDIR = "pytorch_model_fsdp_0"
# accelerate's FSDP sharded save nests the HF state dict under this prefix.
WRAPPER_PREFIX = "model."
# DCP's notes on the deliberate single-process load and on its own TypedStorage use.
DCP_SINGLE_PROCESS_NOTES = (r"torch\.distributed is disabled", r"TypedStorage is deprecated")
# Everything a banked mark carries besides its weights.
REFERENCE_FILES = ("config.json", "generation_config.json", "tokenizer.json",
                   "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja")


def hf_key(dcp_key: str) -> str:
    return dcp_key[len(WRAPPER_PREFIX):] if dcp_key.startswith(WRAPPER_PREFIX) else dcp_key


def load_weights(dcp_dir: str, dtype: torch.dtype, keys_per_load: int) -> dict:
    """Read the checkpoint a few tensors at a time, casting each chunk before the
    next loads, so peak memory is the exported model plus one fp32 chunk."""
    reader = FileSystemReader(dcp_dir)
    metadata = reader.read_metadata().state_dict_metadata
    keys = list(metadata)
    weights = {}
    for start in range(0, len(keys), keys_per_load):
        chunk = {k: torch.empty(metadata[k].size, dtype=metadata[k].properties.dtype)
                 for k in keys[start:start + keys_per_load]}
        with warnings.catch_warnings():
            for note in DCP_SINGLE_PROCESS_NOTES:
                warnings.filterwarnings("ignore", message=note, category=UserWarning)
            dcp.load(chunk, storage_reader=FileSystemReader(dcp_dir), no_dist=True)
        for key, tensor in chunk.items():
            weights[hf_key(key)] = tensor.to(dtype)
    return weights


def export(checkpoint_dir: str, reference_dir: str, out_dir: str,
           dtype: torch.dtype = torch.bfloat16, keys_per_load: int = 16) -> None:
    os.makedirs(out_dir, exist_ok=True)
    weights = load_weights(os.path.join(checkpoint_dir, DCP_SUBDIR), dtype, keys_per_load)
    save_torch_state_dict(weights, out_dir, max_shard_size="5GB")
    for name in REFERENCE_FILES:
        source = os.path.join(reference_dir, name)
        if os.path.exists(source):
            shutil.copyfile(source, os.path.join(out_dir, name))
    shutil.copyfile(os.path.join(checkpoint_dir, "trainer_state.json"),
                    os.path.join(out_dir, "trainer_state.json"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="trainer checkpoint-N dir")
    parser.add_argument("--reference", required=True,
                        help="a banked mark of the same run, for config and tokenizer files")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    export(args.checkpoint, args.reference, args.out)
    print(f"[export-fsdp] {args.checkpoint} -> {args.out}")


if __name__ == "__main__":
    main()
