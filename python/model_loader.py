"""Offline-only loader for the public base checkpoint."""
from pathlib import Path
import torch
from transformers import AutoTokenizer, LlamaForCausalLM
from quantized_linear import QuantizedLinear

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "SmolLM2-135M"


def load():
    if not (MODEL_DIR / "model.safetensors").is_file():
        raise FileNotFoundError(f"Missing local {MODEL_ID} in {MODEL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True,
                                              trust_remote_code=False)
    model = LlamaForCausalLM.from_pretrained(MODEL_DIR, local_files_only=True,
                                             use_safetensors=True, dtype=torch.float32)
    cfg = model.config
    if (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.vocab_size) != (576,1536,30,49152):
        raise ValueError("Unexpected SmolLM2-135M architecture")
    return tokenizer, model.eval().to("cuda:0")


def replace_projection(model):
    # Keep the tied embedding / output weights intact for prompt processing.
    layer = QuantizedLinear(model.get_output_embeddings()).eval()
    model.set_output_embeddings(layer)
    if model.get_output_embeddings() is not layer:
        raise RuntimeError("Output projection replacement failed")
    return layer
