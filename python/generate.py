"""Greedy batch-one inference. Model loading never accesses the network."""
import argparse
import json
from pathlib import Path
import time
import torch
import native
from model_loader import MODEL_ID, load, replace_projection


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def run(model, ids, limit, layer):
    if layer is not None:
        layer.decode = False
        layer.prefill_calls = layer.decode_calls = 0
    before = native.calls()
    start = clock()
    result = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    token = result.logits[:, -1, :].argmax(-1,keepdim=True)
    first = clock()
    if native.calls() != before:
        raise RuntimeError("Unexpected INT8 prefill")
    if layer is not None:
        if layer.prefill_calls != 1:
            raise RuntimeError("Expected one output projection at prefill")
        layer.decode = True
    tokens = [token]
    eos = model.generation_config.eos_token_id
    if isinstance(eos,int):
        eos = [eos]
    # Stop at EOS or the requested limit. Only subsequent tokens use the KV cache.
    while len(tokens) < limit and (not eos or token.item() not in eos):
        if result.cache is None:
            raise RuntimeError("Missing KV cache")
        result = model(input_ids=token, cache=result.cache,
                       use_cache=True, logits_to_keep=1)
        token = result.logits[:, -1, :].argmax(-1,keepdim=True)
        tokens.append(token)
    end = clock()
    count = len(tokens)-1
    launches = native.calls()-before
    if launches != (count if layer is not None else 0):
        raise RuntimeError("Native launch count mismatch")
    if layer is not None and (layer.decode_calls != count or count==0):
        raise RuntimeError("No verified single-token decode")
    return torch.cat(tokens,dim=1)[0].tolist(), {
        "generated": len(tokens), "decode_steps": count, "kernel_calls": launches,
        "ttft_ms": (first-start)*1000,
        "decode_ms_per_token": (end-first)*1000/count if count else None,
        "decode_tokens_s": count/(end-first) if count else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline","int8"],required=True)
    parser.add_argument("--prompt", default="The capital of India is")
    parser.add_argument("--max-new-tokens",type=int,default=20)
    parser.add_argument("--output", type=Path, help="New JSON file for run evidence")
    args = parser.parse_args()
    if not args.prompt.strip() or args.max_new_tokens < 2:
        parser.error("Supply a nonempty prompt and at least two tokens for decode")
    start = clock()
    tokenizer, model = load()
    loaded = clock()
    ids = tokenizer(args.prompt,return_tensors="pt").input_ids.to("cuda:0")
    if ids.shape[1]+args.max_new_tokens > model.config.max_position_embeddings:
        parser.error("Requested sequence exceeds the model context")
    begin_pack = clock()
    layer = replace_projection(model) if args.mode=="int8" else None
    ready = clock()
    tokens, metrics = run(model,ids,args.max_new_tokens,layer)
    text = tokenizer.decode(tokens,skip_special_tokens=True)
    record = dict(model=MODEL_ID, device=torch.cuda.get_device_name(0),
                  mode=args.mode, prompt=args.prompt, token_ids=tokens, text=text,
                  layers=int(layer is not None), load_s=loaded-start,
                  setup_s=ready-begin_pack, **metrics)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(record,f,indent=2)
    print(f"{MODEL_ID} | {args.mode} | greedy | {record['device']}")
    print("Prompt:", args.prompt)
    print("Continuation:", text)
    print(f"Generated tokens: {len(tokens)} | FP32 prefill: 1 | Cached decode steps: {metrics['decode_steps']}")
    print(f"INT8 output layers: {record['layers']} | Custom CUDA GEMV launches: {metrics['kernel_calls']}")
    print(f"Load: {loaded-start:.3f} s | Layer setup: {ready-begin_pack:.3f} s")
    print(f"Time to first token: {metrics['ttft_ms']:.3f} ms")
    if metrics["decode_steps"]:
        print(f"Decode: {metrics['decode_ms_per_token']:.3f} ms/token | {metrics['decode_tokens_s']:.2f} tokens/s")
    print("Prefill and native launch counts verified: PASS")


if __name__ == "__main__":
    main()

