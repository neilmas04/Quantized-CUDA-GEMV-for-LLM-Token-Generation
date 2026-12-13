"""Offline, matched-length, batch-one SmolLM2 inference benchmark."""
import csv
import gc
import json
import statistics as stats
from datetime import datetime
from pathlib import Path

import torch
import transformers

from generate import clock, run
from model_loader import MODEL_ID, load, replace_projection
from quantized_linear import QuantizedLinear

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "Once upon a time, in a small village"
LIMIT = 20
MIB = 2**20


def storage(model):
    # Count tied input/output embeddings once, even if exposed by two modules.
    unique = {}
    for t in (*model.parameters(), *model.buffers()):
        if t.device != torch.device("cuda:0"):
            raise RuntimeError("Unexpected off-device model tensor")
        buf = t.untyped_storage()
        unique[buf.data_ptr()] = buf.nbytes()
    return sum(unique.values())


def measure_block(model, ids, mode, block):
    original = model.get_output_embeddings()
    if original.weight.data_ptr() != model.get_input_embeddings().weight.data_ptr():
        raise RuntimeError("Expected shared FP32 embedding and output weight")
    fp_bytes = original.weight.nbytes
    start = clock()
    layer = replace_projection(model) if mode == "int8" else None
    setup_ms = (clock()-start)*1000
    layers = sum(isinstance(module, QuantizedLinear) for module in model.modules())
    if layers != int(mode == "int8"):
        raise RuntimeError("Unexpected replacement count")
    code_bytes = layer.codes.nbytes if layer else 0
    scale_bytes = layer.scales.nbytes if layer else 0
    model_bytes = storage(model)
    trials = []
    for trial in range(-2, 5):
        clock()
        torch.cuda.reset_peak_memory_stats()
        idle = torch.cuda.memory_allocated()
        tokens, metrics = run(model, ids, LIMIT, layer)
        peak = torch.cuda.max_memory_allocated()
        if len(tokens) != LIMIT or metrics["decode_steps"] != LIMIT-1:
            raise RuntimeError("Early EOS: cannot compare equal-length trials")
        trials.append(dict(mode=mode, block=block, trial=trial, warmup=trial<0,
                           token_ids=tokens, layers=layers, setup_ms=setup_ms,
                           tied_fp32_bytes=fp_bytes, codes_bytes=code_bytes,
                           scales_bytes=scale_bytes, model_bytes=model_bytes,
                           idle_allocated_bytes=idle, peak_allocated_bytes=peak, **metrics))
    model.set_output_embeddings(original)
    return trials


def summarize(rows, mode):
    data = [r for r in rows if r["mode"] == mode and not r["warmup"]]
    out = dict(mode=mode, runs=len(data))
    for key in ("layers","generated","decode_steps","kernel_calls","tied_fp32_bytes",
                "codes_bytes","scales_bytes","model_bytes"):
        values = {r[key] for r in data}
        if len(values) != 1:
            raise RuntimeError(f"Unstable {key}")
        out[key] = values.pop()
    for key in ("ttft_ms","decode_ms_per_token","decode_tokens_s","idle_allocated_bytes",
                "peak_allocated_bytes","setup_ms"):
        values = [r[key] for r in data]
        for label, fn in [("median",stats.median),("mean",stats.mean),("sd",stats.pstdev)]:
            out[f"{label}_{key}"] = fn(values)
    out["max_peak_bytes"] = max(r["peak_allocated_bytes"] for r in data)
    return out


def main():
    now = datetime.now().astimezone()
    key = now.strftime("llm_perf_%Y%m%d_%H%M%S_%f")
    raw = ROOT/"results/raw"/key
    processed = ROOT/"results/processed"/key
    raw.mkdir()
    processed.mkdir()
    print("Run:", key, flush=True)
    start = clock()
    tokenizer, model = load()
    load_s = clock()-start
    ids = tokenizer(PROMPT,return_tensors="pt").input_ids.to("cuda:0")
    revision = json.loads((ROOT/"docs/model_revision.json").read_text())["revision"]
    metadata = dict(run_id=key, timestamp=now.isoformat(), model=MODEL_ID, revision=revision,
                    gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                    transformers=transformers.__version__, prompt=PROMPT, limit=LIMIT,
                    input_ids=ids[0].tolist(), load_s=load_s)
    (raw/"metadata.json").write_text(json.dumps(metadata,indent=2))
    rows = []
    # Balance early/late positions without retaining the INT8 copy in baseline.
    for block, mode in enumerate(("baseline","int8","int8","baseline")):
        gc.collect()
        group = measure_block(model,ids,mode,block)
        rows.extend(group)
        (raw/f"block_{block}.json").write_text(json.dumps(group,indent=2))
        print(f"Block {block+1}: {mode}, 2 warmups + 5 measured runs verified", flush=True)

    base, quant = [summarize(rows,mode) for mode in ("baseline","int8")]
    extra = quant["codes_bytes"] + quant["scales_bytes"]
    if quant["model_bytes"]-base["model_bytes"] != extra:
        raise RuntimeError("Storage increase does not match codes and scales")
    with (processed/"summary.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=base.keys())
        writer.writeheader()
        writer.writerows([base,quant])
    measured = [r for r in rows if not r["warmup"]]
    distinct = len({tuple(r["token_ids"]) for r in measured})
    lines = [f"{MODEL_ID} | {metadata['gpu']} | batch 1, greedy",
             f"Run {key} | 10 measured runs/mode, 4 warmups/mode",
             f"Prompt: {PROMPT}",
             "20 tokens/run = 1 prefill + 19 cached steps | medians except peak",
             "Metric                                  Baseline          INT8"]
    for label, field, factor, digits in [
        ("Quantized output layers","layers",1,0),
        ("Native CUDA calls/run","kernel_calls",1,0),
        ("First token (ms)","median_ttft_ms",1,3),
        ("Decode (ms/token)","median_decode_ms_per_token",1,3),
        ("Decode (tokens/s)","median_decode_tokens_s",1,3),
        ("Tied FP32 weight (MiB)","tied_fp32_bytes",MIB,3),
        ("Added INT8 codes (MiB)","codes_bytes",MIB,3),
        ("Added scales (MiB)","scales_bytes",MIB,3),
        ("Unique model storage (MiB)","model_bytes",MIB,3),
        ("Peak PyTorch allocated (MiB)","max_peak_bytes",MIB,3)]:
        lines.append(f"{label:<35}{base[field]/factor:>13.{digits}f}{quant[field]/factor:>14.{digits}f}")
    lines += [f"FP32 embedding retained | added model storage: {extra/MIB:.3f} MiB",
              f"Distinct token sequences across measured runs: {distinct}",
              "Equal lengths and custom kernel counts: PASS"]
    text = "\n".join(lines)
    (processed/"comparison.txt").write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
