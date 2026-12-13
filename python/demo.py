"""Live classroom run. Every number comes from this invocation."""
import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path
import statistics
import subprocess
import sys
import textwrap

root = Path(__file__).resolve().parents[1]
exe = root / "build/release/qgemv.exe"


def invoke(folder, tag, *command):
    result = subprocess.run(command, cwd=root, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    (folder / (tag+".txt")).write_text(result.stdout,encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"{tag} failed with exit {result.returncode}\n{result.stdout}")
    return result.stdout


def demo(folder, fast):
    print("="*72)
    print("QGEMV  |  Quantized CUDA GEMV for LLM Token Generation")
    print("="*72)
    info = invoke(folder,"device",exe,"--device-info").splitlines()
    gpu = next(line[3:].strip() for line in info if line.startswith("GPU "))
    cc = next(line.split()[-1] for line in info if line.startswith("Compute capability"))
    print(f" 1. GPU DEVICE INFORMATION     {gpu}  |  CC {cc}")
    example = invoke(folder,"cpu",exe,"--cpu-test").splitlines()[0]
    print(" 2. MATRIX-VECTOR PRODUCT      "+example)
    path = folder/"live.csv"
    invoke(folder,"benchmark",exe,"--classroom",path,"16")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows)!=11 or any(r["status"]!="PASS" for r in rows):
        raise RuntimeError("Incomplete classroom benchmark")
    def entry(method, scope):
        candidates = [r for r in rows if r["method"]==method and r["scope"]==scope
                      and (method!="Optimized" or r["threads"]=="128")]
        if len(candidates)!=1:
            raise RuntimeError(f"Missing or duplicate measurement for {method}")
        r = candidates[0]
        return r, statistics.median(map(float,r["samples_ms"].split("|")))

    serial, a = entry("Sequential","cpu")
    parallel, b = entry("OpenMP","cpu")
    basic, c = entry("Basic","resident")
    opt, d = entry("Optimized","resident")
    fused, e = entry("Fused","resident")
    print(f"    {serial['rows']} x {serial['cols']} | medians | CPU wall time and resident GPU kernels")
    print(f" 3. SEQUENTIAL CPU GEMV        {a:9.5f} ms  |  FP32")
    print(f" 4. OPENMP PARALLEL GEMV       {b:9.5f} ms  |  {parallel['threads']} threads")
    print(f" 5. BASIC CUDA GEMV            {c:9.5f} ms  |  one thread per row")
    print(f" 6. OPTIMIZED CUDA GEMV        {d:9.5f} ms  |  shared reduction")
    codes = invoke(folder,"quantization",exe,"--int8-check")
    example_codes = next(line.split("[",1)[1] for line in codes.splitlines()
                         if line.startswith("Signed INT8"))
    print(f" 7. INT8 QUANTIZATION          Example codes [{example_codes}")
    print(f" 8. QUANTIZED CUDA GEMV        {e:9.5f} ms  |  fused INT8")
    print(f" 9. PERFORMANCE COMPARISON     OpenMP vs serial {a/b:.2f}x | INT8 vs FP32 GPU {d/e:.2f}x")
    print("    GPU with copies (ms)       "+"  ".join(
        f"{m} {entry(m,'transfers')[1]:.3f}" for m in ["Basic","Optimized","Fused"]))
    fp, q = [int(r["weight_bytes"]) for r in (opt,fused)]
    print(f"10. MEMORY AND ACCURACY        {fp/2**20:.3f} to {q/2**20:.3f} MiB weights incl. scales")
    print(f"    INT8 relative L2 vs original {float(fused['overall_relative_l2']):.3%}"
          f" | max kernel error {float(fused['implementation_max_abs']):.2e}")
    print("11. LLM TOKEN GENERATION       Offline greedy decode on CUDA")
    record = folder/"generation.json"
    invoke(folder,"inference",sys.executable,root/"python/generate.py","--mode","int8",
           "--prompt","Once upon a time, in a small village","--max-new-tokens",
           "12" if fast else "20","--output",record)
    r = json.loads(record.read_text(encoding="utf-8"))
    if not (r["kernel_calls"] == r["generated"]-1 > 0 and r["layers"]==1):
        raise RuntimeError("Incorrect number of native launches")
    print(f"    {r['model']} | INT8 output only | FP32 embedding retained")
    print(textwrap.fill(r["prompt"]+r["text"],width=76,initial_indent="    ",subsequent_indent="    "))
    print(f"    {r['generated']} new tokens | {r['kernel_calls']} custom calls | {r['decode_tokens_s']:.2f} decode tokens/s")
    print("12. FINAL VERIFICATION STATUS  PASS | CPU, CUDA, INT8 and live LLM checks")
    print("    Optional INT4, FP16, cuBLAS and warp shuffle are not implemented.")
    print("="*72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast",action="store_true")
    args = parser.parse_args()
    folder = root/"evidence/logs"/datetime.now().strftime("demo_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    os.environ.update(HF_HUB_OFFLINE="1",HF_HUB_DISABLE_PROGRESS_BARS="1",PYTHONUTF8="1")
    demo(folder,args.fast)
