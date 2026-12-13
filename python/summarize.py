"""Validate a complete QGEMV run and derive summary rows from raw samples."""
import csv
import json
import math
import statistics as stats
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
run = sys.argv[1]
raw = root / "results/raw" / run
meta = json.loads((raw / "metadata.json").read_text(encoding="utf-8-sig"))
with (raw / "samples.csv").open(newline="") as f:
    records = list(csv.DictReader(f))
shapes = {(s, s) for s in (256, 512, 1024, 2048, 4096, 8192)}
shapes.update([(127,129), (513,1025), (1025,4097), (1536,576), (576,1536)])
configs = {("Sequential","cpu",1), ("OpenMP","cpu",meta["team"])}
for scope in ("resident", "transfers"):
    configs.update([("Basic",scope,256), ("Optimized",scope,128), ("Fused",scope,128)])
configs.update(("Optimized","resident",t) for t in (64,256,512))
pending = {(m,n,*cfg) for m,n in shapes for cfg in configs}
medians = {}
count = 0
for r in records:
    m, n, t = (int(r[k]) for k in ("rows","cols","threads"))
    method, scope = r["method"], r["scope"]
    key = (m,n,method,scope,t)
    pending.remove(key)  # Reject duplicates and unexpected configurations.
    values = list(map(float,r.pop("samples_ms").split("|")))
    if len(values) != (101 if scope == "resident" else 21) or not all(
            math.isfinite(v) and v > 0 for v in values):
        raise ValueError(f"Bad samples for {key}")
    count += len(values)
    size = int(r["weight_bytes"])
    if size != (m*n+4*m if method == "Fused" else 4*m*n) or r["status"] != "PASS":
        raise ValueError(f"Storage or verification failure for {key}")
    latency = stats.median(values)
    medians[key] = latency
    r.update(run_id=run, timestamp=meta["timestamp"], gpu=meta["gpu"], cpu=meta["cpu"],
             samples=len(values), median_ms=latency, mean_ms=stats.mean(values),
             sd_ms=stats.pstdev(values), reduction_pct=100*(1-size/(4*m*n)),
             logical_GB_s=(size+4*(m+n))/(latency*1e6) if scope!="transfers" else "",
             equivalent_GFLOP_s=2*m*n/(latency*1e6))
if pending:
    raise ValueError(f"Missing rows: {pending}")

for r in records:
    m,n = int(r["rows"]),int(r["cols"])
    cpu = medians[m,n,"Sequential","cpu",1]
    scope = r["scope"]
    r["vs_serial"] = cpu/r["median_ms"]
    r["vs_optimized128"] = (medians[m,n,"Optimized",scope,128]/r["median_ms"]
                             if scope != "cpu" else "")
    r["vs_basic"] = (medians[m,n,"Basic",scope,256]/r["median_ms"]
                     if scope != "cpu" else "")

out = root / "results/processed" / run
out.mkdir(exist_ok=True,parents=True)
with (out/"summary.csv").open("x",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)
lines = [f"QGEMV | {run} | {meta['gpu']}",
         f"{len(shapes)} shapes | {len(records)} configurations | {count} timed samples | PASS",
         "4096 x 4096 | median ms | CPU wall clock and CUDA event kernel times",
         "Method       Threads  CPU/kernel  With copies    MiB   Max impl err    Check"]
subset = [r for r in records if r["rows"]==r["cols"]=="4096"]
for r in subset:
    if r["scope"]=="transfers" or (r["method"]=="Optimized" and r["threads"]!="128"):
        continue
    name = r["method"]
    full = next((f"{s['median_ms']:.5f}" for s in subset
                 if s["method"]==name and s["scope"]=="transfers"),"-")
    lines.append(f"{name+' '+r['precision']:<17}{r['threads']:>3} {r['median_ms']:>11.5f}"
                 f"{full:>13} {int(r['weight_bytes'])/2**20:>7.3f}"
                 f"{float(r['implementation_max_abs']):>15.3e}     {r['status']}")
q = next(r for r in subset if r["method"]=="Fused" and r["scope"]=="resident")
lines += ["With copies = weights + input upload, kernel, output download (wall clock).",
          "MiB = logical weights incl. scales. INT8 kernel checked vs rebuilt weights.",
          f"INT8 vs optimized FP32 resident: {q['vs_optimized128']:.2f}x | "
          f"INT8 vs original relative L2: {float(q['overall_relative_l2']):.3%}"]
text = "\n".join(lines)
(out/"comparison.txt").write_text(text+"\n",encoding="utf-8")
print(text)
