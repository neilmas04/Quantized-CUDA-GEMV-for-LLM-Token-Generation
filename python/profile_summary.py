"""Summarize the actual Nsight Systems SQLite export and check against nsys stats."""
import csv
import sqlite3
import statistics
import sys
from pathlib import Path

folder = Path(sys.argv[1]).resolve()
def read(name):
    return (folder / name).read_text(encoding="utf-8-sig")

with sqlite3.connect((folder/"trace.sqlite").as_uri()+"?mode=ro", uri=True) as db:
    rows = db.execute("""
        SELECT s.value, k.gridX, k.blockX, k.registersPerThread,
               k.dynamicSharedMemory, k.end-k.start
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
        ORDER BY k.start
    """).fetchall()
stats = {}
for row in csv.reader(read("stats.txt").splitlines()):
    if row and row[-1].startswith("gemv_"):
        stats[row[-1]] = (int(row[2]), float(row[4]))
kernels = ["gemv_basic","gemv_optimized","gemv_int8"]
if read("verify.txt").count(" PASS") != 3:
    raise ValueError("Missing pre-profile correctness results")
lines = ["NVIDIA Nsight Systems | QGEMV 4096 x 4096 | CUDA trace",
         f"Run {folder.name} | {len(rows)} launches including warmups",
         "Kernel          Calls  Blocks  Threads  Reg/thread  Shared B/block  Median us"]
for name in kernels:
    samples = [r for r in rows if r[0] == name]
    configs = {r[1:5] for r in samples}
    if len(configs)!=1 or len(samples)!=21:
        raise ValueError(f"Unexpected trace for {name}")
    grid,block,regs,shared = configs.pop()
    ns = statistics.median(r[-1] for r in samples)
    if ns <= 0 or stats[name] != (len(samples),ns):
        raise ValueError("Profiler summary differs from trace")
    lines.append(f"{name:<16}{len(samples):>5}{grid:>8}{block:>9}{regs:>12}{shared:>16}{ns/1000:>11.3f}")
lines += ["Shared = dynamic shared memory. All outputs passed preflight.",
          "Trace medians include warmups. Use S08 for benchmark comparisons."]
if "ERR_NVGPUCTRPERM" in read("compute.txt"):
    lines.append("Nsight Compute: ERR_NVGPUCTRPERM | hardware counters unavailable")
text = "\n".join(lines)
(folder/"summary.txt").write_text(text+"\n",encoding="utf-8")
print(text)

