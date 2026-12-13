"""Build the report figures from two pinned and validated experimental exports."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1] / "results"
parser = argparse.ArgumentParser()
parser.add_argument("--gemv", default="20261213_135238_459")
parser.add_argument("--llm", default="llm_perf_20261213_142057_741106")
args = parser.parse_args()
dest = root/"figures"
dest.mkdir(exist_ok=True)


def read(key):
    with (root/"processed"/key/"summary.csv").open(newline="") as f:
        return list(csv.DictReader(f))


rows = read(args.gemv)
llm = {r["mode"]:r for r in read(args.llm)}
if len(rows)!=121 or any(r["status"]!="PASS" or r["run_id"]!=args.gemv for r in rows):
    raise ValueError("Expected a complete, verified GEMV run")
data = {(int(r["rows"]),int(r["cols"]),r["method"],r["scope"],int(r["threads"])):r
        for r in rows}
if len(data)!=len(rows):
    raise ValueError("Duplicate configurations")
team = next(int(r["threads"]) for r in rows if r["method"]=="OpenMP")
methods = ["Sequential","OpenMP","Basic","Optimized","Fused"]
workers = dict(zip(methods,[1,team,256,128,128]))
names = ["Sequential",f"OpenMP ({team})","Basic CUDA","Optimized FP32","Fused INT8"]
sizes = sorted({k[0] for k in data if k[0]==k[1]})
shapes = [(s,s) for s in sizes] + sorted({k[:2] for k in data if k[0]!=k[1]})
x = np.arange(len(sizes))
ink, teal, blue, orange, gray = "#172e46","#00766f","#2462a4","#b94e17","#536778"
colors = [ink,"#7951a0",orange,blue,teal]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":ink,
    "axes.labelcolor":ink,"xtick.color":gray,"ytick.color":gray,"axes.axisbelow":True,
    "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
    "axes.edgecolor":"#bdcbd5","axes.labelpad":8,"legend.frameon":False,
    "xtick.major.size":0,"ytick.major.size":0,"axes.titleweight":"bold"})
plots = []


def value(shape, method, field="median_ms", scope=None, threads=None):
    scope = scope or ("cpu" if method in methods[:2] else "resident")
    v = float(data[*shape,method,scope,threads or workers[method]][field])
    if not np.isfinite(v):
        raise ValueError((shape,method,field))
    return v


def series(method, field="median_ms"):
    return np.array([value((s,s),method,field) for s in sizes])


def page(title, subtitle, llm_page=False):
    fig = plt.figure(figsize=(10,6), facecolor="white")
    fig.text(.055,.932,f"QGEMV    /    {len(plots)+1:02d}     {'MODEL INFERENCE' if llm_page else 'GEMV EXPERIMENTS'}",
             size=10,weight="bold",color=teal)
    fig.text(.055,.855,title,weight="bold",size=20)
    fig.text(.055,.798,subtitle,size=11,color=gray)
    source = args.llm if llm_page else args.gemv
    fig.text(.055,.033,f"RTX 4500 Ada    /    Core i9-14900KF     •     Release     •     Run {source}",size=9,color=gray)
    return fig


def axes(fig, rect=(.108,.195,.84,.51), grid="y"):
    ax = fig.add_axes(rect)
    ax.grid(axis=grid,color="#e0e8ed",lw=.85)
    return ax


def finish(fig, filename):
    path = dest/(filename+".png")
    fig.savefig(path,dpi=300,metadata={"Title":fig.texts[1].get_text()})
    plt.close(fig)
    with Image.open(path) as im:
        if im.size!=(3000,1800) or min(im.info["dpi"])<299:
            raise ValueError(path)
        im.verify()
    plots.append(path)
    print(f"PASS   {path.name}   3000 x 1800   300 DPI")


def lines(ax, indices):
    ax.set_yscale("log")
    for i in indices:
        ax.plot(x,series(methods[i]),marker="os^D."[i],lw=2.3,ms=10 if i==4 else 6,
                color=colors[i],label=names[i],linestyle="--" if i==4 else "-")
    ax.set_xticks(x,sizes)
    ax.set_xlabel("Square matrix dimension N")
    ax.set_ylabel("Median latency (ms, log scale)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}"))
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),ncol=len(indices),
              borderaxespad=0,fontsize=9.5,columnspacing=1.3)
    ax.margins(y=.13)


fig = page("CPU latency with and without OpenMP",
           f"FP32 row-major GEMV   /   {team} OpenMP threads, static scheduling   /   21 timed calls per point")
ax = axes(fig)
lines(ax,[0,1])
for j,ratio in enumerate(series("OpenMP","vs_serial")):
    ax.annotate(f"{ratio:.2f}×",(j,series("OpenMP")[j]),xytext=(0,-17),
                textcoords="offset points",ha="center",color=colors[1],size=10)
ax.set_ylim(bottom=series("OpenMP").min()*.28)
fig.text(.108,.087,"Labels show sequential time divided by OpenMP time.",size=10,color=gray)
finish(fig,"01_cpu_parallelism")

fig = page("CPU and GPU latency at 4096 × 4096",
           "Wall-clock medians include data copies for CUDA. Diamonds show resident kernel time.")
ax = axes(fig,(.215,.19,.71,.54),"x")
for i,method in enumerate(methods):
    t = value((4096,4096),method,scope="cpu" if i<2 else "transfers")
    ax.barh(4-i,t,color=colors[i],height=.52)
    ax.text(t+.13,4-i,f"{t:.3f}",va="center",weight="bold")
    if i>=2:
        k = value((4096,4096),method)
        ax.scatter(k,4-i,marker="D",s=67,facecolor="white",edgecolor=ink,zorder=3,clip_on=False)
        ax.text(k+.19,4-i,f"{k:.3f}",va="center",size=9,color="white",weight="bold")
ax.set_yticks(range(5),names[::-1])
ax.set_xlim(-.24,14)
ax.set_xlabel("Median latency (ms)")
fig.text(.055,.073,"Copies include weights, scales where applicable, input and output. Packing is excluded.",size=10,color=gray)
finish(fig,"02_cpu_gpu_latency")

fig = page("CUDA latency before and after row reduction",
           "Basic FP32 uses one thread per row. Optimized FP32 uses a 128-thread block per row.")
ax = axes(fig)
lines(ax,[2,3])
fig.text(.108,.077,"Resident weights   /   101 launches per point   /   CUDA event timing",size=10,color=gray)
finish(fig,"03_cuda_optimization")

fig = page("Latency across six square matrix sizes",
           "CPU wall time and resident CUDA event time   /   Transfers excluded   /   Lower is faster")
ax = axes(fig)
lines(ax,range(5))
fig.text(.108,.077,"The optimized FP32 and fused INT8 curves overlap at several small sizes.",size=10,color=gray)
finish(fig,"04_matrix_scalability")

fig = page("Logical weight storage by precision",
           "INT8 includes one FP32 scale per row. Bars show the largest three square workloads.")
ax = axes(fig,(.11,.19,.84,.51))
for k,method in enumerate(["Optimized","Fused"]):
    bars = ax.bar(np.arange(3)+(k-.5)*.36,series(method,"weight_bytes")[-3:]/2**20,
                  width=.34,color=[blue,teal][k],label=["FP32","INT8 + scales"][k])
    ax.bar_label(bars,fmt="%.3f",padding=5,fontsize=10)
ax.set_xticks(range(3),[f"{n} × {n}" for n in sizes[-3:]])
ax.set_ylabel("Weight storage (MiB)")
ax.margins(y=.14)
ax.legend(loc="upper left",ncol=2)
fig.text(.11,.085,"These sizes exclude activations, runtime buffers and any retained FP32 copies.",size=10,color=gray)
finish(fig,"05_weight_memory")

fig = page("When does INT8 reduce kernel latency?",
           "Resident CUDA medians   /   128 threads per block   /   Speedup above 1× favors INT8")
ax = axes(fig,(.19,.14,.49,.555),"x")
ax.set_xscale("log")
ax.set_xticks([.004,.01,.03,.1,.3,1],[".004",".01",".03",".1",".3","1"])
ax.set_xlim(.003,1.25)
ax.set_xlabel("Median latency (ms, log scale)")
ax.set_yticks(range(len(shapes)),[f"{m} × {n}" for m,n in shapes])
ax.set_ylim(len(shapes)-.5,-.5)
ax.axhline(len(sizes)-.5,color="#c7d0d9",lw=1)
for j,shape in enumerate(shapes):
    a,b = [value(shape,k) for k in ("Optimized","Fused")]
    ax.plot([a,b],[j,j],color="#97abba",lw=2)
    ax.scatter(a,j,s=65,facecolor="white",edgecolor=blue,lw=2,zorder=3)
    ax.scatter(b,j,s=25,color=teal,zorder=4)
    for pos,val,c in [(1.16,f"{a:.5f}",blue),(1.34,f"{b:.5f}",teal),
                      (1.55,f"{a/b:.2f}×",orange if a<b else ink)]:
        ax.text(pos,j,val,ha="right",va="center",color=c,size=10,transform=ax.get_yaxis_transform())
for pos,label,c in [(1.16,"FP32",blue),(1.34,"INT8",teal),(1.55,"Speedup",ink)]:
    ax.text(pos,1.04,label,ha="right",transform=ax.transAxes,weight="bold",color=c,size=10)
ax.text(0,1.04,"○  FP32",transform=ax.transAxes,color=blue,weight="bold")
ax.text(.22,1.04,"●  INT8",transform=ax.transAxes,color=teal,weight="bold")
finish(fig,"06_quantized_latency")

fig = page("Quantization and implementation error",
           "Relative L2 error on the output vector   /   Each comparison uses an independent CPU reference")
ax = axes(fig)
for field,c,label,marker in [("quantization_relative_l2",orange,"Reconstructed vs original weights","o"),
                             ("implementation_relative_l2",teal,"INT8 CUDA vs reconstructed reference","s")]:
    ax.semilogy(x,series("Fused",field),color=c,marker=marker,label=label,lw=2.4)
ax.set_xticks(x,sizes)
ax.set_xlabel("Square matrix dimension N")
ax.set_ylabel("Relative L2 error (log scale)")
ax.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=2,fontsize=10)
ax.margins(y=.12)
fig.text(.108,.077,"Both CPU references accumulate in FP64. Smaller values indicate closer agreement.",size=10,color=gray)
finish(fig,"07_numerical_accuracy")

fig = page("Block size and optimized FP32 latency",
           "Resident CUDA kernel   /   Cells show median microseconds   /   Darker cells are slower within a row")
ax = fig.add_axes([.19,.20,.745,.51])
threads = [64,128,256,512]
lat = np.array([[1000*value((n,n),"Optimized",threads=t) for t in threads] for n in sizes])
ratios = lat/lat.min(axis=1,keepdims=True)
ax.imshow(ratios,cmap="Blues",aspect="auto",vmin=.92,vmax=ratios.max())
for (j,k),v in np.ndenumerate(lat):
    ax.text(k,j,f"{v:.3f}",ha="center",va="center",color="white" if ratios[j,k]>1.34 else ink,
            weight="bold" if ratios[j,k]==1 else "normal")
ax.set_xticks(range(4),threads)
ax.set_yticks(x,[f"{n} × {n}" for n in sizes])
ax.set_xlabel("Threads per block")
fig.text(.19,.078,"Bold values mark the minimum in each row. Color encodes the ratio to that minimum.",size=10,color=gray)
finish(fig,"08_block_size")

trials = [r for path in sorted((root/"raw"/args.llm).glob("block_*.json"))
          for r in json.loads(path.read_text()) if not r["warmup"]]
fig = page("SmolLM2-135M decoding throughput",
           "Each dot is one measured run. The vertical mark shows the median across ten runs per mode.",True)
ax = axes(fig,(.225,.25,.69,.435),"x")
for i,mode in enumerate(["int8","baseline"]):
    samples = sorted(r["decode_tokens_s"] for r in trials if r["mode"]==mode)
    mid = float(llm[mode]["median_decode_tokens_s"])
    if len(samples)!=int(llm[mode]["runs"]) or not np.isclose(mid,np.median(samples)):
        raise ValueError("LLM sample mismatch")
    c = [teal,blue][i]
    ax.scatter(samples, i+np.array([0,.1,-.1,.2,-.2]*2), s=68,color=c,
               edgecolor="white",lw=.8,zorder=3)
    ax.vlines(mid,i-.31,i+.31,color=ink,lw=2)
    ax.text(mid,i+.39,f"{mid:.3f}",ha="center",color=c,weight="bold")
ax.set_yticks([0,1],["INT8 output layer","FP32 baseline"])
ax.set_ylim(-.47,1.66)
ax.margins(x=.09)
ax.set_xlabel("Cached decode throughput (tokens/s)")
fig.text(.055,.13,"One repeated prompt   /   19 cached steps per run   /   First token excluded",color=gray,size=10)
fig.text(.055,.084,"The INT8 path retains the tied FP32 weight and adds one quantized output projection.",color=gray,size=10)
finish(fig,"09_llm_throughput")

# A small index for visual inspection. Report figures remain separate originals.
overview = Image.new("RGB",(1860,1140),"#d8e1e7")
for idx,path in enumerate(plots):
    with Image.open(path) as image:
        overview.paste(image.resize((600,360), Image.Resampling.LANCZOS),
                       (10+620*(idx%3),10+380*(idx//3)))
overview.save(dest/"overview.png")
print(f"{len(plots)} report figures verified | GEMV {args.gemv} | LLM {args.llm}")

