"""Download only the approved public SmolLM2 files and verify their upstream digests."""
from pathlib import Path
import hashlib
import json
import urllib.request
import shutil

root = Path(__file__).resolve().parents[1]
folder = root/"models/SmolLM2-135M"
folder.mkdir(parents=True, exist_ok=True)
manifest = root/"docs/model_revision.json"
name = "HuggingFaceTB/SmolLM2-135M"
files = ("config.json","generation_config.json","tokenizer_config.json",
         "special_tokens_map.json","tokenizer.json","model.safetensors")
if not manifest.exists():
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{name}?blobs=true",timeout=45) as res:
        info = json.load(res)
    items = {x["rfilename"]:x for x in info["siblings"] if x["rfilename"] in files}
    if not set(files).issubset(items):
        raise RuntimeError(f"Missing: {set(files)-set(items)}")
    manifest.write_text(json.dumps(dict(model=name,revision=info["sha"],files=items),indent=2))
data = json.loads(manifest.read_text())
assert data["model"] == name
print(name,data["revision"],flush=True)
for filename in files:
    entry = data["files"][filename]
    dest = folder/filename
    temp = dest.with_suffix(dest.suffix+".part")
    if not dest.exists():
        url = f"https://huggingface.co/{name}/resolve/{data['revision']}/{filename}?download=true"
        with urllib.request.urlopen(url,timeout=120) as response, temp.open("wb") as output:
            shutil.copyfileobj(response,output,1024*1024)
    src = dest if dest.exists() else temp
    size = src.stat().st_size
    if "lfs" in entry:
        digest = hashlib.sha256()
        expected = entry["lfs"]["sha256"]
    else:
        digest = hashlib.sha1(f"blob {size}\0".encode())
        expected = entry["blobId"]
    with src.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            digest.update(block)
    if size != entry["size"] or digest.hexdigest() != expected:
        raise ValueError(f"Digest/size mismatch for {filename}")
    if src != dest:
        temp.rename(dest)
    print(filename,size,digest.hexdigest(),"PASS",flush=True)
