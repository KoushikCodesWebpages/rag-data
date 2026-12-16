import io
import json
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw_hf"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# 1. JetBrains-Research/lca-ci-builds-repair (default + old)
for name, url in [
    ("lca_default.parquet", "https://huggingface.co/datasets/JetBrains-Research/lca-ci-builds-repair/resolve/main/data/python/test-00000-of-00001.parquet"),
    ("lca_old.parquet", "https://huggingface.co/datasets/JetBrains-Research/lca-ci-builds-repair/resolve/main/old/python/test-00000-of-00001.parquet"),
]:
    p = DATA_DIR / name
    if not p.exists():
        print("Downloading", name)
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        p.write_bytes(r.content)
    t = pq.read_table(p)
    print(name, "rows:", t.num_rows, "cols:", t.column_names)
    row0 = {c: str(t[c][0].as_py())[:120] for c in ["id", "repo_owner", "repo_name", "workflow_name", "diff", "logs"]}
    print("  sample0:", row0)

# 2. LogChunks.zip
lc_zip = DATA_DIR / "LogChunks.zip"
if not lc_zip.exists():
    print("Downloading LogChunks.zip")
    r = requests.get(
        "https://huggingface.co/datasets/test-authoring/logchunks-build-failure-reason-span/resolve/main/logchunks/raw/LogChunks.zip",
        timeout=60,
    )
    r.raise_for_status()
    lc_zip.write_bytes(r.content)

with zipfile.ZipFile(lc_zip) as z:
    names = z.namelist()
    print("LogChunks.zip entries:", len(names), "sample:", names[:10])
