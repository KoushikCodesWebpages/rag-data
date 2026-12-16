"""
Step 2: Build repository-balanced (and optional skewed ablation) FAISS + BM25
retrieval indices from the collected dataset, with zero-leakage metadata tags.

Usage:
    uv run python -m src.build_index --max-chunks-per-repo 40
"""

import argparse
import json
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
INDEX_DIR = DATA_DIR / "index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

BOILERPLATE_RE = re.compile(
    r"(Run actions/checkout|Setting up|Fetching the repository|Getting Git version|"
    r"Cleaning up orphan processes|Post job cleanup|Complete job name|Current runner version|"
    r"Operating System|GITHUB_TOKEN Permissions|Prepare workflow directory)",
    re.I,
)


def compute_boilerplate_ratio(text: str) -> float:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 1.0
    bp = sum(1 for ln in lines if BOILERPLATE_RE.search(ln))
    return round(bp / len(lines), 4)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_./:-]+", text.lower())


def chunk_record(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Create repository/historical evidence chunks from a dataset record.
    Each chunk carries run_id and job_id so retrieval strictly excludes self-leakage.
    """
    chunks: list[dict[str, Any]] = []
    repo = rec["repo"]
    run_id = rec["run_id"]
    job_id = rec["job_id"]
    wf = rec.get("workflow_name", "")
    step = rec.get("failed_step", "")
    commit = rec.get("commit") or {}
    files = commit.get("files") or []

    # Chunk 1: Historical failure signature + workflow context
    log_excerpt = (rec.get("log_window") or "")[:1200]
    if log_excerpt.strip():
        txt = (
            f"Repository: {repo} | Workflow: {wf} | Failed Step: {step}\n"
            f"Log Evidence:\n{log_excerpt}"
        )
        chunks.append(
            {
                "chunk_id": f"{job_id}_log",
                "repo": repo,
                "run_id": run_id,
                "job_id": job_id,
                "chunk_type": "historical_log",
                "filenames": [f.get("filename", "") for f in files],
                "boilerplate_ratio": compute_boilerplate_ratio(txt),
                "text": txt,
            }
        )

    # Chunk 2: Commit metadata + changed files summary
    msg = (commit.get("message") or "").strip()
    file_list = ", ".join(f.get("filename", "") for f in files[:15])
    if msg or file_list:
        patch_snip = ""
        for f in files[:3]:
            if f.get("patch"):
                patch_snip += f"\n--- {f['filename']} ---\n{f['patch'][:500]}"
        txt = (
            f"Repository: {repo} | Commit: {commit.get('sha', '')[:10]}\n"
            f"Message: {msg}\nChanged files: {file_list}{patch_snip}"
        )
        chunks.append(
            {
                "chunk_id": f"{job_id}_commit",
                "repo": repo,
                "run_id": run_id,
                "job_id": job_id,
                "chunk_type": "commit_artifact",
                "filenames": [f.get("filename", "") for f in files],
                "boilerplate_ratio": compute_boilerplate_ratio(txt),
                "text": txt[:1500],
            }
        )

    return chunks


def build(dataset_path: Path, max_chunks_per_repo: int, tag: str) -> None:
    if not dataset_path.exists():
        raise SystemExit(f"Dataset not found at {dataset_path}. Run collect_dataset.py first.")

    records = [json.loads(ln) for ln in dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_chunks: list[dict[str, Any]] = []
    repo_chunk_counts: Counter = Counter()

    for rec in records:
        for ch in chunk_record(rec):
            if max_chunks_per_repo > 0 and repo_chunk_counts[ch["repo"]] >= max_chunks_per_repo:
                continue
            all_chunks.append(ch)
            repo_chunk_counts[ch["repo"]] += 1

    print(f"[{tag}] Indexing {len(all_chunks)} chunks across {len(repo_chunk_counts)} repositories...")
    top_repos = repo_chunk_counts.most_common(5)
    print(f"[{tag}] Top-5 repos by chunk count: {top_repos}")

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(embeddings)

    tokenized_corpus = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    out_prefix = INDEX_DIR / tag
    faiss.write_index(faiss_index, f"{out_prefix}.faiss")
    with open(f"{out_prefix}_meta.pkl", "wb") as f:
        pickle.dump({"chunks": all_chunks, "bm25": bm25}, f)

    print(f"[{tag}] Saved FAISS + BM25 index to {out_prefix}.faiss / {out_prefix}_meta.pkl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "dataset_jobs.jsonl")
    parser.add_argument("--max-chunks-per-repo", type=int, default=40, help="0 = uncapped")
    parser.add_argument("--tag", type=str, default="balanced", help="Index name tag (e.g., balanced)")
    args = parser.parse_args()
    build(args.dataset, args.max_chunks_per_repo, args.tag)
