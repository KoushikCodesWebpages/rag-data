"""
Step 3: Evaluate B1, B2, P1, P2, P3 across multiple Gemini/Gemma models and
repeated runs with smooth RPM rate-limiting and per-model JSONL checkpointing.
(P4 Evidence-Quality Gated RAG is derived exactly from B1 + P3 in analyze.py
across the full threshold sweep tau in [0.40, 0.85], avoiding redundant API calls.)

Usage:
    uv run python -m src.evaluate \
        --model gemini-3.5-flash-lite \
        --configs B1 B2 P1 P2 P3 \
        --runs 1 \
        --index-tag balanced \
        --rpm 14 \
        --workers 4
"""

import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from tqdm import tqdm

from src.retrievers import RetrievalEngine

load_dotenv()
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = DATA_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

VALID_CATEGORIES = {
    "Testing",
    "Compilation",
    "Environment/Configuration",
    "Quality",
    "GitHub Issues",
    "Abstain",
}

SYSTEM_PROMPT = """You are an automated Continuous Integration (CI) build-failure diagnosis assistant.
Classify the CI build failure into EXACTLY ONE of the following root-cause categories:
- Testing: unit/integration/e2e test assertion failures or test suite errors
- Compilation: syntax errors, type errors, build/linker/compiler failures
- Environment/Configuration: missing dependencies, wrong runtime/tool versions, permissions, Docker/YAML/env setup issues
- Quality: linting, formatting, style, or static analysis checks (e.g., eslint, ruff, mypy, checkstyle, clippy)
- GitHub Issues: runner shutdowns, cancellations, network/API rate limits, 502/503/504 gateway, timeouts, or checkout/download failures
- Abstain: if the provided evidence is ambiguous, noisy, contradictory, or insufficient to confidently determine a single root cause

Important: If external retrieved snippets are provided, evaluate whether they corroborate the failure log. If the retrieved snippets conflict with or do not clearly support the failure log, prefer "Abstain" rather than guessing.

Respond strictly as valid JSON with no markdown fences:
{"category": "<one of the 6 labels above>", "confidence": <0.0 to 1.0>, "rationale": "<one concise sentence>"}
"""


class RateLimiter:
    def __init__(self, rpm: float):
        self.interval = 60.0 / max(rpm, 1.0)
        self.lock = threading.Lock()
        self.next_slot = time.monotonic()

    def acquire(self) -> None:
        with self.lock:
            now = time.monotonic()
            wait = self.next_slot - now
            if wait > 0:
                self.next_slot += self.interval
            else:
                self.next_slot = now + self.interval
                wait = 0.0
        if wait > 0:
            time.sleep(wait)


def build_prompt(rec: dict[str, Any], chunks: list[dict[str, Any]], max_chars: int = 8000) -> str:
    commit = rec.get("commit") or {}
    changed_files = ", ".join(f.get("filename", "") for f in (commit.get("files") or [])[:12])

    parts = [
        f"Repository: {rec['repo']} ({rec.get('language', 'unknown')})",
        f"Workflow: {rec.get('workflow_name', '')} | Job: {rec.get('job_name', '')} | Failed Step: {rec.get('failed_step', '')}",
        f"Triggering Commit Message: {(commit.get('message') or '')[:300]}",
        f"Changed Files: {changed_files}",
        "\n=== BUILD FAILURE LOG WINDOW ===",
        (rec.get("log_window") or "")[:3600],
    ]

    if chunks:
        parts.append("\n=== RETRIEVED REPOSITORY EVIDENCE ===")
        budget = max_chars - sum(len(p) for p in parts) - 200
        per_chunk = max(budget // len(chunks), 300)
        for i, ch in enumerate(chunks, start=1):
            parts.append(f"\n[Snippet {i} | repo={ch['repo']} | type={ch['chunk_type']}]\n{ch['text'][:per_chunk]}")

    prompt = "\n".join(parts)
    return prompt[:max_chars]


def parse_llm_json(raw_text: str) -> tuple[str, float, str]:
    text = (raw_text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return "Abstain", 0.0, "Malformed JSON output"
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return "Abstain", 0.0, "Malformed JSON output"

    cat = str(obj.get("category", "Abstain")).strip()
    if cat not in VALID_CATEGORIES:
        lower_map = {c.lower(): c for c in VALID_CATEGORIES}
        cat = lower_map.get(cat.lower(), "Abstain")
    try:
        conf = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    rationale = str(obj.get("rationale", ""))[:300]
    return cat, conf, rationale


def call_gemini(
    client: genai.Client, model: str, prompt: str, limiter: RateLimiter, temperature: float = 0.15
) -> tuple[str, float, bool]:
    """Call Gemini via google-genai Interactions API. Returns (text, latency_s, quota_exhausted)."""
    for attempt in range(5):
        limiter.acquire()
        t0 = time.perf_counter()
        try:
            interaction = client.interactions.create(
                model=model,
                input=prompt,
                system_instruction=SYSTEM_PROMPT,
                generation_config={"temperature": temperature, "max_output_tokens": 1024},
                store=False,
            )
            elapsed = time.perf_counter() - t0
            return (interaction.output_text or ""), round(elapsed, 4), False
        except Exception as e:
            err_s = str(e)
            if "PerDay" in err_s or "RPD" in err_s:
                return "", 0.0, True
            wait_s = min(10 * (attempt + 1), 60) if ("429" in err_s or "RESOURCE_EXHAUSTED" in err_s) else min(2 ** attempt * 2, 30)
            time.sleep(wait_s)
    return '{"category": "Abstain", "confidence": 0.0, "rationale": "API failure"}', 0.0, False


def run_eval(
    dataset_path: Path,
    index_tag: str,
    model: str,
    configs: list[str],
    runs: int,
    rpm: float,
    workers: int,
    limit: int | None,
) -> None:
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        if os.getenv("GEMINI_API_KEY_1"):
            os.environ["GEMINI_API_KEY"] = os.environ["GEMINI_API_KEY_1"]
        else:
            raise SystemExit("ERROR: GEMINI_API_KEY not set in .env.")

    records = [json.loads(ln) for ln in dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if limit:
        records = records[:limit]

    engine = RetrievalEngine(DATA_DIR / "index" / index_tag)
    safe_model = model.replace("/", "_")
    out_path = RESULTS_DIR / f"predictions_{index_tag}_{safe_model}.jsonl"

    completed_keys: set[tuple[str, int, int]] = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                completed_keys.add((r["config"], int(r["run_idx"]), int(r["job_id"])))
        print(f"[{model}] Resuming from {len(completed_keys)} completed predictions in {out_path.name}")

    # Precompute retrieval + P3 evidence quality once per job
    retrieval_cache: dict[tuple[str, int], Any] = {}
    p3_quality: dict[int, float] = {}
    for rec in records:
        p3_ret = engine.retrieve("P3", rec, top_k=5)
        p3_quality[rec["job_id"]] = p3_ret.evidence_quality
        retrieval_cache[("P3", rec["job_id"])] = p3_ret

    for cfg in configs:
        if cfg == "P3":
            continue
        for rec in records:
            retrieval_cache[(cfg, rec["job_id"])] = engine.retrieve(cfg, rec, top_k=5)

    tasks: list[tuple[str, int, dict[str, Any]]] = []
    for run_idx in range(1, runs + 1):
        for cfg in configs:
            for rec in records:
                if (cfg, run_idx, rec["job_id"]) not in completed_keys:
                    tasks.append((cfg, run_idx, rec))

    print(f"[{model}] Pending API calls: {len(tasks)} (rpm={rpm}, workers={workers})")
    if not tasks:
        print(f"[{model}] All tasks already completed!")
        return

    limiter = RateLimiter(rpm)
    write_lock = threading.Lock()
    stop_event = threading.Event()
    thread_local = threading.local()

    def get_client() -> genai.Client:
        if not hasattr(thread_local, "client"):
            thread_local.client = genai.Client()
        return thread_local.client

    def process_one(task: tuple[str, int, dict[str, Any]]) -> dict[str, Any] | None:
        if stop_event.is_set():
            return None
        cfg, run_idx, rec = task
        ret = retrieval_cache[(cfg, rec["job_id"])]
        prompt = build_prompt(rec, ret.chunks, max_chars=8000)
        raw_out, latency_s, quota_hit = call_gemini(get_client(), model, prompt, limiter, temperature=0.15)
        if quota_hit:
            stop_event.set()
            return None
        pred_cat, pred_conf, rationale = parse_llm_json(raw_out)
        return {
            "model": model,
            "config": cfg,
            "index_tag": index_tag,
            "run_idx": run_idx,
            "job_id": rec["job_id"],
            "run_id": rec["run_id"],
            "repo": rec["repo"],
            "language": rec.get("language", ""),
            "true_category": rec["category"],
            "has_fixing_diff": bool(rec.get("fixing_diff")),
            "pred_category": pred_cat,
            "abstained": pred_cat == "Abstain",
            "correct": pred_cat == rec["category"],
            "confidence": pred_conf,
            "rationale": rationale,
            "latency_s": latency_s,
            "evidence_quality": p3_quality[rec["job_id"]],
            "retrieved_repos": [c["repo"] for c in ret.chunks],
        }

    with out_path.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(process_one, t) for t in tasks]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=model):
                row = fut.result()
                if row is not None:
                    with write_lock:
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fout.flush()

    if stop_event.is_set():
        print(f"[{model}] Stopped early due to daily quota limit; progress safely checkpointed.")
    else:
        print(f"[{model}] Evaluation complete! Saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "dataset_jobs.jsonl")
    parser.add_argument("--index-tag", type=str, default="balanced")
    parser.add_argument("--model", type=str, default="gemini-3.5-flash-lite")
    parser.add_argument("--configs", nargs="+", default=["B1", "B2", "P1", "P2", "P3"])
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--rpm", type=float, default=14.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run_eval(args.dataset, args.index_tag, args.model, args.configs, args.runs, args.rpm, args.workers, args.limit)
