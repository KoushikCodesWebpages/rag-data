"""
Step 1: Collect a balanced 300+ job GitHub Actions build-failure dataset
across diverse open-source repositories, with repository caps to prevent skew
and a code-diff verified ground-truth subset.

Usage:
    uv run python -m src.collect_dataset --target-per-cat 65 --max-per-repo 18
"""

import argparse
import io
import json
import os
import re
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = [
    "Testing",
    "Compilation",
    "Environment/Configuration",
    "Quality",
    "GitHub Issues",
]

# 30 diverse active open-source repos across Python, Java, JS/TS, Go, Rust, C++
DEFAULT_REPOS = [
    # Python
    "pytest-dev/pytest",
    "pallets/flask",
    "tiangolo/fastapi",
    "psf/requests",
    "scikit-learn/scikit-learn",
    "pydantic/pydantic",
    "encode/httpx",
    "astral-sh/ruff",
    # TypeScript / JavaScript
    "vitejs/vite",
    "facebook/jest",
    "eslint/eslint",
    "prettier/prettier",
    "vercel/next.js",
    "axios/axios",
    # Java
    "spring-projects/spring-boot",
    "junit-team/junit5",
    "google/guava",
    "apache/maven",
    "remkop/picocli",
    "apache/kafka",
    # Go
    "gin-gonic/gin",
    "cli/cli",
    "prometheus/prometheus",
    "hashicorp/terraform",
    "etcd-io/etcd",
    # Rust / C++
    "serde-rs/serde",
    "tokio-rs/tokio",
    "clap-rs/clap",
    "nlohmann/json",
    "fmtlib/fmt",
]

# High-precision regex signatures for initial root-cause categorization
# (used alongside step names & job names; exported for manual verification + code-diff audit)
CATEGORY_PATTERNS: dict[str, list[re.Pattern]] = {
    "Testing": [
        re.compile(r"\b(FAILED|AssertionError|AssertionFailedError|ExpectationError)\b", re.I),
        re.compile(r"\b(\d+ failed|tests? failed|pytest|junit|jest|vitest|go test|cargo test)\b", re.I),
        re.compile(r"\b(FAIL\s+[\w/\.\-]+|Failures:\s*\d+|Errors:\s*\d+)\b"),
    ],
    "Compilation": [
        re.compile(r"\b(error\[E\d+\]|SyntaxError|TypeError:.*TS\d+|TS\d{4}:|cannot find symbol)\b"),
        re.compile(r"\b(compilation failed|compile error|build failed|undefined reference|linker command failed)\b", re.I),
        re.compile(r"\b(error: cannot find|error: expected|javac|tsc\b.*error|cargo build|gcc: error|clang: error)\b", re.I),
    ],
    "Quality": [
        re.compile(r"\b(eslint|flake8|ruff|black|isort|mypy|pylint|checkstyle|spotbugs|pmd|clippy|golangci-lint|prettier)\b", re.I),
        re.compile(r"\b(lint|formatting check|code style|style violation|would reformat|typecheck failed)\b", re.I),
    ],
    "Environment/Configuration": [
        re.compile(r"\b(ModuleNotFoundError|ImportError|Cannot find module|ENOENT|npm ERR!|pip.*Could not find|DependencyResolutionException)\b", re.I),
        re.compile(r"\b(permission denied|command not found|No space left on device|CUDA|docker|Dockerfile|YAML|workflow.*invalid|missing.*secret|env var)\b", re.I),
        re.compile(r"\b(version mismatch|unsupported python|unsupported node|incompatible version|poetry|gradle.*daemon)\b", re.I),
    ],
    "GitHub Issues": [
        re.compile(r"\b(The operation was canceled|runner has received a shutdown signal|lost communication with the server)\b", re.I),
        re.compile(r"\b(rate limit exceeded|API rate limit|502 Bad Gateway|503 Service Unavailable|504 Gateway|ETIMEDOUT|ECONNRESET|socket hang up)\b", re.I),
        re.compile(r"\b(Resource not accessible by integration|actions/checkout.*failed|unable to access 'https://github\.com|GitHub Actions.*timeout)\b", re.I),
    ],
}

ERROR_LINE_RE = re.compile(
    r"(error|fail|exception|traceback|fatal|panic|assert|cannot find|not found|denied|timeout|canceled|rate limit|violation|lint|TS\d{4}|E\d{4})",
    re.I,
)


class GitHubClient:
    def __init__(self, token: str):
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "ci-rag-diagnosis-benchmark/0.1",
            }
        )

    def get(self, url: str, params: dict | None = None, stream: bool = False) -> requests.Response | None:
        for attempt in range(4):
            resp = self.session.get(url, params=params, timeout=30, stream=stream)
            if resp.status_code == 200:
                return resp
            if resp.status_code in (403, 429):
                remaining = resp.headers.get("X-RateLimit-Remaining")
                reset = resp.headers.get("X-RateLimit-Reset")
                if remaining == "0" and reset:
                    wait_s = max(int(reset) - int(time.time()) + 2, 5)
                    print(f"[RateLimit] Sleeping {wait_s}s until reset...")
                    time.sleep(min(wait_s, 120))
                    continue
                time.sleep(2 ** attempt)
                continue
            if resp.status_code in (404, 410, 422):
                return None
            time.sleep(1.5 * (attempt + 1))
        return None


def extract_failure_window(raw_log: str, max_chars: int = 4000) -> str:
    """Extract focused high-signal diagnostic window around error/failure lines."""
    lines = raw_log.splitlines()
    # Strip GitHub Actions ISO timestamps at line start
    cleaned = [re.sub(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z\s*", "", ln) for ln in lines]
    hit_indices = [i for i, ln in enumerate(cleaned) if ERROR_LINE_RE.search(ln)]

    if not hit_indices:
        # Fallback: take the tail of the log
        window = "\n".join(cleaned[-80:])
        return window[-max_chars:]

    # Focus around the last cluster of error lines (where failure actually occurs)
    selected_idx: set[int] = set()
    for idx in hit_indices[-18:]:
        for j in range(max(0, idx - 4), min(len(cleaned), idx + 6)):
            selected_idx.add(j)

    window_lines = [cleaned[i] for i in sorted(selected_idx)]
    window = "\n".join(window_lines)
    if len(window) > max_chars:
        window = window[-max_chars:]
    return window


def classify_failure(job_name: str, failed_step: str, log_window: str) -> tuple[str | None, float]:
    """Classify into one of the 5 categories using step/job/log signals.
    Returns (category, confidence_score). Returns (None, 0.0) if ambiguous.
    """
    scores: dict[str, float] = {c: 0.0 for c in CATEGORIES}
    header_text = f"{job_name} {failed_step}".lower()

    # Step/job name priors
    if any(k in header_text for k in ("lint", "style", "format", "checkstyle", "mypy", "clippy", "ruff", "eslint", "prettier", "flake8")):
        scores["Quality"] += 2.5
    if any(k in header_text for k in ("test", "pytest", "junit", "jest", "spec", "e2e", "unit")):
        scores["Testing"] += 1.5
    if any(k in header_text for k in ("build", "compile", "typecheck", "tsc", "cargo check")):
        scores["Compilation"] += 1.5
    if any(k in header_text for k in ("setup", "install", "docker", "env", "deps", "cache", "checkout")):
        scores["Environment/Configuration"] += 1.5

    for cat, patterns in CATEGORY_PATTERNS.items():
        for pat in patterns:
            matches = pat.findall(log_window)
            if matches:
                scores[cat] += min(len(matches), 4) * 1.2

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_cat, top_score = ranked[0]
    second_score = ranked[1][1]
    if top_score < 2.0:
        return None, 0.0
    margin = (top_score - second_score) / max(top_score, 1e-6)
    if margin < 0.20:
        return None, margin
    return top_cat, round(margin, 3)


def fetch_commit_metadata(gh: GitHubClient, repo: str, sha: str) -> dict[str, Any]:
    resp = gh.get(f"https://api.github.com/repos/{repo}/commits/{sha}")
    if not resp:
        return {"sha": sha, "message": "", "files": []}
    data = resp.json()
    files = []
    for f in data.get("files", [])[:25]:
        files.append(
            {
                "filename": f.get("filename", ""),
                "status": f.get("status", ""),
                "additions": f.get("additions", 0),
                "deletions": f.get("deletions", 0),
                "patch": (f.get("patch") or "")[:1200],
            }
        )
    return {
        "sha": sha,
        "message": (data.get("commit", {}).get("message") or "")[:600],
        "author_date": data.get("commit", {}).get("author", {}).get("date", ""),
        "files": files,
    }


def find_fixing_commit_diff(
    gh: GitHubClient, repo: str, branch: str, workflow_id: int, failed_created_at: str, failed_sha: str
) -> dict[str, Any] | None:
    """Find the first subsequent successful run on the same branch & workflow
    and fetch the compare diff (failed_sha...fixed_sha) for code-diff ground-truth verification."""
    resp = gh.get(
        f"https://api.github.com/repos/{repo}/actions/workflows/{workflow_id}/runs",
        params={"branch": branch, "status": "success", "per_page": 10},
    )
    if not resp:
        return None
    runs = resp.json().get("workflow_runs", [])
    later_success = [r for r in runs if r.get("created_at", "") > failed_created_at and r.get("head_sha") != failed_sha]
    if not later_success:
        return None
    # Earliest success after the failure
    later_success.sort(key=lambda r: r.get("created_at", ""))
    fix_run = later_success[0]
    fix_sha = fix_run.get("head_sha")
    comp = gh.get(f"https://api.github.com/repos/{repo}/compare/{failed_sha}...{fix_sha}")
    if not comp:
        return None
    cdata = comp.json()
    if cdata.get("total_commits", 0) == 0 or cdata.get("total_commits", 99) > 5:
        return None
    changed_files = [
        {
            "filename": f.get("filename", ""),
            "status": f.get("status", ""),
            "patch": (f.get("patch") or "")[:1500],
        }
        for f in cdata.get("files", [])[:15]
    ]
    return {
        "fix_run_id": fix_run.get("id"),
        "fix_sha": fix_sha,
        "commits_between": cdata.get("total_commits", 0),
        "commit_messages": [c.get("commit", {}).get("message", "")[:300] for c in cdata.get("commits", [])],
        "changed_files": changed_files,
    }


def collect(target_per_cat: int, max_per_repo: int, max_runs_per_repo: int, target_diff_subset: int) -> None:
    token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if not token:
        raise SystemExit(
            "ERROR: GITHUB_TOKEN not set. Copy experiments/.env.example to experiments/.env "
            "and add your GitHub Personal Access Token."
        )

    gh = GitHubClient(token)
    out_path = DATA_DIR / "dataset_jobs.jsonl"
    existing_job_ids: set[int] = set()
    cat_counts: Counter = Counter()
    repo_counts: Counter = Counter()
    diff_verified_count = 0

    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                existing_job_ids.add(rec["job_id"])
                cat_counts[rec["category"]] += 1
                repo_counts[rec["repo"]] += 1
                if rec.get("fixing_diff"):
                    diff_verified_count += 1
        print(f"Resuming with {len(existing_job_ids)} existing jobs: {dict(cat_counts)}")

    def all_targets_met() -> bool:
        return all(cat_counts[c] >= target_per_cat for c in CATEGORIES)

    with out_path.open("a", encoding="utf-8") as fout:
        for repo in tqdm(DEFAULT_REPOS, desc="Repositories"):
            if all_targets_met():
                break
            if repo_counts[repo] >= max_per_repo:
                continue

            runs_resp = gh.get(
                f"https://api.github.com/repos/{repo}/actions/runs",
                params={"status": "failure", "per_page": min(max_runs_per_repo, 100)},
            )
            if not runs_resp:
                continue
            runs = runs_resp.json().get("workflow_runs", [])

            for run in runs:
                if all_targets_met() or repo_counts[repo] >= max_per_repo:
                    break
                run_id = run["id"]
                jobs_resp = gh.get(f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/jobs", params={"per_page": 30})
                if not jobs_resp:
                    continue
                failed_jobs = [j for j in jobs_resp.json().get("jobs", []) if j.get("conclusion") == "failure"]

                for job in failed_jobs[:2]:  # max 2 jobs per workflow incident
                    if all_targets_met() or repo_counts[repo] >= max_per_repo:
                        break
                    job_id = job["id"]
                    if job_id in existing_job_ids:
                        continue

                    log_resp = gh.get(f"https://api.github.com/repos/{repo}/actions/jobs/{job_id}/logs")
                    if not log_resp or not log_resp.text:
                        continue

                    failed_steps = [s.get("name", "") for s in job.get("steps", []) if s.get("conclusion") == "failure"]
                    failed_step_str = failed_steps[0] if failed_steps else ""
                    log_window = extract_failure_window(log_resp.text, max_chars=4000)

                    cat, conf = classify_failure(job.get("name", ""), failed_step_str, log_window)
                    if not cat or cat_counts[cat] >= target_per_cat:
                        continue

                    commit_meta = fetch_commit_metadata(gh, repo, run.get("head_sha", ""))
                    fixing_diff = None
                    if diff_verified_count < target_diff_subset and run.get("head_branch"):
                        fixing_diff = find_fixing_commit_diff(
                            gh,
                            repo,
                            run["head_branch"],
                            run["workflow_id"],
                            run["created_at"],
                            run.get("head_sha", ""),
                        )
                        if fixing_diff:
                            diff_verified_count += 1

                    record = {
                        "job_id": job_id,
                        "run_id": run_id,
                        "workflow_id": run.get("workflow_id"),
                        "workflow_name": run.get("name", ""),
                        "repo": repo,
                        "branch": run.get("head_branch", ""),
                        "created_at": run.get("created_at", ""),
                        "job_name": job.get("name", ""),
                        "failed_step": failed_step_str,
                        "log_window": log_window,
                        "commit": commit_meta,
                        "fixing_diff": fixing_diff,
                        "category": cat,
                        "label_confidence": conf,
                        "html_url": job.get("html_url", ""),
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fout.flush()

                    existing_job_ids.add(job_id)
                    cat_counts[cat] += 1
                    repo_counts[repo] += 1

    print("\n=== Collection Summary ===")
    print(f"Total jobs: {len(existing_job_ids)}")
    print(f"Unique repos: {len(repo_counts)}")
    print(f"Category counts: {dict(cat_counts)}")
    print(f"Code-diff verified subset: {diff_verified_count}")
    print(f"Saved to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-per-cat", type=int, default=65, help="Target jobs per category (65 * 5 = 325)")
    parser.add_argument("--max-per-repo", type=int, default=18, help="Cap jobs per repo to avoid corpus skew")
    parser.add_argument("--max-runs-per-repo", type=int, default=50, help="Failed runs to inspect per repo")
    parser.add_argument("--target-diff-subset", type=int, default=75, help="Target code-diff verified jobs")
    args = parser.parse_args()
    collect(args.target_per_cat, args.max_per_repo, args.max_runs_per_repo, args.target_diff_subset)
