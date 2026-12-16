"""
Build a unified, repository-balanced 300+ job CI build-failure benchmark from:
  1. JetBrains-Research/lca-ci-builds-repair (GitHub Actions failures WITH verified fixing code diffs)
  2. LogChunks (80 multi-language open-source repositories with human-annotated failure reason spans)

Outputs:
  data/dataset_jobs.jsonl          (balanced benchmark, 300+ jobs, repo-capped)
  data/benchmark_manifest.json     (full stats: repos, languages, categories, diff-verified count)

Usage:
  uv run python -m src.build_benchmark --target-per-cat 65 --max-per-repo 15
"""

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from src.collect_dataset import CATEGORIES, CATEGORY_PATTERNS, extract_failure_window

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_HF_DIR = DATA_DIR / "raw_hf"

# Expanded high-precision patterns covering Python, JS/TS, Java, C++, Go, Ruby, Rust, CI infra
EXTRA_PATTERNS: dict[str, list[re.Pattern]] = {
    "Testing": [
        re.compile(r"\b(test[s]? failed|failing tests?|assertion|expected .* got|rspec|mocha|karma|phpunit|ctest|unittest|nose|doctest)\b", re.I),
        re.compile(r"\b(\d+ failing|FAILED \(failures=|Tests run:.*\bFailures: [1-9]|not ok \d+)\b", re.I),
    ],
    "Compilation": [
        re.compile(r"\b(error: |fatal error:|undefined reference|ld returned 1|make\[\d+\]: \*\*\*|cmake error|syntaxerror|parse error|indentationerror)\b", re.I),
        re.compile(r"\b(build failed|compilation terminated|cannot find symbol|incompatible types|tsc|mypy.*error|cargo.*error\[E)\b", re.I),
    ],
    "Quality": [
        re.compile(r"\b(flake8|ruff|black|isort|pylint|eslint|jshint|tslint|prettier|rubocop|checkstyle|spotbugs|pmd|clippy|gofmt|golangci-lint|stylelint|pycodestyle|pep8)\b", re.I),
        re.compile(r"\b(code quality|style check|lint|formatting|reformat|would be reformatted|trailing whitespace|line too long|unused import)\b", re.I),
    ],
    "Environment/Configuration": [
        re.compile(r"\b(ModuleNotFoundError|ImportError|No module named|Cannot find module|ENOENT|npm ERR!|pip.*error|Could not find a version|bundle install|gem.*error)\b", re.I),
        re.compile(r"\b(command not found|No such file or directory|Permission denied|No space left|dependency|requirements|setup\.py|pyproject\.toml|Dockerfile|yaml|config)\b", re.I),
    ],
    "GitHub Issues": [
        re.compile(r"\b(timeout|timed out|exceeded the maximum|no output has been received|canceled|cancelled|shutdown signal|rate limit)\b", re.I),
        re.compile(r"\b(502|503|504|ETIMEDOUT|ECONNRESET|ECONNREFUSED|socket hang up|Connection timed out|Could not resolve host|TLS|SSL|network|download.*failed|curl: \(\d+\))\b", re.I),
    ],
}


def classify_record(title_ctx: str, log_text: str, diff_text: str = "") -> tuple[str | None, float]:
    scores: dict[str, float] = {c: 0.0 for c in CATEGORIES}
    ctx_l = title_ctx.lower()

    if any(k in ctx_l for k in ("quality", "lint", "style", "format", "ruff", "flake", "black", "eslint", "checkstyle")):
        scores["Quality"] += 3.0
    if any(k in ctx_l for k in ("test", "pytest", "unit", "spec", "jest")):
        scores["Testing"] += 1.5
    if any(k in ctx_l for k in ("build", "compile", "dist", "package")):
        scores["Compilation"] += 1.2
    if any(k in ctx_l for k in ("setup", "env", "install", "docker", "dep")):
        scores["Environment/Configuration"] += 1.5

    for cat in CATEGORIES:
        for pat in CATEGORY_PATTERNS[cat] + EXTRA_PATTERNS[cat]:
            m = pat.findall(log_text)
            if m:
                scores[cat] += min(len(m), 5) * 1.1

    # Diff-based corroboration (when verified fixing code diff exists)
    if diff_text:
        if re.search(r"(\.github/workflows|requirements|pyproject\.toml|setup\.py|setup\.cfg|Dockerfile|package\.json)", diff_text):
            scores["Environment/Configuration"] += 1.2
        if re.search(r"(test_|_test\.py|/tests/)", diff_text):
            scores["Testing"] += 1.0

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_cat, top_sc = ranked[0]
    sec_sc = ranked[1][1]
    if top_sc < 1.5:
        return None, 0.0
    margin = (top_sc - sec_sc) / max(top_sc, 1e-6)
    return top_cat, round(margin, 3)


def stable_int_id(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16)


def load_lca_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_shas: set[str] = set()

    for fname in ("lca_default.parquet", "lca_old.parquet"):
        p = RAW_HF_DIR / fname
        if not p.exists():
            continue
        tbl = pq.read_table(p)
        cols = tbl.to_pylist()
        for row in cols:
            repo = f"{row.get('repo_owner', '')}/{row.get('repo_name', '')}".strip("/")
            sha_fail = str(row.get("sha_fail") or row.get("id"))
            dedup_key = f"{repo}:{sha_fail}:{row.get('workflow_name', '')}"
            if dedup_key in seen_shas:
                continue
            seen_shas.add(dedup_key)

            logs_list = row.get("logs") or []
            if isinstance(logs_list, str):
                raw_log = logs_list
                failed_step = ""
            elif isinstance(logs_list, list) and logs_list:
                failed_step = str(logs_list[-1].get("step_name", ""))
                raw_log = "\n".join(
                    f"=== {entry.get('step_name', '')} ===\n{entry.get('log', '')}" for entry in logs_list[-3:]
                )
            else:
                continue

            log_window = extract_failure_window(raw_log, max_chars=4000)
            diff_text = str(row.get("diff") or "")
            wf_name = str(row.get("workflow_name") or "")
            cat, conf = classify_record(f"{wf_name} {failed_step}", log_window, diff_text)
            if not cat:
                continue

            changed_files = row.get("changed_files") or []
            if isinstance(changed_files, str):
                changed_files = [changed_files]

            job_id = stable_int_id(f"lca:{dedup_key}")
            run_id = stable_int_id(f"lca_run:{repo}:{sha_fail}")

            records.append(
                {
                    "job_id": job_id,
                    "run_id": run_id,
                    "source": "lca-ci-builds-repair",
                    "language": str(row.get("language") or "python"),
                    "repo": repo,
                    "workflow_name": wf_name,
                    "job_name": wf_name,
                    "failed_step": failed_step,
                    "created_at": str(row.get("commit_date") or ""),
                    "log_window": log_window,
                    "commit": {
                        "sha": sha_fail,
                        "message": f"Workflow: {wf_name} ({row.get('workflow_path', '')})",
                        "files": [{"filename": str(fn), "patch": ""} for fn in changed_files[:15]],
                    },
                    "fixing_diff": {
                        "fix_sha": str(row.get("sha_success") or ""),
                        "diff": diff_text[:3000],
                        "changed_files": [str(fn) for fn in changed_files[:15]],
                    },
                    "category": cat,
                    "label_confidence": conf,
                    "html_url": str(row.get("commit_link") or ""),
                }
            )
    return records


def load_logchunks_records() -> list[dict[str, Any]]:
    lc_zip = RAW_HF_DIR / "LogChunks.zip"
    if not lc_zip.exists():
        return []

    records: list[dict[str, Any]] = []
    with zipfile.ZipFile(lc_zip) as z:
        all_names = set(z.namelist())
        reason_files = [
            n
            for n in z.namelist()
            if n.startswith("LogChunks/build-failure-reason/") and n.endswith(".xml") and "/._" not in n
        ]
        # Build map of log_relpath -> annotated failure chunk
        annotated: dict[str, tuple[str, str]] = {}
        for rf in reason_files:
            try:
                root = ET.fromstring(z.read(rf))
            except ET.ParseError:
                continue
            for ex in root.findall("Example"):
                log_el = ex.find("Log")
                chunk_el = ex.find("Chunk")
                kw_el = ex.find("Keywords")
                if log_el is not None and log_el.text:
                    rel = log_el.text.strip().lstrip("/")
                    annotated[rel] = (
                        (chunk_el.text or "").strip() if chunk_el is not None else "",
                        (kw_el.text or "").strip() if kw_el is not None else "",
                    )

        log_files = [
            n
            for n in z.namelist()
            if n.startswith("LogChunks/logs/") and n.endswith(".log") and "/failed/" in n and "/._" not in n
        ]

        for lf in log_files:
            # Format: LogChunks/logs/<Lang>/<owner>@<repo>/failed/<id>.log
            rel = lf[len("LogChunks/logs/"):]
            parts = rel.split("/")
            if len(parts) < 4:
                continue
            lang = parts[0]
            repo = parts[1].replace("@", "/")
            build_num = Path(parts[-1]).stem

            raw_log = z.read(lf).decode("utf-8", errors="replace")
            if len(raw_log.strip()) < 80:
                continue

            ann_chunk, ann_kw = annotated.get(rel, ("", ""))
            log_window = extract_failure_window(raw_log, max_chars=3600)
            if ann_chunk:
                # Prepend human-annotated failure reason span so signal is preserved
                log_window = f"[Annotated Failure Span]\n{ann_chunk[:1200]}\n\n[Log Window]\n{log_window[:2600]}"

            cat, conf = classify_record(f"{lang} {ann_kw}", ann_chunk + "\n" + log_window)
            if not cat:
                continue

            job_id = stable_int_id(f"logchunks:{rel}")
            run_id = stable_int_id(f"logchunks_run:{repo}:{build_num}")
            records.append(
                {
                    "job_id": job_id,
                    "run_id": run_id,
                    "source": "logchunks",
                    "language": lang,
                    "repo": repo,
                    "workflow_name": f"{lang} CI Build",
                    "job_name": f"{lang} CI ({build_num})",
                    "failed_step": ann_kw[:80] if ann_kw else "CI Build",
                    "created_at": "",
                    "log_window": log_window,
                    "commit": {"sha": build_num, "message": "", "files": []},
                    "fixing_diff": None,
                    "category": cat,
                    "label_confidence": conf,
                    "html_url": "",
                }
            )
    return records


def main(target_per_cat: int, max_per_repo: int) -> None:
    lca = load_lca_records()
    lc = load_logchunks_records()
    print(f"Loaded candidates: LCA-CI-Builds-Repair={len(lca)} (all diff-verified), LogChunks={len(lc)}")

    # Prioritize diff-verified LCA records first, then highest label_confidence LogChunks records
    all_candidates = sorted(
        lca + lc,
        key=lambda r: (1 if r.get("fixing_diff") else 0, r.get("label_confidence", 0.0)),
        reverse=True,
    )

    selected: list[dict[str, Any]] = []
    cat_counts: Counter = Counter()
    repo_counts: Counter = Counter()

    # Pass 1: Strict repo cap + balanced category target
    for rec in all_candidates:
        c = rec["category"]
        repo = rec["repo"]
        if cat_counts[c] >= target_per_cat:
            continue
        if repo_counts[repo] >= max_per_repo:
            continue
        selected.append(rec)
        cat_counts[c] += 1
        repo_counts[repo] += 1

    # Pass 2: If any category is still slightly below target, allow up to max_per_repo + 8 for underrepresented categories
    for rec in all_candidates:
        if rec in selected:
            continue
        c = rec["category"]
        repo = rec["repo"]
        if cat_counts[c] >= target_per_cat:
            continue
        if repo_counts[repo] >= max_per_repo + 8:
            continue
        selected.append(rec)
        cat_counts[c] += 1
        repo_counts[repo] += 1

    out_path = DATA_DIR / "dataset_jobs.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for rec in selected:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    diff_n = sum(1 for r in selected if r.get("fixing_diff"))
    unique_runs = len({r["run_id"] for r in selected})
    langs = Counter(r.get("language", "unknown") for r in selected)
    sources = Counter(r.get("source", "unknown") for r in selected)

    manifest = {
        "total_jobs": len(selected),
        "unique_incidents": unique_runs,
        "unique_repos": len(repo_counts),
        "diff_verified_jobs": diff_n,
        "category_counts": dict(cat_counts),
        "source_counts": dict(sources),
        "language_counts": dict(langs.most_common(15)),
        "top_5_repos": repo_counts.most_common(5),
    }
    (DATA_DIR / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== Unified Benchmark Summary ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-per-cat", type=int, default=65)
    parser.add_argument("--max-per-repo", type=int, default=15)
    args = parser.parse_args()
    main(args.target_per_cat, args.max_per_repo)
