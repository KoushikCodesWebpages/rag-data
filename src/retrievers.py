"""
Retrieval strategies B1, B2, P1, P2, P3, and P4 (Evidence-Quality Gated RAG).
Guarantees zero same-run / same-job leakage across all retrieval configurations.
"""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DIAGNOSTIC_SIG_RE = re.compile(
    r"(error|exception|traceback|assertion|failed|cannot find|undefined|lint|mypy|eslint|timeout|rate limit|TS\d{4}|E\d{4})",
    re.I,
)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_./:-]+", text.lower())


@dataclass
class RetrievalResult:
    config: str
    chunks: list[dict[str, Any]] = field(default_factory=list)
    evidence_quality: float = 0.0
    gated_fallback: bool = False
    diagnostics: dict[str, Any] = field(default_factory=dict)


class RetrievalEngine:
    def __init__(self, index_prefix: Path):
        self.faiss_index = faiss.read_index(f"{index_prefix}.faiss")
        with open(f"{index_prefix}_meta.pkl", "rb") as f:
            meta = pickle.load(f)
        self.chunks: list[dict[str, Any]] = meta["chunks"]
        self.bm25 = meta["bm25"]
        self.encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def _is_leaked(self, chunk: dict[str, Any], rec: dict[str, Any]) -> bool:
        return chunk["run_id"] == rec["run_id"] or chunk["job_id"] == rec["job_id"]

    def _dense_search(self, query_text: str, rec: dict[str, Any], top_n: int = 25) -> list[tuple[int, float]]:
        q_emb = self.encoder.encode([query_text], normalize_embeddings=True).astype("float32")
        scores, idxs = self.faiss_index.search(q_emb, min(top_n + 10, len(self.chunks)))
        results = []
        for idx, sc in zip(idxs[0], scores[0]):
            if idx < 0:
                continue
            if self._is_leaked(self.chunks[idx], rec):
                continue
            results.append((int(idx), float(sc)))
            if len(results) >= top_n:
                break
        return results

    def _bm25_search(self, query_text: str, rec: dict[str, Any], top_n: int = 25) -> list[tuple[int, float]]:
        q_toks = tokenize(query_text)
        scores = self.bm25.get_scores(q_toks)
        order = np.argsort(scores)[::-1]
        results = []
        for idx in order:
            if self._is_leaked(self.chunks[int(idx)], rec):
                continue
            results.append((int(idx), float(scores[idx])))
            if len(results) >= top_n:
                break
        return results

    def _rrf_fuse(
        self,
        dense: list[tuple[int, float]],
        lexical: list[tuple[int, float]],
        k_rrf: int = 60,
        top_n: int = 20,
    ) -> list[tuple[int, float]]:
        fused: dict[int, float] = {}
        for rank, (idx, _) in enumerate(dense, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k_rrf + rank)
        for rank, (idx, _) in enumerate(lexical, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k_rrf + rank)
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_n]

    def _rerank_hard_negative_aware(
        self,
        candidates: list[tuple[int, float]],
        dense_map: dict[int, float],
        rec: dict[str, Any],
        top_k: int = 5,
    ) -> list[tuple[int, float, float]]:
        """Hard-negative-aware diagnostic reranker (P3).
        Combines dense semantic similarity + diagnostic-signature match - CI boilerplate penalty.
        Returns list of (chunk_idx, rerank_score, dense_sim).
        """
        query_sigs = set(m.lower() for m in DIAGNOSTIC_SIG_RE.findall(rec.get("log_window", "")))
        scored = []
        for idx, _ in candidates:
            ch = self.chunks[idx]
            dense_sim = max(0.0, dense_map.get(idx, 0.0))
            ch_sigs = set(m.lower() for m in DIAGNOSTIC_SIG_RE.findall(ch["text"]))
            sig_overlap = (len(query_sigs & ch_sigs) / max(len(query_sigs), 1)) if query_sigs else 0.0
            bp_penalty = ch.get("boilerplate_ratio", 0.0)
            score = 0.60 * dense_sim + 0.25 * sig_overlap - 0.15 * bp_penalty
            scored.append((idx, score, dense_sim))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:top_k]

    def _compute_evidence_quality(self, ranked_items: list[tuple[int, float, float]], rec: dict[str, Any]) -> float:
        """Evidence Quality Score Q(E) in [0, 1] used by P4 (Evidence-Quality Gated RAG)."""
        if not ranked_items:
            return 0.0
        mean_dense = float(np.mean([max(0.0, min(1.0, d)) for _, _, d in ranked_items]))
        same_repo_ratio = float(
            np.mean([1.0 if self.chunks[idx]["repo"] == rec["repo"] else 0.0 for idx, _, _ in ranked_items])
        )
        mean_non_bp = float(
            np.mean([1.0 - self.chunks[idx].get("boilerplate_ratio", 0.0) for idx, _, _ in ranked_items])
        )
        q_score = 0.45 * mean_dense + 0.35 * same_repo_ratio + 0.20 * mean_non_bp
        return round(float(np.clip(q_score, 0.0, 1.0)), 4)

    def retrieve(self, config: str, rec: dict[str, Any], top_k: int = 5, gate_tau: float = 0.45) -> RetrievalResult:
        if config == "B1":
            return RetrievalResult(config="B1", chunks=[], evidence_quality=0.0, gated_fallback=False)

        base_query = f"{rec.get('job_name', '')} {rec.get('failed_step', '')}\n{rec.get('log_window', '')[:1500]}"

        if config == "B2":
            dense = self._dense_search(base_query, rec, top_n=top_k)
            picked = [self.chunks[idx] for idx, _ in dense]
            same_repo = sum(1 for c in picked if c["repo"] == rec["repo"])
            return RetrievalResult(
                config="B2",
                chunks=picked,
                diagnostics={"same_repo_chunks": same_repo, "repos": [c["repo"] for c in picked]},
            )

        if config == "P1":
            commit = rec.get("commit") or {}
            file_paths = " ".join(f.get("filename", "") for f in (commit.get("files") or [])[:15])
            p1_query = f"Commit: {commit.get('message', '')}\nFiles: {file_paths}\n{base_query}"
            dense = self._dense_search(p1_query, rec, top_n=20)
            changed_set = {f.get("filename", "") for f in (commit.get("files") or [])}
            rescored = []
            for idx, sim in dense:
                ch = self.chunks[idx]
                file_bonus = 0.15 if (changed_set & set(ch.get("filenames", []))) else 0.0
                repo_bonus = 0.10 if ch["repo"] == rec["repo"] else 0.0
                rescored.append((idx, sim + file_bonus + repo_bonus))
            rescored.sort(key=lambda kv: kv[1], reverse=True)
            picked = [self.chunks[idx] for idx, _ in rescored[:top_k]]
            return RetrievalResult(
                config="P1",
                chunks=picked,
                diagnostics={"same_repo_chunks": sum(1 for c in picked if c["repo"] == rec["repo"])},
            )

        # Shared hybrid retrieval for P2, P3, P4
        dense = self._dense_search(base_query, rec, top_n=25)
        lexical = self._bm25_search(base_query, rec, top_n=25)
        dense_map = dict(dense)
        fused = self._rrf_fuse(dense, lexical, k_rrf=60, top_n=20)

        if config == "P2":
            picked = [self.chunks[idx] for idx, _ in fused[:top_k]]
            return RetrievalResult(
                config="P2",
                chunks=picked,
                diagnostics={"same_repo_chunks": sum(1 for c in picked if c["repo"] == rec["repo"])},
            )

        reranked = self._rerank_hard_negative_aware(fused, dense_map, rec, top_k=top_k)
        picked = [self.chunks[idx] for idx, _, _ in reranked]
        q_score = self._compute_evidence_quality(reranked, rec)

        if config == "P3":
            return RetrievalResult(
                config="P3",
                chunks=picked,
                evidence_quality=q_score,
                diagnostics={"same_repo_chunks": sum(1 for c in picked if c["repo"] == rec["repo"])},
            )

        if config == "P4":
            # Evidence-Quality Gated RAG: fall back to log-only when Q(E) < gate_tau
            if q_score < gate_tau:
                return RetrievalResult(
                    config="P4",
                    chunks=[],
                    evidence_quality=q_score,
                    gated_fallback=True,
                    diagnostics={"gate_tau": gate_tau, "same_repo_chunks": 0},
                )
            return RetrievalResult(
                config="P4",
                chunks=picked,
                evidence_quality=q_score,
                gated_fallback=False,
                diagnostics={
                    "gate_tau": gate_tau,
                    "same_repo_chunks": sum(1 for c in picked if c["repo"] == rec["repo"]),
                },
            )

        raise ValueError(f"Unknown configuration: {config}")
