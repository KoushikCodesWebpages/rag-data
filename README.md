# CI Build-Failure Diagnosis Benchmark & Evidence-Quality Gated RAG (P4)

## Setup
1. Copy `.env.example` to `.env` and add your keys:
   - `GITHUB_TOKEN` (GitHub Personal Access Token, read-only public repo scope)
   - `GEMINI_API_KEY` (Google AI Studio API key)
2. Install dependencies:
   ```powershell
   uv sync
   ```

## Pipeline
1. **Collect balanced 300+ job dataset + code-diff verified subset**:
   ```powershell
   uv run python -m src.collect_dataset --target-per-cat 65 --max-per-repo 18 --target-diff-subset 75
   ```
2. **Build repository-balanced FAISS + BM25 index**:
   ```powershell
   uv run python -m src.build_index --max-chunks-per-repo 40 --tag balanced
   ```
3. **Run multi-LLM 3-run evaluation (B1–P3 + Evidence-Quality Gated RAG P4)**:
   ```powershell
   uv run python -m src.evaluate --models gemini-3.5-flash-lite gemini-3.8-flash --configs B1 B2 P1 P2 P3 P4 --runs 3 --index-tag balanced --gate-tau 0.45
   ```
4. **Analyze results, McNemar's tests & generate 300-DPI IEEE figures**:
   ```powershell
   uv run python -m src.analyze --index-tag balanced
   ```
