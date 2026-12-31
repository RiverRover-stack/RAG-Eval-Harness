# STATUS

Current snapshot of the repository. Historical PR notes live in git log;
phased planning docs are archived under `docs/archive/`.

## Shipped on `main`
- **Retrieval & eval harness** (`src/rag_eval/retrieval/`, `eval/`, `runs/`):
  judge-free IR metrics with bootstrap CIs, URL-keyed gold labels,
  self-retrieval holdout, CI eval gate (`configs/ci.yaml`), and pinned
  ablation runs (`runs/_pinned/0000..0007`).
- **Generation & judging** (`src/rag_eval/rag/`, `providers/`):
  `v1-legacy` and `v2-cited` prompts, citation extraction (accepting
  `[n]`, `【n】`, and `【n†source】`), embedding-support groundedness with
  abstention, and RAGAS + 1–5 rubric judges (`groq`, `gemini`, `ollama`).
- **API & console** (`src/rag_eval/api/`, `frontend/`):
  FastAPI JSON/SSE endpoints (`/api/ask`, `/api/ask/stream`, `/api/feedback`,
  `/api/verdict`, `/api/suggestions`, `/api/runs`, `/api/health/ready`,
  `/api/stats`) plus the Next.js 15 static-export console wired into the
  4-stage `Dockerfile` and deployed on Render.

## Separate branches
- **`feat/prompt-v3-rich`**: `v3-cited-rich` prompt (partial answers and
  markdown structure) plus `configs/experiments/gen_deploy_v2.yaml` and
  `gen_deploy_v3.yaml` A/B configs. Committed, A/B not yet run live.
- **`chore/repo-cleanup`**: local clutter/worktree cleanup, removal of dead
  shims (`rag/retriever.py`, `eval/build_eval_set.py`, `literouter`),
  `Candidate` → `RetrievedRow` rename in `eval/runner.py`, and doc sync.

## Open items
- Run the Phase 8 generator A/B and the `v2-cited` vs. `v3-cited-rich`
  prompt A/B live.
- Update `docs/{PROJECT,ARCHITECTURE,DECISIONS,EXPERIMENTS}.md` when ready
  (not yet refreshed since the Phase 9 console & cleanup).
