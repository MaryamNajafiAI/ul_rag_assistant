# UL RAG Assistant

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-176B70?style=flat-square)](requirements.txt)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-176B70?style=flat-square)](ul_rag/graph/graph.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-555?style=flat-square)](LICENSE)

Question answering over University of Limerick web content. A small LangGraph pipeline screens the
question, routes it, retrieves passages with hybrid search, re-ranks them with a cross-encoder and
answers only from what it retrieved, with numbered citations. It runs as a terminal chat, a Streamlit
app or a REST API, and ships with RAGAS and DeepEval evaluation.

## How it works

```mermaid
flowchart LR
    Q([Question]) --> S{Safety check}
    S -- crisis phrase --> E([Escalation message])
    S -- ok --> R[Router LLM<br/>query type, context size]
    R -- small talk / nonsense --> G
    R -- UL question --> H[Hybrid retrieval<br/>BM25 + dense, RRF]
    H --> X[Cross-encoder<br/>re-ranking]
    X --> G[Generator LLM<br/>grounded answer + citations]
    G --> A([Answer])
```

| Stage | What it does | Where |
|---|---|---|
| Crawl | Breadth-first crawl of `ul.ie` and `lero.ie` (and their subdomains) from a seed list: depth 3, at most 2,000 pages, 1 s between requests | `ul_rag/ingest/web.py` |
| Index | 200-word chunks with exact duplicates removed; normalised `all-MiniLM-L6-v2` embeddings and a BM25 index, saved together; Markdown and PDF folders can be added | `ul_rag/ingest/build_index.py` |
| Safety | Crisis phrases end the run with an escalation message before any LLM call | `ul_rag/graph/safety.py` |
| Route | An LLM classifies the question (programme or module, admin process, research, directions, people, general, small talk, nonsense) and picks how many passages to use (1 to 20) | `ul_rag/graph/router.py` |
| Retrieve | Dense and BM25 search each return 8× the final context size; results are merged with reciprocal-rank fusion (k = 60) and re-ranked by `ms-marco-MiniLM-L-6-v2` | `ul_rag/retrieval/` |
| Generate | `gpt-4o-mini` (configurable) at temperature 0.1 answers from the passages only, cites them as [1], [2] and ends with next steps | `ul_rag/llm/` |
| Memory | Each question carries the user's two previous questions, so follow-ups such as "who leads it?" resolve | `ul_rag/interfaces/chat_session.py` |

**Without an API key** the assistant still answers: the router falls back to a default plan and the
generator returns an extractive summary of the top passages. That keeps the retrieval stack testable
offline and the service up during an LLM outage.

## Quick start

The imports use the package name `ul_rag_assistant`, so keep that folder name when you clone.

```bash
git clone https://github.com/MaryamNajafiAI/ul_rag_assistant.git
cd ul_rag_assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # add OPENAI_API_KEY (optional, see above)

make crawl index              # crawl the seed pages, then build the hybrid index
make chat                     # terminal chat
```

| Interface | Command | Notes |
|---|---|---|
| Terminal chat | `make chat` | `--mode student\|staff` |
| One question | `make ask Q="When do spring exams start?"` | prints the router's plan |
| Streamlit | `make ui` | sources panel; each visitor can download their own conversation |
| REST API | `make api` | `POST /chat` and `GET /health` on port 8300 |

```bash
curl -s localhost:8300/chat -H 'Content-Type: application/json' \
  -d '{"question": "Where is the Lero research centre?", "mode": "student"}'
# {"session_id": "…", "answer": "…", "citations": [{"n": 1, "source": "https://…"}], "meta": {…}}
```

Send the returned `session_id` with the next request to keep the conversation's memory. Every
client gets its own session.

## Configuration

Settings come from `.env` in the repository root (see `.env.example`).

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | empty | Router, generator and evaluation judges |
| `GEN_MODEL` | `gpt-4o-mini` | Router and generator model |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Dense retrieval |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Re-ranking |
| `INDEX_PATH` | `storage/index/ul_index.pkl` | Index file |
| `EVAL_PATH` | `data/eval/ul_eval.jsonl` | Evaluation questions |
| `LOG_LEVEL` | `INFO` | Logging |

## Evaluation

Both scripts read a JSONL file with one `{"question": …, "ground_truth": …}` per line and write
per-question scores to an Excel file next to it.

| Command | Metrics |
|---|---|
| `make eval-ragas` | context precision, context recall, faithfulness, answer relevancy |
| `make eval-deepeval` | the RAG triad: answer relevancy, faithfulness, contextual relevancy (judge: `gpt-4o-mini`) |

The evaluation path calls the router, retriever and generator directly, without the safety step, and
scores the full retrieved passages.

## Tests

```bash
make test
```

The unit tests run offline in seconds: crawler domain filter, rank fusion and the router's no-key
fallback. The end-to-end graph test runs once an index exists.

## Project layout

```text
ul_rag_assistant/
├── api/main.py              FastAPI app (per-client sessions)
├── ul_rag/
│   ├── config.py            settings from .env
│   ├── ingest/              crawler and index builder
│   ├── retrieval/           hybrid retriever and cross-encoder re-ranker
│   ├── graph/               LangGraph pipeline: safety, router, graph
│   ├── llm/                 generator and prompts
│   ├── interfaces/          chat session with short conversational memory
│   ├── evaluation/          RAGAS and DeepEval scripts
│   └── scripts/             terminal chat, one-shot inference, Streamlit, API, crawl
├── data/ul/ul_seeds.jsonl   crawl seeds
├── tests/
└── Makefile
```

## Limitations and next steps

- The safety check is a short phrase list. A production deployment needs a trained classifier and
  locale-aware escalation messages.
- The index is one pickle loaded into memory, which suits tens of thousands of chunks. Larger corpora
  need a vector store and incremental re-indexing.
- The crawler does not read `robots.txt`; keep the delay at one second or more.
- The generator's async methods are driven through `asyncio.run`, so the entry points are synchronous;
  FastAPI runs the handler in its thread pool.

## License

MIT. Built by [Maryam Najafi](https://maryamnajafiai.github.io).
