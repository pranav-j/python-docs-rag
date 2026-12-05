# python-docs-rag

Question answering over five pages of the Python 3.15 standard-library documentation, with citations, run
entirely on a local CPU. A LangGraph workflow retrieves passages, decides explicitly whether they are enough,
searches again or refuses when they are not, answers only from the passages it kept, and checks the answer
against them before returning it. A FastAPI service exposes it.

The design, the measurements and the failure analysis are in [report/report.pdf](report/report.pdf).

## Contents

| Path | What it is |
|---|---|
| `config.toml` | every tunable: model names, paths, chunking, top-k, retry limits, timeouts, thresholds |
| `corpus/` | the five HTML pages as downloaded, plus `manifest.json` (URL, release, fetch time, sha256) |
| `ingest.py` | chunks the corpus, embeds the chunks, writes `index/index.sqlite` |
| `docrag/` | the package: `chunking`, `retrieval`, `models` (LLM / embedder interfaces), `prompts`, `grounding`, `graph` (the LangGraph workflow), `api` (FastAPI) |
| `evaluate.py` | runs `questions.jsonl`, writes `results.jsonl` and `reports/` |
| `questions.jsonl` | the 20 evaluation questions with gold passages |
| `docs/graph.mmd` | the compiled graph, rendered as Mermaid by `scripts/render_graph.py` (`make graph`) |
| `configs/` | `gpu.toml` (same settings, GPU allowed) and `whole_tables.toml` (chunking ablation) |
| `report/` | `report.pdf` and its source (`report.html`, `graph.svg`) |
| `reports/` | evaluation summaries, traces, latency breakdown and retrieval ablations |
| `tests/` | unit tests for every graph path, the chunker, the grounding checks and the API (no Ollama needed) |
| `scripts/` | corpus download (dev only), model download, question validator, retrieval ablation, graph render |

## Corpus

Python **3.15.2** documentation, fetched once on 2026-12-04 and committed, so ingestion never touches the network:

| doc | URL |
|---|---|
| pathlib | https://docs.python.org/3.15/library/pathlib.html |
| os.path | https://docs.python.org/3.15/library/os.path.html |
| datetime | https://docs.python.org/3.15/library/datetime.html |
| zoneinfo | https://docs.python.org/3.15/library/zoneinfo.html |
| logging | https://docs.python.org/3.15/library/logging.html |

`ingest.py` checks each file against the sha256 in `corpus/manifest.json` before indexing it.
`scripts/fetch_corpus.py` re-downloads the pages; it is not part of setup.

## Setup

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com), `make`, about 2.5 GB of disk and 3 GB of free RAM for the models.

```bash
# 1. Ollama (Linux; on macOS install the app or `brew install ollama`)
curl -fsSL https://ollama.com/install.sh | sh
ollama serve &                       # skip if Ollama already runs as a service

# 2. Python dependencies (pinned in uv.lock) and the two models named in config.toml
make setup
```

`make setup` is the only step that uses the network. Without uv, `pip install -r requirements.txt`
(exact versions) and `python scripts/pull_models.py` do the same.

## Commands

All four run offline (`uv run --offline`; the only network peer is Ollama on `127.0.0.1:11434`).

| Step | Command | What it does |
|---|---|---|
| setup | `make setup` | install dependencies, download the models |
| ingest | `make ingest` | chunk and embed the corpus into `index/index.sqlite` (591 chunks, 81 s on 4 CPU threads) |
| serve | `make serve` | start the API on `127.0.0.1:8000` |
| evaluate | `make evaluate` | answer `questions.jsonl`, write `results.jsonl` and `reports/` |

`make test` runs the unit tests. Every command takes `CONFIG=path/to/config.toml`
(the service also reads `DOCRAG_CONFIG`).

## API

`POST /query` with `{"question": "..."}`:

```bash
curl -s -X POST http://127.0.0.1:8000/query -H 'Content-Type: application/json' \
     -d '{"question": "How do I make Path.mkdir not fail when the directory already exists?"}'
```

```json
{
  "request_id": "e8b1a427186347799a3bce1b815fa032",
  "answer": "To make `Path.mkdir` not fail when the directory already exists, set `exist_ok` to `True`.",
  "refused": false,
  "citations": [
    {
      "doc": "pathlib",
      "location": "https://docs.python.org/3.15/library/pathlib.html#pathlib.Path.mkdir",
      "chunk_id": "pathlib::pathlib.Path.mkdir"
    }
  ],
  "retrieved": ["pathlib::pathlib.Path.mkdir", "pathlib::corresponding-tools::row::os.mkdir()_os.makedirs()",
                "pathlib::pathlib.Path.iterdir"],
  "retained": ["pathlib::pathlib.Path.mkdir"],
  "verified": true,
  "retries": 0,
  "termination": "answered",
  "latency_s": 37.299
}
```

A refusal is also a `200`, with `"refused": true`, a `termination` that says why, and an answer that names
what was searched and the closest sections found.

| Status | When |
|---|---|
| 200 | an answer, or a refusal (including `termination: "timeout"` when the workflow's deadline passes) |
| 400 | body is not valid JSON |
| 413 | body larger than `api.max_body_bytes` |
| 415 | `Content-Type` is not `application/json` |
| 422 | `question` missing, empty, not a string, longer than `api.max_question_chars`, or extra fields |
| 503 | index not built, or Ollama / a configured model not available |
| 504 | the hard request timeout (`api.request_timeout_s`) fired; the body still says `termination: "timeout"` |

`GET /documents` lists each indexed document with its release, URL, chunk count and ingestion time.
It answers as soon as the index is loaded (3 s after a cold `make serve`); the LLM is loaded in the background.

Each response carries an `X-Request-ID` header. Each request's per-node trace (node, seconds, tokens,
decisions) is appended to `traces/requests.jsonl`.

## Models and latency

| Role | Model | Served by |
|---|---|---|
| LLM | Qwen2.5-3B-Instruct, Q4_K_M (`qwen2.5:3b`) | Ollama, CPU only: `num_gpu = 0`, `num_thread = 4` |
| Embeddings | nomic-embed-text v1.5 (768 dimensions) | Ollama, CPU only |

Measured over the 20 questions with `make evaluate` on a MacBook Air M4 restricted to 4 CPU threads and no GPU
(standing in for the 4-core target), committed configuration:

| | median | p95 | unanswerable refused | answerable wrongly refused |
|---|---|---|---|---|
| CPU, 4 threads (`config.toml`) | **26.7 s** | **56.7 s** | 4/4 | 4/16 |
| Same configuration on the laptop's GPU (`configs/gpu.toml`) | 5.6 s | 13.5 s | 4/4 | 4/16 |

The 20 s median budget is not met on this machine; grading alone takes about 17 s. The report (section 4)
breaks the time down by node, lists what was cut, and explains why a fanless laptop under sustained load is
slower than a cooled 4-core server would be. Also measured: the LLM uses 2.4 GB of RAM and the embedder 0.4 GB;
ingestion takes 81 s; `/documents` answers 3 s after start.

Offline operation was checked by running `make serve`, `make ingest` and `evaluate.py` inside a macOS sandbox
that denies every outbound connection except to `localhost` (`sandbox-exec` with `(deny network-outbound)`).

Reports behind these numbers (all in `reports/`): `eval_summary_*.json` and `eval_traces_*.jsonl` per run
(`cpu4` = run 1, `cpu3` = run 2, `cpu_final` = committed, `gpu_final` = GPU), `latency_cpu_final.json`
(`scripts/latency_breakdown.py`), and `retrieval_ablation.json` / `retrieval_whole_tables.json`
(`scripts/retrieval_ablation.py`).

### Swapping models

The LLM and the embedder sit behind two small interfaces (`docrag/models.py`: `LLM.complete`,
`Embedder.embed_documents / embed_query`). Changing `[llm] model` or `[embeddings] model` in `config.toml`
switches models; a new backend is one class registered under a `provider` name. Changing the embedding
model requires `make ingest` again; until then the service answers `503` and names the mismatch, rather than
searching an index built with a different embedding model.

## Time spent

About 8 hours in total, including the time spent directing and reviewing the AI assistant's work:

| Phase | Hours |
|---|---|
| Corpus choice and download; the 20 questions with gold passages, committed first | 1.0 |
| Chunking, ingestion and retrieval, with the retrieval ablation | 1.5 |
| The LangGraph workflow: state, grading, recovery, refusal and verification | 2.0 |
| FastAPI service and the offline check | 0.5 |
| Unit tests | 0.5 |
| Evaluation runs, latency measurement and the changes between runs | 1.5 |
| Report, README and graph rendering | 1.0 |
| **Total** | **8.0** |

The workflow took the most time, mainly the sufficiency check and the verifier: the LLM verifier was built, measured
and switched off (report, section 4).

## Use of AI assistants

This project was built with **Claude Code** (Anthropic, model Claude Opus 5.5) as a pair programmer. It wrote
most of the code, tests and prompts, ran the experiments and drafted this README and the report. I chose the
corpus, the models and the design trade-offs, wrote and approved the question set before any workflow code
existed (see the git history), reviewed the code, and checked the evaluation results and the groundedness
judgements in the report by hand. No hosted model is used at runtime: everything runs on the local Ollama
models above.
