# One command per step. Only `setup` uses the network; ingest, serve and evaluate run offline
# (uv --offline, and the only network peer is the local Ollama server at [ollama] base_url).
# Pass another config with CONFIG=path, e.g. `make evaluate CONFIG=configs/gpu.toml`.

CONFIG ?= config.toml
UV_RUN := uv run --frozen --offline

.PHONY: setup ingest serve evaluate test graph

setup:      ## install pinned Python dependencies and download the configured models (needs `ollama serve` running)
	uv sync --frozen
	$(UV_RUN) python scripts/pull_models.py --config $(CONFIG)

ingest:     ## chunk and embed the corpus into index/
	$(UV_RUN) python ingest.py --config $(CONFIG)

serve:      ## start the API on [api] host:port
	DOCRAG_CONFIG=$(CONFIG) $(UV_RUN) python -m docrag.api

evaluate:   ## run questions.jsonl, write results.jsonl and reports/
	$(UV_RUN) python evaluate.py --config $(CONFIG)

test:       ## unit tests (no Ollama needed)
	$(UV_RUN) pytest -q

graph:      ## re-render docs/graph.mmd from the compiled graph
	$(UV_RUN) python scripts/render_graph.py
