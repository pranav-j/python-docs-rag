"""Download the models named in the config into the local Ollama server (setup only; the one step that needs network).

    uv run python scripts/pull_models.py [--config config.toml]

Model names are read from the config, so switching models in config.toml and re-running this is enough.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docrag.config import load_settings  # noqa: E402


def pull(base_url: str, model: str) -> None:
    print(f"pulling {model} ...", flush=True)
    last = ""
    with httpx.stream("POST", f"{base_url}/api/pull", json={"model": model}, timeout=None) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            event = json.loads(line)
            if "error" in event:
                raise SystemExit(f"{model}: {event['error']}")
            status = event.get("status", "")
            if status != last:
                print(f"  {status}", flush=True)
                last = status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    settings = load_settings(args.config)
    base_url = settings.ollama.base_url
    try:
        httpx.get(f"{base_url}/api/tags", timeout=5).raise_for_status()
    except httpx.HTTPError:
        print(f"Ollama is not reachable at {base_url}; start it with `ollama serve`.", file=sys.stderr)
        return 2
    for model in dict.fromkeys([settings.llm.model, settings.embeddings.model]):
        pull(base_url, model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
