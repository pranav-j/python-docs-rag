"""Build the index: parse the saved documentation, chunk it, embed the chunks, write index/index.sqlite.

Run once before starting the service:  python ingest.py  [--config path/to/config.toml]
Reads only local files and the local embedding model; never touches the network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from docrag.chunking import Chunk, chunk_page
from docrag.config import load_settings
from docrag.models import ModelUnavailable, build_embedder
from docrag.store import DocumentInfo, write_index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=None, help="config file (default: config.toml or $DOCRAG_CONFIG)")
    args = parser.parse_args()
    settings = load_settings(args.config)
    corpus_dir, manifest_path = Path(settings.paths.corpus_dir), Path(settings.paths.manifest)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    chunks: list[Chunk] = []
    documents: list[DocumentInfo] = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for entry in manifest:
        raw = (corpus_dir / entry["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            print(f"{entry['file']} does not match the SHA-256 in {manifest_path.name}; refusing to index it", file=sys.stderr)
            return 1
        doc_chunks = chunk_page(raw.decode("utf-8"), doc=entry["doc"], release=entry["release"], url=entry["url"],
                                max_chars=settings.chunking.max_chars,
                                table_rows_per_chunk=settings.chunking.table_rows_per_chunk)
        chunks.extend(doc_chunks)
        documents.append(DocumentInfo(doc=entry["doc"], file=entry["file"], url=entry["url"], release=entry["release"],
                                      sha256=entry["sha256"], chunk_count=len(doc_chunks), ingested_utc=now))

    embedder = build_embedder(settings)
    try:
        embedder.check()
        start = time.perf_counter()
        vectors = embedder.embed_documents([c.search_text for c in chunks])
    except ModelUnavailable as exc:
        print(f"Embedding model unavailable: {exc}", file=sys.stderr)
        return 2
    seconds = time.perf_counter() - start

    meta = {
        "embedding_model": embedder.name,
        "embedding_dim": str(vectors.shape[1]),
        "chunking": json.dumps(settings.chunking.model_dump()),
        "built_utc": now,
    }
    path = write_index(Path(settings.paths.index_dir), documents, chunks, vectors, meta)

    kinds = Counter((c.doc, c.kind) for c in chunks)
    for d in documents:
        detail = ", ".join(f"{kinds[(d.doc, k)]} {k}" for k in ("api", "table", "prose") if kinds[(d.doc, k)])
        print(f"  {d.doc:9s} {d.chunk_count:4d} chunks ({detail})")
    print(f"Indexed {len(chunks)} chunks from {len(documents)} documents in {path} "
          f"(embedding {seconds:.1f} s with {embedder.name}, dim {vectors.shape[1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
