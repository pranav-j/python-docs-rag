"""Development-time only: download the pinned documentation pages into corpus/.

The service and the evaluation never touch the network; they read the saved copies.
Run once: `python scripts/fetch_corpus.py`. Writes corpus/<name>.html and corpus/manifest.json.
"""
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
DOCS_VERSION = "3.15"
PAGES = {  # document name -> page path under https://docs.python.org/<version>/
    "pathlib": "library/pathlib.html",
    "os.path": "library/os.path.html",
    "datetime": "library/datetime.html",
    "zoneinfo": "library/zoneinfo.html",
    "logging": "library/logging.html",
}


def fetch(url: str, attempts: int = 3) -> bytes:
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                return resp.read()
        except urllib.error.URLError as err:
            if attempt == attempts:
                raise
            print(f"  retrying {url} after {err.reason}")
            time.sleep(2 * attempt)
    raise AssertionError("unreachable")


def main() -> None:
    CORPUS.mkdir(exist_ok=True)
    manifest = []
    for name, page in PAGES.items():
        url = f"https://docs.python.org/{DOCS_VERSION}/{page}"
        html = fetch(url)
        title = re.search(rb"<title>(.*?)</title>", html, re.S).group(1).decode()
        release = re.search(r"Python (\d+\.\d+\.\d+\S*) documentation", title).group(1)
        (CORPUS / f"{name}.html").write_bytes(html)
        manifest.append({
            "doc": name,
            "file": f"{name}.html",
            "url": url,
            "release": release,
            "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sha256": hashlib.sha256(html).hexdigest(),
            "bytes": len(html),
        })
        print(f"{name:10s} {release:10s} {len(html):>8d} bytes  {url}")
    releases = {m["release"] for m in manifest}
    if len(releases) != 1:
        sys.exit(f"Pages come from different releases: {releases}")
    (CORPUS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
