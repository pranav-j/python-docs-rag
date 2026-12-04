"""Structure-aware chunking of Sphinx-generated Python documentation pages.

Three kinds of chunk, each following a unit the documentation itself defines:

* ``api``: one API entry (``<dl class="py ...">``): a function, method, class, attribute or exception.
  The signature, the description, code examples and the "Added/Changed in version" notes stay
  together. Class bodies are split from their member entries, which become chunks of their own.
* ``table``: rows of a table. By default each row becomes one record that repeats the column names
  ("Directive: %V | Meaning: ... | Example: ..."), so a row is retrievable and readable on its own.
  Footnote references inside a row are resolved and appended to it.
* ``prose``: consecutive blocks (paragraphs, lists, code blocks, notes) of one section, merged up to
  ``max_chars``. A block is never cut, except a single block longer than ``max_chars``.

Every chunk carries what a citation needs: document, release, anchor (an id in the HTML page),
URL, section path, and the ids of every enclosing section/entry.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, Tag

WS = re.compile(r"\s+")
VERSION_RE = re.compile(r"(?:Added in|Changed in|Deprecated since|removed in|will be removed in) version (\d+\.\d+)")
NOTE_CLASSES = {"versionadded", "versionchanged", "deprecated", "deprecated-removed"}
ADMONITION_CLASSES = {"admonition", "note", "warning", "seealso", "caution", "important", "tip", "attention"}
CONTINUED = " (continued)"
SKIP_TAGS = {"hr", "img", "script", "style", "meta", "link"}


@dataclass
class Chunk:
    chunk_id: str
    doc: str
    release: str
    anchor: str
    url: str
    kind: str                    # "api" | "table" | "prose"
    title: str                   # API signature, table row key, or section heading
    section_path: list[str]      # headings from the page title down
    section_ids: list[str]       # ids of every enclosing section / API entry, outermost first
    text: str
    versions: list[str] = field(default_factory=list)

    @property
    def header(self) -> str:
        """One-line location used in prompts, embeddings and citations."""
        trail = " > ".join(self.section_path)
        return f"[{self.doc} | Python {self.release}] {trail} > {self.title}" if self.title else f"[{self.doc} | Python {self.release}] {trail}"

    @property
    def search_text(self) -> str:
        """What gets embedded and BM25-indexed: the location line, then the body."""
        return f"{self.header}\n{self.text}"


def clean(text: str) -> str:
    return WS.sub(" ", text.replace("¶", "")).strip()


def inline(el: Tag) -> str:
    return clean(el.get_text(""))


def classes(el: Tag) -> set[str]:
    return set(el.get("class") or [])


def is_api_entry(el: Tag) -> bool:
    return el.name == "dl" and "py" in classes(el)


def render_block(el: Tag) -> str:
    """Render one block-level element as plain text, keeping code blocks and list items on their own lines."""
    name, cls = el.name, classes(el)
    if name in SKIP_TAGS or "clearer" in cls:
        return ""
    if name == "span" and not el.get_text(strip=True):
        return ""
    if name == "pre" or (name == "div" and any(c.startswith("highlight") for c in cls)):
        pre = el if name == "pre" else el.find("pre")
        return "```\n" + pre.get_text("").rstrip() + "\n```" if pre else ""
    if name in ("ul", "ol"):
        items = el.find_all("li", recursive=False)
        return "\n".join((f"{i}. " if name == "ol" else "- ") + inline(li) for i, li in enumerate(items, 1))
    if name == "div" and cls & ADMONITION_CLASSES:
        title = el.find(class_="admonition-title")
        body = " ".join(filter(None, (render_block(c) for c in el.children if isinstance(c, Tag) and c is not title)))
        return f"{inline(title) if title else 'Note'}: {body}"
    if name == "dl":  # a plain definition list (not an API entry)
        parts = []
        for dt in el.find_all("dt", recursive=False):
            dd = dt.find_next_sibling("dd")
            parts.append(f"{inline(dt)}: {inline(dd) if dd else ''}")
        return "\n".join(parts)
    if name == "aside" and "footnote-list" in cls:
        return "\n".join(f"[{label}] {text}" for label, text in footnote_texts(el).values())
    if name in ("section", "table"):
        raise ValueError(f"{name} must be handled by the caller")
    return inline(el)


def footnote_texts(aside: Tag) -> dict[str, tuple[str, str]]:
    """Map footnote id -> (label, text) for an ``<aside class="footnote-list">``."""
    notes = {}
    for fn in aside.find_all("aside", class_="footnote"):
        label_el = fn.find(class_="label")
        label = inline(label_el).strip("[]") if label_el else "?"
        text = " ".join(inline(p) for p in fn.find_all("p"))
        notes[fn.get("id")] = (label, text)
    return notes


def slug(text: str) -> str:
    return re.sub(r"[^\w%:.()-]+", "_", text).strip("_")[:48] or "row"


def is_label_only(text: str) -> bool:
    """Lead-in lines such as "Class attributes:" that say nothing on their own."""
    return len(text) < 40 and "\n" not in text and text.endswith(":")


def versions_in(text: str) -> list[str]:
    return sorted(set(VERSION_RE.findall(text)), key=lambda v: tuple(int(x) for x in v.split(".")))


class PageChunker:
    """Turns one documentation page into chunks."""

    def __init__(self, doc: str, release: str, url: str, max_chars: int, table_rows_per_chunk: int) -> None:
        self.doc, self.release, self.url = doc, release, url
        self.max_chars = max_chars
        self.rows_per_chunk = table_rows_per_chunk
        self.chunks: list[Chunk] = []
        self._ids: set[str] = set()

    # -- public ---------------------------------------------------------------------------------
    def chunk(self, html: str) -> list[Chunk]:
        soup = BeautifulSoup(html, "lxml")
        main = soup.select_one('div[role="main"]') or soup.body
        top = main.find("section")
        if top is None:
            raise ValueError(f"{self.doc}: no <section> in the page body")
        self._walk_section(top, [], [])
        return self.chunks

    # -- emitters -------------------------------------------------------------------------------
    def _emit(self, *, key: str, anchor: str, kind: str, title: str, path: list[str], ids: list[str], text: str) -> None:
        base = f"{self.doc}::{key}"
        chunk_id, n = base, 1
        while chunk_id in self._ids:
            n += 1
            chunk_id = f"{base}::{n}"
        self._ids.add(chunk_id)
        self.chunks.append(Chunk(
            chunk_id=chunk_id, doc=self.doc, release=self.release, anchor=anchor,
            url=f"{self.url}#{anchor}", kind=kind, title=title, section_path=list(path),
            section_ids=list(ids), text=text, versions=versions_in(text),
        ))

    def _pack(self, blocks: list[str], lead: str = "") -> list[str]:
        """Merge blocks into texts of at most max_chars; a block is only cut if it alone is too long."""
        limit = self.max_chars - len(lead) - len(CONTINUED)
        texts, current = [], ""
        for block in blocks:
            pieces = [block] if len(block) <= limit else self._split_long(block, limit)
            for piece in pieces:
                if current and len(current) + 1 + len(piece) > limit:
                    texts.append(current)
                    current = ""
                current = f"{current}\n{piece}" if current else piece
        if current:
            texts.append(current)
        return [f"{lead}{t}" for t in texts]

    @staticmethod
    def _split_long(block: str, limit: int) -> list[str]:
        """Cut an oversized block at line breaks, then at sentence ends, then hard at the limit."""
        units: list[str] = []
        for line in block.split("\n"):
            if len(line) <= limit:
                units.append(line)
                continue
            for sentence in re.split(r"(?<=[.!?])\s+", line):
                units.extend(sentence[i:i + limit] for i in range(0, len(sentence), limit))
        out, current = [], ""
        for unit in units:
            if current and len(current) + 1 + len(unit) > limit:
                out.append(current)
                current = ""
            current = f"{current}\n{unit}" if current else unit
        if current:
            out.append(current)
        return out

    # -- walkers --------------------------------------------------------------------------------
    def _walk_section(self, section: Tag, path: list[str], ids: list[str]) -> None:
        heading = section.find(re.compile(r"^h[1-6]$"), recursive=False)
        title = inline(heading) if heading else ""
        anchor = section.get("id") or (ids[-1] if ids else "")
        path, ids = path + [title], ids + [anchor]
        buffer: list[str] = []
        consumed: set[int] = set()

        def flush() -> None:
            for text in self._pack(buffer):
                if is_label_only(text):
                    continue
                self._emit(key=f"{anchor}::prose", anchor=anchor, kind="prose", title="", path=path, ids=ids, text=text)
            buffer.clear()

        children = [c for c in section.children if isinstance(c, Tag) and c is not heading]
        for i, child in enumerate(children):
            if id(child) in consumed:
                continue
            if child.name == "section":
                flush()
                self._walk_section(child, path, ids)
            elif is_api_entry(child):
                flush()
                self._walk_api(child, path, ids)
            elif child.name == "table":
                caption = buffer[-1] if buffer else ""
                footnotes = self._footnotes_after(children, i, consumed)
                flush()
                self._emit_table(child, anchor=anchor, context=caption, path=path, ids=ids, footnotes=footnotes)
            else:
                text = render_block(child)
                if text:
                    buffer.append(text)
        flush()

    def _walk_api(self, dl: Tag, path: list[str], ids: list[str]) -> None:
        dts = dl.find_all("dt", recursive=False)
        dd = dl.find("dd", recursive=False)
        anchor = next((dt.get("id") for dt in dts if dt.get("id")), None) or ids[-1]
        signature = "\n".join(inline(dt) for dt in dts)
        entry_ids = ids + [anchor]
        blocks: list[str] = []
        members: list[Tag] = []
        tables: list[tuple[Tag, str, dict[str, tuple[str, str]]]] = []
        children = [c for c in (dd.children if dd else []) if isinstance(c, Tag)]
        consumed: set[int] = set()
        for i, child in enumerate(children):
            if id(child) in consumed:
                continue
            if is_api_entry(child):
                members.append(child)
            elif child.name == "table":
                tables.append((child, blocks[-1] if blocks else signature, self._footnotes_after(children, i, consumed)))
                blocks.append("(table of options below, indexed separately)")
            else:
                text = render_block(child)
                if text:
                    blocks.append(text)
        texts = self._pack(blocks, lead=signature + "\n") or [signature]
        for n, text in enumerate(texts):
            lead_title = signature.split("\n")[0]
            if n:  # later parts repeat the signature so each part stands alone
                text = text.replace(signature + "\n", f"{signature}{CONTINUED}\n", 1)
            self._emit(key=anchor, anchor=anchor, kind="api", title=lead_title, path=path, ids=entry_ids, text=text)
        for table, context, footnotes in tables:
            self._emit_table(table, anchor=anchor, context=f"{signature.split(chr(10))[0]}: {context}",
                             path=path, ids=entry_ids, footnotes=footnotes)
        for member in members:
            self._walk_api(member, path + [anchor], entry_ids)

    @staticmethod
    def _footnotes_after(children: list[Tag], i: int, consumed: set[int]) -> dict[str, tuple[str, str]]:
        """Footnotes that directly follow a table (optionally after a 'Footnotes' rubric) belong to it."""
        notes: dict[str, tuple[str, str]] = {}
        for nxt in children[i + 1:i + 3]:
            if nxt.name == "p" and "rubric" in classes(nxt):
                consumed.add(id(nxt))
                continue
            if nxt.name == "aside" and "footnote-list" in classes(nxt):
                consumed.add(id(nxt))
                notes = footnote_texts(nxt)
            break
        return notes

    def _emit_table(self, table: Tag, *, anchor: str, context: str, path: list[str], ids: list[str],
                    footnotes: dict[str, tuple[str, str]]) -> None:
        header_rows = table.select("thead tr")
        header = [inline(th) for th in header_rows[-1].find_all(["th", "td"], recursive=False)] if header_rows else []
        body_rows = table.select("tbody tr") or table.find_all("tr")
        context_line = f"Table context: {context[:300]}" if context else ""
        rows: list[tuple[str, str, str, list[str]]] = []  # (row key, record text, row anchor, cells)
        for tr in body_rows:
            cells = [inline(td) for td in tr.find_all(["td", "th"], recursive=False)]
            if not any(cells):
                continue
            notes = []
            for ref in tr.select("a.footnote-reference"):
                target = (ref.get("href") or "").lstrip("#")
                if target in footnotes:
                    label, text = footnotes[target]
                    notes.append(f"[{label}] {text}")
            pairs = [f"{h}: {c}" if h else c for h, c in zip(header, cells) if c] if header else cells
            record = " | ".join(pairs) + ("\nFootnotes: " + " ".join(notes) if notes else "")
            targets = [el.get("id") for el in tr.find_all(id=True) if "footnote-reference" not in classes(el)]
            rows.append((cells[0], record, targets[0] if targets else anchor, cells))

        table_no = sum(1 for c in self.chunks if c.kind == "table" and c.anchor == anchor and c.title.startswith("table"))
        if self.rows_per_chunk == 1:
            for key, record, row_anchor, _ in rows:
                text = f"{context_line}\n{record}" if context_line else record
                self._emit(key=f"{anchor}::row::{slug(key)}", anchor=row_anchor, kind="table", title=f"row {key}",
                           path=path, ids=ids, text=text)
            return
        # Grouped or whole-table mode: Markdown rows under a repeated header.
        head = "| " + " | ".join(header) + " |" if header else ""
        lines = [("| " + " | ".join(cells) + " |") + (f"  {rec.split(chr(10), 1)[1]}" if "\n" in rec else "")
                 for _, rec, _, cells in rows]
        size = self.rows_per_chunk or len(lines)
        groups = [lines[i:i + size] for i in range(0, len(lines), size)]
        lead = "\n".join(filter(None, [context_line, head])) + "\n"
        for g, group in enumerate(groups):
            for text in self._pack(group, lead=lead):
                self._emit(key=f"{anchor}::table", anchor=anchor, kind="table",
                           title=f"table {table_no + 1} part {g + 1}", path=path, ids=ids, text=text)


def chunk_page(html: str, *, doc: str, release: str, url: str, max_chars: int, table_rows_per_chunk: int) -> list[Chunk]:
    return PageChunker(doc, release, url, max_chars, table_rows_per_chunk).chunk(html)
