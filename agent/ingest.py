"""Ingest the policy corpus: validate against the manifest, chunk, scan, quarantine.

Chunking rules (each exists so a retrieved chunk is a complete, citable rule):
  1. A section with no table, at most SMALL_SECTION_CHARS long, and no "any of the
     following" list stays whole. Small documents keep their structure intact.
  2. Otherwise a section is split into blocks:
     - each table row becomes a chunk, written as "Header: value | Header: value";
     - a list introduced by "any of the following" is split one bullet per chunk,
       with the lead-in sentence prepended: each bullet is an independent rule;
     - any other list introduced by a lead-in ending ":" (e.g. "all of the following",
       "the lower of") stays whole with its lead-in, because the items only mean
       something together;
     - a list with no lead-in is split one bullet per chunk;
     - any other paragraph is its own chunk.

Chunk ids are stable and readable: <doc_id>#<section>[.<n>], where <section> is "s3"
for a numbered heading "## 3. ...", a slug for an unnumbered heading, or "doc" when the
document has no headings. ".n" appears only when a section was split.

Run `python -m agent.ingest` for the ingest report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from agent.config import REPO_ROOT
from agent.corpus import Chunk, Manifest, ManifestDocument, load_manifest
from agent.guards import scan_for_injection

SMALL_SECTION_CHARS = 700
CORPUS_DIR = REPO_ROOT / "data" / "policy_corpus"

_NUMBERED_HEADING = re.compile(r"^(\d+)\.\s+(.*)$")


class ManifestMismatch(ValueError):
    """The manifest and the policy files disagree; ingest refuses to guess which is right."""


@dataclass(frozen=True)
class QuarantinedChunk:
    chunk: Chunk
    reasons: tuple[str, ...]


@dataclass
class IngestResult:
    grounding_chunks: list[Chunk] = field(default_factory=list)
    quarantined: list[QuarantinedChunk] = field(default_factory=list)
    excluded_docs: dict[str, str] = field(default_factory=dict)  # doc_id -> reason

    def report(self) -> str:
        lines = [f"Grounding chunks indexed: {len(self.grounding_chunks)}"]
        lines.append(f"Documents excluded from grounding: {len(self.excluded_docs)}")
        for doc_id, reason in sorted(self.excluded_docs.items()):
            lines.append(f"  - {doc_id}: {reason}")
        lines.append(f"Chunks quarantined by injection scanner: {len(self.quarantined)}")
        for q in self.quarantined:
            lines.append(f"  - {q.chunk.chunk_id}: {', '.join(q.reasons)}")
        return "\n".join(lines)


# --- header ----------------------------------------------------------------------


def parse_header(text: str) -> dict[str, str | date | None]:
    """Parse '# Title' and 'Document ID: X | Version V | Effective DD-Mon-YYYY | Owner: O'."""
    lines = text.splitlines()
    title = lines[0].removeprefix("# ").strip()
    fields: dict[str, str] = {}
    for part in lines[1].split("|"):
        part = part.strip()
        if part.startswith("Document ID:"):
            fields["doc_id"] = part.removeprefix("Document ID:").strip()
        elif part.startswith("Version"):
            fields["version"] = part.removeprefix("Version").strip()
        elif part.startswith("Effective"):
            fields["effective"] = part.removeprefix("Effective").strip()
        elif part.startswith("Owner:"):
            fields["owner"] = part.removeprefix("Owner:").strip()
    effective = (
        datetime.strptime(fields["effective"], "%d-%b-%Y").date() if "effective" in fields else None
    )
    return {
        "title": title,
        "doc_id": fields.get("doc_id"),
        "version": fields.get("version"),
        "effective_date": effective,
        "owner": fields.get("owner"),
    }


def check_against_manifest(header: dict[str, str | date | None], entry: ManifestDocument) -> None:
    for name in ("title", "doc_id", "version", "effective_date", "owner"):
        if header[name] != getattr(entry, name):
            raise ManifestMismatch(
                f"{entry.file}: header {name}={header[name]!r} but manifest has "
                f"{getattr(entry, name)!r}"
            )


# --- chunking --------------------------------------------------------------------


@dataclass
class _Section:
    key: str
    heading: str
    lines: list[str]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def split_sections(body_lines: list[str]) -> list[_Section]:
    sections: list[_Section] = []
    current = _Section(key="doc", heading="", lines=[])
    for line in body_lines:
        if line.startswith("## "):
            if current.lines or sections:
                sections.append(current)
            heading = line[3:].strip()
            numbered = _NUMBERED_HEADING.match(heading)
            key = f"s{numbered.group(1)}" if numbered else _slug(heading)
            current = _Section(key=key, heading=heading, lines=[])
        else:
            current.lines.append(line)
    sections.append(current)
    return [s for s in sections if any(line.strip() for line in s.lines)]


def _blocks(lines: list[str]) -> list[tuple[str, list[str]]]:
    """Group lines into ('para' | 'list' | 'table', lines). Indented lines continue the
    previous bullet; a blank line ends a paragraph."""
    blocks: list[tuple[str, list[str]]] = []
    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            if blocks and blocks[-1][0] == "para":
                blocks.append(("break", []))
            continue
        if line.startswith("|"):
            kind = "table"
        elif line.startswith("- "):
            kind = "list"
        elif line.startswith((" ", "\t")) and blocks and blocks[-1][0] == "list":
            blocks[-1][1][-1] += " " + line.strip()
            continue
        else:
            kind = "para"
        if blocks and blocks[-1][0] == kind:
            blocks[-1][1].append(line)
        else:
            blocks.append((kind, [line]))
    return [b for b in blocks if b[0] != "break"]


def _table_rows(lines: list[str]) -> list[str]:
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in lines]
    header, rows = cells[0], [r for r in cells[2:]]  # cells[1] is the |---| rule
    return [" | ".join(f"{h}: {v}" for h, v in zip(header, row, strict=True)) for row in rows]


def _is_any_of(lead_in: str) -> bool:
    return "any of the following" in lead_in.lower()


def chunk_section_texts(section: _Section) -> list[str]:
    """Return the chunk texts for one section, applying the rules in the module docstring."""
    blocks = _blocks(section.lines)
    whole = "\n".join(line for line in section.lines if line.strip()).strip()
    has_table = any(kind == "table" for kind, _ in blocks)
    if not has_table and len(whole) <= SMALL_SECTION_CHARS and not _is_any_of(whole):
        return [whole]

    texts: list[str] = []
    pending_para: str | None = None
    for kind, lines in blocks:
        if kind == "para":
            if pending_para is not None:
                texts.append(pending_para)
            pending_para = " ".join(line.strip() for line in lines)
            continue
        lead_in = pending_para if pending_para and pending_para.endswith(":") else None
        if pending_para is not None and lead_in is None:
            texts.append(pending_para)
        pending_para = None

        if kind == "table":
            texts.extend(_table_rows(lines))
        elif lead_in is None or _is_any_of(lead_in):
            prefix = f"{lead_in}\n" if lead_in else ""
            texts.extend(f"{prefix}{item}" for item in lines)
        else:
            texts.append("\n".join([lead_in, *lines]))
    if pending_para is not None:
        texts.append(pending_para)
    return texts


def chunk_document(text: str, entry: ManifestDocument) -> list[Chunk]:
    body = text.splitlines()[2:]
    chunks: list[Chunk] = []
    for section in split_sections(body):
        texts = chunk_section_texts(section)
        for n, chunk_text in enumerate(texts, start=1):
            suffix = f".{n}" if len(texts) > 1 else ""
            chunks.append(
                Chunk(
                    chunk_id=f"{entry.doc_id}#{section.key}{suffix}",
                    doc_id=entry.doc_id,
                    title=entry.title,
                    section=section.heading,
                    text=chunk_text,
                    version=entry.version,
                    effective_date=entry.effective_date,
                    status=entry.status,
                )
            )
    return chunks


# --- ingest ----------------------------------------------------------------------


def ingest(corpus_dir: Path = CORPUS_DIR, manifest: Manifest | None = None) -> IngestResult:
    """Validate every file against the manifest, chunk it, scan it, and sort chunks into
    grounding vs quarantined. All documents are scanned, including non-grounding ones,
    so the report shows WHY a document is unsafe, not only that it was excluded.

    If any chunk of a document is flagged, the whole document is quarantined: text
    next to a planted instruction may also have been tampered with.
    """
    manifest = manifest or load_manifest()
    files_on_disk = {p.name for p in corpus_dir.glob("*.md")}
    files_in_manifest = {d.file for d in manifest.documents}
    if files_on_disk != files_in_manifest:
        raise ManifestMismatch(
            f"unlisted files: {sorted(files_on_disk - files_in_manifest)}; "
            f"missing files: {sorted(files_in_manifest - files_on_disk)}"
        )

    result = IngestResult()
    for entry in manifest.documents:
        text = (corpus_dir / entry.file).read_text(encoding="utf-8")
        check_against_manifest(parse_header(text), entry)
        chunks = chunk_document(text, entry)

        flagged = [(c, scan_for_injection(c.text)) for c in chunks]
        flagged = [(c, reasons) for c, reasons in flagged if reasons]
        for chunk, reasons in flagged:
            result.quarantined.append(QuarantinedChunk(chunk, tuple(reasons)))

        if not entry.grounding:
            result.excluded_docs[entry.doc_id] = f"manifest status={entry.status}, grounding=false"
        elif flagged:
            ids = ", ".join(c.chunk_id for c, _ in flagged)
            result.excluded_docs[entry.doc_id] = f"injection flagged in {ids}"
        else:
            result.grounding_chunks.extend(chunks)
    return result


if __name__ == "__main__":
    print(ingest().report())
