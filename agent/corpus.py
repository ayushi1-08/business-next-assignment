"""Corpus data model: manifest entries, chunks, and the precedence/conflict table.

Why a manifest at all: whether a document may ground an answer is a governance
decision, not something to infer from file contents. The manifest records it
explicitly, and ingest refuses to run if the manifest and the files disagree.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from agent.config import REPO_ROOT

MANIFEST_PATH = REPO_ROOT / "corpus" / "manifest.yaml"

DocStatus = Literal["active", "draft", "non_policy"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ManifestDocument(_Frozen):
    doc_id: str
    file: str
    title: str
    version: str
    effective_date: date | None
    owner: str
    status: DocStatus
    grounding: bool


class PrecedenceRule(_Frozen):
    topic: str
    winner_doc: str
    winner_chunks: tuple[str, ...]
    loser_doc: str
    loser_chunks: tuple[str, ...]
    basis: str


class Manifest(_Frozen):
    documents: tuple[ManifestDocument, ...]
    precedence: tuple[PrecedenceRule, ...] = ()

    def by_id(self, doc_id: str) -> ManifestDocument:
        for doc in self.documents:
            if doc.doc_id == doc_id:
                return doc
        raise KeyError(doc_id)


class Chunk(_Frozen):
    """One citable unit. `text` is verbatim policy wording (a list lead-in may be
    prepended to a bullet so the rule keeps its qualifier); it is what citations are
    later verified against."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    version: str
    effective_date: date | None
    status: DocStatus


class Conflict(_Frozen):
    topic: str
    winner_doc: str
    loser_doc: str
    winner_chunks: tuple[str, ...]
    loser_chunks: tuple[str, ...]
    basis: str


def load_manifest(path: Path = MANIFEST_PATH) -> Manifest:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Manifest.model_validate(raw)


def detect_conflicts(chunk_ids: Iterable[str], manifest: Manifest) -> list[Conflict]:
    """Return every precedence rule whose LOSING chunk was retrieved.

    Fires whether or not the winning chunk was also retrieved: if only the losing
    chunk (e.g. CRD-011's "3 months") came back, a reply could cite it without the
    rule that overrides it. The caller uses winner_chunks to pull the winning text in.
    If only the winning chunk came back there is nothing to warn about: the governing
    rule is already present. Precedence comes only from the manifest table, never from
    effective dates.
    """
    present = set(chunk_ids)
    conflicts = []
    for rule in manifest.precedence:
        if present & set(rule.loser_chunks):
            conflicts.append(
                Conflict(
                    topic=rule.topic,
                    winner_doc=rule.winner_doc,
                    loser_doc=rule.loser_doc,
                    winner_chunks=rule.winner_chunks,
                    loser_chunks=rule.loser_chunks,
                    basis=rule.basis,
                )
            )
    return conflicts
