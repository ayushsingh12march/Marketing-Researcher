"""Retrieval layer using Chroma with a deterministic local fallback."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

try:
    from langchain_chroma import Chroma
    from langchain_core.documents import Document
    from langchain_openai import OpenAIEmbeddings

    HAS_LANGCHAIN_CHROMA = True
except Exception:  # pragma: no cover - optional dependency fallback
    HAS_LANGCHAIN_CHROMA = False
    Chroma = None  # type: ignore[assignment]
    Document = None  # type: ignore[assignment]
    OpenAIEmbeddings = None  # type: ignore[assignment]


@dataclass
class RetrievedChunk:
    source: str
    content: str
    score: float


logger = logging.getLogger(__name__)


class ChromaRetrievalStore:
    """Loads guidance docs and serves semantic or lexical retrieval results."""

    def __init__(
        self,
        knowledge_dir: str | Path,
        persist_dir: str | Path,
        embed_model: str = "text-embedding-3-small",
    ) -> None:
        self.knowledge_dir = Path(knowledge_dir)
        self.persist_dir = Path(persist_dir)
        self.embed_model = embed_model
        self._vector_store = None
        self._fallback_docs: List[Tuple[str, str]] = []
        self._indexed = False
        self._backend_mode = "uninitialized"

    def initialize(self) -> None:
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._fallback_docs = self._load_local_docs()
        logger.info(
            "Loaded %d knowledge documents from %s",
            len(self._fallback_docs),
            self.knowledge_dir,
        )

        openai_key = os.getenv("OPENAI_API_KEY")
        if HAS_LANGCHAIN_CHROMA and openai_key:
            try:
                self._initialize_chroma()
                self._backend_mode = "chroma_openai"
                logger.info(
                    "Chroma retrieval initialized at %s with embedding model %s",
                    self.persist_dir,
                    self.embed_model,
                )
            except Exception:
                self._vector_store = None
                self._backend_mode = "lexical_fallback"
                logger.exception("Chroma initialization failed; using lexical fallback retrieval.")
        else:
            self._backend_mode = "lexical_fallback"
            if not HAS_LANGCHAIN_CHROMA:
                logger.warning(
                    "langchain-chroma integration unavailable; using lexical fallback retrieval."
                )
            elif not openai_key:
                logger.warning(
                    "OPENAI_API_KEY not set; using lexical fallback retrieval (no embedding index)."
                )
        self._indexed = True
        logger.info("Retrieval backend ready: %s", self._backend_mode)

    def _load_local_docs(self) -> List[Tuple[str, str]]:
        docs: List[Tuple[str, str]] = []
        for path in sorted(self.knowledge_dir.glob("*.md")):
            content = path.read_text(encoding="utf-8")
            docs.append((path.name, content))
        return docs

    def _initialize_chroma(self) -> None:
        assert HAS_LANGCHAIN_CHROMA

        docs = [
            Document(page_content=content, metadata={"source": source})
            for source, content in self._fallback_docs
        ]
        if not docs:
            return

        embeddings = OpenAIEmbeddings(model=self.embed_model)
        self._vector_store = Chroma(
            collection_name="marketing_guidance",
            embedding_function=embeddings,
            persist_directory=str(self.persist_dir),
        )

        try:
            self._vector_store.reset_collection()
        except Exception:
            pass
        self._vector_store.add_documents(docs)

    def search(self, query: str, k: int = 4) -> List[RetrievedChunk]:
        if not self._indexed:
            self.initialize()

        if self._vector_store is not None:
            try:
                docs_with_scores = self._vector_store.similarity_search_with_relevance_scores(query, k=k)
                results: List[RetrievedChunk] = []
                for doc, score in docs_with_scores:
                    source = str(doc.metadata.get("source", "unknown.md"))
                    results.append(
                        RetrievedChunk(source=source, content=doc.page_content, score=float(score))
                    )
                logger.debug(
                    "Vector retrieval returned %d chunks for query length %d",
                    len(results),
                    len(query),
                )
                return results
            except Exception:
                logger.exception("Vector retrieval failed at query time; falling back to lexical search.")
                self._vector_store = None
                self._backend_mode = "lexical_fallback"

        return self._lexical_search(query, k)

    def _lexical_search(self, query: str, k: int) -> List[RetrievedChunk]:
        query_tokens = {tok for tok in re.findall(r"[a-z0-9]+", query.lower()) if len(tok) > 2}
        if not query_tokens:
            query_tokens = {"marketing"}

        scored: List[RetrievedChunk] = []
        for source, content in self._fallback_docs:
            text = content.lower()
            hits = sum(text.count(token) for token in query_tokens)
            score = hits / max(1, len(query_tokens))
            scored.append(RetrievedChunk(source=source, content=content, score=score))

        ranked = sorted(scored, key=lambda item: item.score, reverse=True)
        results = ranked[:k]
        logger.debug(
            "Lexical retrieval returned %d chunks for query length %d",
            len(results),
            len(query),
        )
        return results

    def list_sources(self) -> Sequence[str]:
        return [source for source, _ in self._fallback_docs]

    def backend_status(self) -> dict[str, object]:
        return {
            "mode": self._backend_mode,
            "vector_enabled": self._vector_store is not None,
            "doc_count": len(self._fallback_docs),
            "persist_dir": str(self.persist_dir),
            "indexed": self._indexed,
        }
