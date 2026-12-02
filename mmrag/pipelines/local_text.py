"""Fully local text RAG: Markdown or text PDFs -> chunks -> MiniLM embeddings -> local store -> GPT-2/BART.

This is the pipeline from the original ``text_embeddings.py`` (Markdown + GPT-2) and
``text_embeddings_multiple_pdfs.py`` (PDFs + BART), merged into one module.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mmrag.chunking import split_documents
from mmrag.config import Settings
from mmrag.embed import MeanPoolEncoder
from mmrag.extract import load_documents
from mmrag.generate import LOCAL_GENERATORS
from mmrag.index import LocalVectorStore
from mmrag.retrieve import join_contexts


@dataclass
class TextAnswer:
    answer: str
    context: str
    sources: list[str]


def build_text_index(data_dir: str, file_type: str, settings: Settings) -> LocalVectorStore:
    """Load, chunk, embed and persist documents from ``data_dir``."""
    documents = load_documents(data_dir, file_type)
    chunks = split_documents(documents, settings.chunk_size, settings.chunk_overlap)
    store = LocalVectorStore.from_documents(chunks, MeanPoolEncoder(settings.embedding_model))
    store.save(settings.store_dir)
    return store


def query_text_index(question: str, settings: Settings, generator: str = "gpt2") -> TextAnswer | None:
    """Retrieve the best chunks for ``question`` and generate an answer locally.

    Returns ``None`` when no chunk passes the relevance threshold.
    """
    if generator not in LOCAL_GENERATORS:
        raise ValueError(f"Unknown generator {generator!r}; choose from {sorted(LOCAL_GENERATORS)}")
    store = LocalVectorStore.load(settings.store_dir)
    encoder = MeanPoolEncoder(settings.embedding_model)
    results = store.search(encoder.embed_query(question), k=settings.top_k, threshold=settings.relevance_threshold)
    if not results:
        return None
    context = join_contexts([doc.page_content for doc, _ in results])
    answer = LOCAL_GENERATORS[generator](context, question)
    sources = [str(doc.metadata.get("source")) for doc, _ in results]
    return TextAnswer(answer=answer, context=context, sources=sources)


def embedding_distance(word1: str, word2: str, settings: Settings) -> float:
    """Euclidean distance between the embeddings of two strings (a quick sanity check of the encoder)."""
    encoder = MeanPoolEncoder(settings.embedding_model)
    v1 = np.asarray(encoder.embed_query(word1))
    v2 = np.asarray(encoder.embed_query(word2))
    return float(np.linalg.norm(v1 - v2))
