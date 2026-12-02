"""Vector indexes.

* :class:`LocalVectorStore` - a small persistent store for the local text pipeline: documents in
  JSON, embeddings in a NumPy file, brute-force cosine search with relative-score filtering.
  (The first version of this project re-embedded every chunk on every query; embeddings are now
  computed once at indexing time and stored.)
* :func:`build_faiss` / :func:`load_faiss` - LangChain FAISS indexes over OpenAI embeddings.
* :class:`RawFaissIndex` - a plain ``faiss.IndexFlatL2`` over precomputed vectors (CLIP) with the
  documents stored alongside.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from langchain_core.documents import Document

from mmrag.retrieve import cosine_similarity_matrix, filter_top_k

DOCS_FILE = "documents.json"
EMB_FILE = "embeddings.npy"


def documents_to_records(documents: Sequence[Document]) -> list[dict[str, Any]]:
    """Serialisable form of documents."""
    return [{"page_content": d.page_content, "metadata": dict(d.metadata)} for d in documents]


def records_to_documents(records: Sequence[dict[str, Any]]) -> list[Document]:
    return [Document(page_content=r["page_content"], metadata=r.get("metadata", {})) for r in records]


class LocalVectorStore:
    """Documents plus their embeddings, persisted to a folder."""

    def __init__(self, documents: Sequence[Document], embeddings: np.ndarray) -> None:
        embeddings = np.asarray(embeddings, dtype="float32")
        if len(documents) != len(embeddings):
            raise ValueError(f"{len(documents)} documents but {len(embeddings)} embeddings")
        self.documents = list(documents)
        self.embeddings = embeddings

    @classmethod
    def from_documents(cls, documents: Sequence[Document], embedder: Any) -> "LocalVectorStore":
        """Embed ``documents`` with any object exposing ``embed_documents(list[str])``."""
        vectors = embedder.embed_documents([d.page_content for d in documents])
        print(f"Calculated embeddings for {len(documents)} chunks.")
        return cls(documents, np.asarray(vectors, dtype="float32").reshape(len(documents), -1))

    def save(self, directory: str | os.PathLike[str], overwrite: bool = True) -> None:
        path = Path(directory)
        if path.exists() and overwrite:
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / DOCS_FILE).write_text(json.dumps(documents_to_records(self.documents)), encoding="utf-8")
        np.save(path / EMB_FILE, self.embeddings)
        print(f"Saved {len(self.documents)} chunks to {path}.")

    @classmethod
    def load(cls, directory: str | os.PathLike[str]) -> "LocalVectorStore":
        path = Path(directory)
        if not (path / DOCS_FILE).is_file():
            raise FileNotFoundError(f"No index found in {path}. Run the 'text index' command first.")
        records = json.loads((path / DOCS_FILE).read_text(encoding="utf-8"))
        return cls(records_to_documents(records), np.load(path / EMB_FILE))

    def search(
        self, query_vector: Sequence[float], k: int = 3, threshold: float = 0.7
    ) -> list[tuple[Document, float]]:
        """Top-``k`` documents by cosine similarity after min-max normalisation and thresholding."""
        if not self.documents:
            return []
        scores = cosine_similarity_matrix(query_vector, self.embeddings)
        return filter_top_k(self.documents, scores.tolist(), k=k, threshold=threshold)


# ------------------------------------------------------------------ LangChain FAISS
def build_faiss(documents: Sequence[Document], embeddings: Any, path: str | os.PathLike[str]) -> Any:
    """Embed documents into a LangChain FAISS index and save it to ``path``."""
    from langchain_community.vectorstores import FAISS

    store = FAISS.from_documents(documents=list(documents), embedding=embeddings)
    store.save_local(str(path))
    print(f"FAISS index at {path}: {store.index.ntotal} vectors, dim {store.index.d}.")
    return store


def load_faiss(path: str | os.PathLike[str], embeddings: Any) -> Any:
    """Load a LangChain FAISS index written by :func:`build_faiss` (trusted local files only)."""
    from langchain_community.vectorstores import FAISS

    return FAISS.load_local(str(path), embeddings, allow_dangerous_deserialization=True)


# ------------------------------------------------------------------ raw FAISS
class RawFaissIndex:
    """``faiss.IndexFlatL2`` over precomputed vectors, with the matching documents kept in JSON."""

    INDEX_FILE = "index.faiss"

    def __init__(self, documents: Sequence[Document], vectors: np.ndarray) -> None:
        import faiss

        vectors = np.ascontiguousarray(np.asarray(vectors, dtype="float32"))
        if len(documents) != len(vectors):
            raise ValueError(f"{len(documents)} documents but {len(vectors)} vectors")
        self.documents = list(documents)
        self.index = faiss.IndexFlatL2(vectors.shape[1])
        self.index.add(vectors)

    def save(self, directory: str | os.PathLike[str]) -> None:
        import faiss

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / self.INDEX_FILE))
        (path / DOCS_FILE).write_text(json.dumps(documents_to_records(self.documents)), encoding="utf-8")
        print(f"Raw FAISS index at {path}: {self.index.ntotal} vectors, dim {self.index.d}.")

    @classmethod
    def load(cls, directory: str | os.PathLike[str]) -> "RawFaissIndex":
        import faiss

        path = Path(directory)
        obj = cls.__new__(cls)
        obj.index = faiss.read_index(str(path / cls.INDEX_FILE))
        obj.documents = records_to_documents(json.loads((path / DOCS_FILE).read_text(encoding="utf-8")))
        return obj

    def search(self, query_vector: Sequence[float], k: int = 5) -> list[tuple[Document, float]]:
        """Nearest documents by L2 distance (smaller is closer)."""
        q = np.asarray(query_vector, dtype="float32").reshape(1, -1)
        if q.shape[1] != self.index.d:
            raise ValueError(f"Query has dim {q.shape[1]} but the index has dim {self.index.d}.")
        distances, indices = self.index.search(q, k)
        return [(self.documents[i], float(d)) for i, d in zip(indices[0], distances[0]) if i >= 0]
