import numpy as np
import pytest
from langchain_core.documents import Document

from mmrag.index import LocalVectorStore


class FakeEmbedder:
    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        return [text.count("a") + 0.01, text.count("b") + 0.01, text.count("c") + 0.01]


def test_store_roundtrip_and_search(tmp_path):
    texts = ["aaa", "bbb", "ccc", "aab"]
    docs = [Document(page_content=t, metadata={"source": f"{i}.md"}) for i, t in enumerate(texts)]
    store = LocalVectorStore.from_documents(docs, FakeEmbedder())
    store.save(tmp_path / "store")

    loaded = LocalVectorStore.load(tmp_path / "store")
    assert len(loaded.documents) == 4
    np.testing.assert_allclose(loaded.embeddings, store.embeddings)

    hits = loaded.search(FakeEmbedder().embed_query("aaaa"), k=3, threshold=0.7)
    assert hits[0][0].page_content == "aaa"
    assert all(score >= 0.7 for _, score in hits)


def test_load_missing_store(tmp_path):
    with pytest.raises(FileNotFoundError):
        LocalVectorStore.load(tmp_path / "nope")


def test_mismatched_lengths():
    with pytest.raises(ValueError):
        LocalVectorStore([Document(page_content="x")], np.zeros((2, 3)))
