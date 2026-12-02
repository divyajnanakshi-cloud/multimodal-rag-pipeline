import pytest
from langchain_core.documents import Document

from mmrag.chunking import sliding_windows, split_documents


def test_sliding_windows_step_and_coverage():
    windows = sliding_windows("abcdefghij", chunk_size=4, overlap=2)
    assert windows == ["abcd", "cdef", "efgh", "ghij", "ij"]


def test_sliding_windows_empty_text():
    assert sliding_windows("", 500, 400) == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_sliding_windows_rejects_bad_params(size, overlap):
    with pytest.raises(ValueError):
        sliding_windows("text", size, overlap)


def test_split_documents_keeps_metadata_and_start_index():
    doc = Document(page_content=("word " * 200).strip(), metadata={"source": "a.md"})
    chunks = split_documents([doc], chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 100 for c in chunks)
    assert all(c.metadata["source"] == "a.md" for c in chunks)
    assert chunks[0].metadata["start_index"] == 0
