import numpy as np
import pytest

from mmrag.retrieve import (
    ContextBuilder,
    cosine_similarity,
    cosine_similarity_matrix,
    filter_top_k,
    image_context,
    min_max_normalize,
    source_info,
    text_context,
)


def test_cosine_similarity_basic_and_zero_vector():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([0, 0], [1, 1]) == 0.0


def test_cosine_similarity_matrix_matches_scalar():
    m = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    sims = cosine_similarity_matrix([1.0, 0.0], m)
    assert sims[0] == pytest.approx(1.0)
    assert sims[1] == pytest.approx(1 / np.sqrt(2))
    assert sims[2] == 0.0


def test_min_max_normalize_handles_constant_scores():
    assert min_max_normalize([]) == []
    assert min_max_normalize([0.3, 0.3]) == [1.0, 1.0]
    assert min_max_normalize([1.0, 2.0, 3.0]) == [0.0, 0.5, 1.0]


def test_filter_top_k_threshold_and_order():
    result = filter_top_k(["a", "b", "c", "d"], [0.1, 0.9, 0.85, 0.5], k=3, threshold=0.7)
    assert [item for item, _ in result] == ["b", "c"]
    assert result[0][1] == pytest.approx(1.0)


def test_filter_top_k_length_mismatch():
    with pytest.raises(ValueError):
        filter_top_k(["a"], [0.1, 0.2])


def test_context_blocks_and_source_info():
    meta = {"id": "x1", "type": "text", "original_content": "full text", "source": "doc.pdf", "page_number": 3}
    assert text_context(meta).startswith("[text]full text\nSource ID: x1")
    assert "Page Number: 3" in source_info(meta, include_page=True)
    assert "Page Number" not in source_info(meta)
    assert image_context("a chart", {**meta, "type": "image"}).startswith("[image]a chart\n")


def test_context_builder_respects_budget():
    builder = ContextBuilder(max_tokens=10, completion_tokens=4, count_tokens=lambda s: len(s.split()))
    assert builder.budget == 6
    assert builder.add("one two three", "s1")
    assert not builder.add("four five six seven", "s2")
    assert builder.add("four five six", "s3")
    assert builder.sources == ["s1", "s3"]
    assert builder.used_tokens == 6
    assert builder.combined() == "one two three\n\nfour five six"
