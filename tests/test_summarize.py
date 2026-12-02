import numpy as np
import pytest

from mmrag.summarize import most_representative_index, split_sentences, summarize_text_extractive, vector_to_text


class BagOfWordsEncoder:
    """Deterministic stand-in for Sentence-Transformers."""

    vocab = ["fashion", "cycle", "style", "trend", "badminton"]

    def encode(self, sentences):
        return np.array([[s.lower().count(w) + 1e-3 for w in self.vocab] for s in sentences])


def test_split_sentences_drops_empty():
    assert split_sentences("One. Two. ") == ["One", "Two"]
    assert split_sentences("   ") == []


def test_most_representative_index():
    sim = np.array([[1.0, 0.2, 0.1], [0.2, 1.0, 0.9], [0.1, 0.9, 1.0]])
    assert most_representative_index(sim) in (1, 2)
    assert most_representative_index(np.array([[1.0]])) == 0
    with pytest.raises(ValueError):
        most_representative_index(np.zeros((2, 3)))


def test_extractive_summary_picks_central_sentence():
    text = "The fashion cycle has stages. A trend rises in the fashion cycle. Badminton is a sport"
    summary = summarize_text_extractive(text, chunk_size=500, overlap=0, encoder=BagOfWordsEncoder())
    assert "fashion cycle" in summary
    assert "Badminton" not in summary


def test_vector_to_text():
    assert vector_to_text([0.5, 1.0]) == "[0.5, 1.0]"
