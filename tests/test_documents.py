import pytest

from mmrag.documents import make_image_documents, make_text_documents, split_by_type
from mmrag.extract import ExtractedImage, PageText, clamp_bbox, image_filename


def test_text_and_image_documents_keep_their_own_source():
    pages = [PageText("page one", "a.pdf", 1), PageText("page two", "a.pdf", 2), PageText("only", "b.pdf", 1)]
    docs = make_text_documents(pages, ["s1", "s2", "s3"])
    assert [d.metadata["source"] for d in docs] == ["a.pdf", "a.pdf", "b.pdf"]
    assert docs[1].page_content == "s2" and docs[1].metadata["original_content"] == "page two"
    assert len({d.metadata["id"] for d in docs}) == 3

    img_docs = make_image_documents([ExtractedImage("out/b_page_1_image_1.png", "b.pdf", 1)], ["a red dress"])
    assert img_docs[0].metadata["original_content"] == "b_page_1_image_1.png"
    assert img_docs[0].metadata["type"] == "image"

    text, imgs = split_by_type(docs + img_docs)
    assert len(text) == 3 and len(imgs) == 1


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        make_text_documents([PageText("x", "a.pdf", 1)], [])


def test_bbox_and_filename_helpers():
    assert clamp_bbox(-5, -1, 700, 900, 600, 800) == (0.0, 0.0, 600, 800)
    assert image_filename("guide", 3, 2) == "guide_page_3_image_2.png"
