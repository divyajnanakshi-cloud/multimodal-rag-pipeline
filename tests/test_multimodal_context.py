from langchain_core.documents import Document

from mmrag.pipelines.multimodal import assemble_context, img_tag
from mmrag.retrieve import ContextBuilder


def _words(s):
    return len(s.split())


def test_assemble_context_description_mode(tmp_path):
    from PIL import Image

    Image.new("RGB", (4, 4), "red").save(tmp_path / "g_page_1_image_1.png")
    docs = [
        Document(page_content="summary", metadata={"id": "t1", "type": "text", "original_content": "full text one", "source": "g.pdf"}),
        Document(page_content="a red square", metadata={"id": "i1", "type": "image", "original_content": "g_page_1_image_1.png", "source": "g.pdf", "page_number": 1}),
        Document(page_content="ignored", metadata={"id": "i2", "type": "image", "original_content": "missing.png", "source": "g.pdf", "page_number": 2}),
    ]
    builder = ContextBuilder(max_tokens=1000, completion_tokens=10, count_tokens=_words)
    images = assemble_context(docs, builder, str(tmp_path), image_mode="description", max_images=1)
    assert len(images) == 1
    combined = builder.combined()
    assert "[text]full text one" in combined
    assert "[image]a red square" in combined
    assert "ignored" not in combined


def test_assemble_context_inline_skips_unreadable_image(tmp_path):
    docs = [Document(page_content="[0.1]", metadata={"id": "i", "type": "image", "original_content": "nope.png", "source": "x.pdf"})]
    builder = ContextBuilder(count_tokens=_words)
    assert assemble_context(docs, builder, str(tmp_path), image_mode="inline") == []
    assert builder.contexts == []


def test_img_tag():
    assert img_tag("abc") == '<img src="data:image/png;base64,abc" />'
