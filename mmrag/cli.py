"""Command-line interface.

Examples::

    # local, no API key: Markdown or text PDFs
    python -m mmrag text index --data-dir data/docs --type md
    python -m mmrag text query "What does chapter 2 say about X?" --generator gpt2
    python -m mmrag text compare apple orange

    # multimodal PDFs (text + images)
    python -m mmrag mm index data/pdfs/guide.pdf --variant single
    python -m mmrag mm index data/pdfs/*.pdf --variant open-source
    python -m mmrag mm query "Explain the sequence of a stroke"
"""

from __future__ import annotations

import argparse
import glob
import sys
from typing import Sequence

from mmrag.config import Settings


def _expand(paths: Sequence[str]) -> list[str]:
    """Expand shell-style globs (Windows shells do not expand them)."""
    out: list[str] = []
    for p in paths:
        matches = sorted(glob.glob(p))
        out.extend(matches if matches else [p])
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mmrag", description="RAG over PDFs and Markdown with text and images.")
    parser.add_argument("--config", help="YAML file overriding configs/default.yaml values")
    sub = parser.add_subparsers(dest="pipeline", required=True)

    text = sub.add_parser("text", help="local text pipeline (Sentence-Transformers + GPT-2/BART)")
    tsub = text.add_subparsers(dest="action", required=True)
    t_index = tsub.add_parser("index", help="chunk, embed and store documents")
    t_index.add_argument("--data-dir", required=True, help="folder with .md or .pdf files")
    t_index.add_argument("--type", choices=["md", "pdf"], default="md")
    t_index.add_argument("--store-dir", help="where to save the index")
    t_query = tsub.add_parser("query", help="answer a question from the stored index")
    t_query.add_argument("question")
    t_query.add_argument("--generator", choices=["gpt2", "bart"], default="gpt2")
    t_query.add_argument("--store-dir")
    t_cmp = tsub.add_parser("compare", help="embedding distance between two words")
    t_cmp.add_argument("word1")
    t_cmp.add_argument("word2")

    mm = sub.add_parser("mm", help="multimodal PDF pipelines (text + images)")
    msub = mm.add_subparsers(dest="action", required=True)
    m_index = msub.add_parser("index", help="extract, summarise, embed and index PDFs")
    m_index.add_argument("pdfs", nargs="+", help="PDF files (globs allowed)")
    m_index.add_argument("--variant", choices=["single", "clip-separate", "clip-combined", "open-source"],
                         default="single")
    m_index.add_argument("--index-dir")
    m_index.add_argument("--image-dir")
    m_query = msub.add_parser("query", help="answer a question from a multimodal index")
    m_query.add_argument("question")
    m_query.add_argument("--index-dir")
    m_query.add_argument("--image-dir")
    m_query.add_argument("--topic", help='subject for the prompt, e.g. "badminton"')
    m_query.add_argument("--no-llm", action="store_true", help="only print the retrieved context")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings.from_yaml(args.config)
    for attr in ("store_dir", "index_dir", "image_dir", "topic"):
        value = getattr(args, attr, None)
        if value:
            setattr(settings, attr, value)

    if args.pipeline == "text":
        from mmrag.pipelines import local_text

        if args.action == "index":
            local_text.build_text_index(args.data_dir, args.type, settings)
        elif args.action == "query":
            result = local_text.query_text_index(args.question, settings, args.generator)
            if result is None:
                print("Unable to find matching results.")
                return 1
            print(f"Context:\n{result.context}\n")
            print(f"Response: {result.answer}\nSources: {result.sources}")
        else:
            distance = local_text.embedding_distance(args.word1, args.word2, settings)
            print(f"Comparing ({args.word1}, {args.word2}): {distance:.4f}")
        return 0

    from mmrag.pipelines import multimodal

    if args.action == "index":
        multimodal.build_index(_expand(args.pdfs), args.variant, settings)
        return 0
    result = multimodal.answer_question(args.question, settings, with_llm=not args.no_llm)
    print("Sources:")
    for src in result.sources:
        print(f"  - {src}")
    if result.answer is None:
        print(f"\nRetrieved context:\n{result.context}")
    else:
        print(f"\nAnswer:\n{result.answer}")
    if result.images_b64:
        print(f"\n{len(result.images_b64)} relevant image(s) retrieved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
