"""Answer generation."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

REFUSAL = "Sorry, I don't have much information about it."

QA_PROMPT_TEMPLATE = """
You are a bot answering questions about {topic}.
Answer the question based only on the following context, which can include text, images and tables:
{{context}}
Question: {{question}}
Don't answer if you are not sure and decline to answer and say "{refusal}"
Just return the helpful answer in as much as detailed possible.
Answer:
"""


def qa_prompt(topic: str = "the provided documents") -> str:
    """The grounded-QA prompt template, with ``{context}`` and ``{question}`` placeholders."""
    return QA_PROMPT_TEMPLATE.format(topic=topic, refusal=REFUSAL)


def local_prompt(context: str, question: str) -> str:
    """Prompt used by the small local generators."""
    return f"Context: {context}\nQuestion: {question}"


def bart_prompt(context: str, question: str) -> str:
    return (
        "Summarize the following context and answer the question.\n\n"
        f"Context:\n{context}\n\nQuestion:\n{question}"
    )


@lru_cache(maxsize=1)
def _gpt2() -> tuple[Any, Any]:
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    return GPT2Tokenizer.from_pretrained("gpt2"), GPT2LMHeadModel.from_pretrained("gpt2")


@lru_cache(maxsize=1)
def _bart() -> tuple[Any, Any]:
    from transformers import BartForConditionalGeneration, BartTokenizer

    name = "facebook/bart-large-cnn"
    return BartTokenizer.from_pretrained(name), BartForConditionalGeneration.from_pretrained(name)


def generate_gpt2(context: str, question: str, max_new_tokens: int = 200) -> str:
    """Continue the prompt with GPT-2 and return only the newly generated text."""
    tokenizer, model = _gpt2()
    inputs = tokenizer(local_prompt(context, question), return_tensors="pt", max_length=1024 - max_new_tokens, truncation=True)
    outputs = model.generate(
        **inputs, max_new_tokens=max_new_tokens, num_return_sequences=1, pad_token_id=tokenizer.eos_token_id
    )
    new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def generate_bart(context: str, question: str, max_length: int = 150) -> str:
    """Summarise the retrieved context with BART-large-CNN (used for the PDF text variant)."""
    tokenizer, model = _bart()
    inputs = tokenizer(bart_prompt(context, question), return_tensors="pt", max_length=1024, truncation=True)
    ids = model.generate(inputs["input_ids"], num_beams=4, max_length=max_length, early_stopping=True)
    return tokenizer.decode(ids[0], skip_special_tokens=True)


def generate_openai(
    context: str,
    question: str,
    api_key: str,
    model: str = "gpt-4",
    topic: str = "the provided documents",
    max_tokens: int = 1024,
) -> str:
    """Grounded answer from an OpenAI chat model."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import PromptTemplate
    from langchain_openai import ChatOpenAI

    chain = (
        PromptTemplate.from_template(qa_prompt(topic))
        | ChatOpenAI(model=model, api_key=api_key, max_tokens=max_tokens)
        | StrOutputParser()
    )
    return chain.invoke({"context": context, "question": question})


LOCAL_GENERATORS = {"gpt2": generate_gpt2, "bart": generate_bart}
