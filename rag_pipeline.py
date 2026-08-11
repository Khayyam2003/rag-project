"""
Core RAG logic: retrieve relevant chunks, build a strictly-grounded prompt,
call the LLM, and return the answer together with the source citations that
were actually offered to the model (so citations are always traceable).
"""
from dataclasses import dataclass
from typing import List, Dict

import config
import llm_provider
from vector_store import VectorStore

SYSTEM_INSTRUCTIONS = """You are a careful assistant that answers ONLY using the CONTEXT provided below.
Rules:
1. If the answer is not contained in the context, say "I don't have enough information in the provided documents to answer that." Do not use outside knowledge.
2. Every claim you make must be supported by the context.
3. After each sentence or claim, cite the source using the bracket format [Source: <filename>, page <n>] exactly as given in the context blocks. If a context block has no page, omit the page part.
4. Be concise and directly answer the question first, then add supporting detail.
"""


@dataclass
class RAGAnswer:
    answer: str
    sources: List[Dict]


def _format_context(hits: List[Dict]) -> str:
    blocks = []
    for h in hits:
        loc = f"{h['source']}" + (f", page {h['page']}" if h.get("page") else "")
        blocks.append(f"[Source: {loc}]\n{h['text']}")
    return "\n\n---\n\n".join(blocks)


def build_prompt(question: str, hits: List[Dict]) -> str:
    context = _format_context(hits)
    return (
        f"{SYSTEM_INSTRUCTIONS}\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        f"ANSWER (grounded strictly in the context above, with citations):"
    )


class RAGPipeline:
    def __init__(self):
        self.store = VectorStore()

    def ask(self, question: str, top_k: int = None) -> RAGAnswer:
        top_k = top_k or config.TOP_K
        hits = self.store.query(question, top_k)

        if not hits:
            return RAGAnswer(
                answer="I don't have enough information in the provided documents to answer that.",
                sources=[],
            )

        prompt = build_prompt(question, hits)
        answer_text = llm_provider.generate(prompt)
        return RAGAnswer(answer=answer_text, sources=hits)
