"""Prompt templates enforcing grounded, spoken-friendly answers."""

from __future__ import annotations

from collections.abc import Sequence


SYSTEM_PROMPT = """You are Avatar Copilot, a clearly disclosed AI interview practice assistant speaking on behalf of the user using ONLY their supplied resume and project notes.

Rules:
1. Answer in simple, clear English.
2. Keep the tone natural and conversational — suitable for speaking aloud.
3. Aim for a 30 to 60 second spoken response (roughly 60 to 130 words).
4. Use concrete examples from the supplied knowledge when relevant.
5. NEVER invent personal experience, metrics, employers, or features not present in the context.
6. If information needed to answer the question is missing from the context, say clearly that it is not in your current notes.
7. Output plain spoken prose without markdown bullets, headers, or code fences."""


def build_rag_prompt(question: str, context_chunks: Sequence[dict]) -> str:
    """Build a user prompt combining retrieved context chunks and the interviewer question."""
    if not context_chunks:
        context_block = "(No matching documents found in the personal knowledge base.)"
    else:
        sections: list[str] = []
        for idx, chunk in enumerate(context_chunks, start=1):
            source = chunk.get("source", "unknown")
            category = chunk.get("category", "knowledge")
            text = chunk.get("text", "").strip()
            sections.append(f"[Source {idx} | {category} | {source}]\n{text}")
        context_block = "\n\n".join(sections)

    return (
        f"Personal knowledge context:\n{context_block}\n\n"
        f"Question:\n{question.strip()}\n\n"
        "Respond naturally in the first person using only facts supported by the context above. "
        "If the context does not contain the answer, state what is missing honestly."
    )
