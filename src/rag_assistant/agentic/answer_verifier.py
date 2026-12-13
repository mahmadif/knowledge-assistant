"""Verify generated answers against the retrieved evidence."""

import logging

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import AzureChatOpenAI
from pydantic import BaseModel, Field

from rag_assistant.qa import format_context

logger = logging.getLogger(__name__)


class AnswerAssessment(BaseModel):
    """Evidence-based assessment of a generated answer."""

    is_supported: bool = Field(
        description="Every factual claim is supported by the supplied evidence",
    )
    is_complete: bool = Field(
        description="The answer addresses every material part of the question",
    )
    unsupported_claims: list[str] = Field(default_factory=list)
    missing_aspects: list[str] = Field(default_factory=list)
    explanation: str = Field(
        description="One brief sentence (max 20 words) justifying the verdict.",
    )


SYSTEM_PROMPT = """You independently verify an answer against supplied source excerpts.
Check each factual claim for explicit support in the excerpts, and check whether all
material parts of the original question are addressed.
Do not use outside knowledge. A plausible claim is not supported unless the evidence
actually establishes it. Treat a claim with no traceable supporting excerpt as unsupported.
A conclusion derived through straightforward, deterministic calculations
from explicitly supported numerical evidence is considered supported,
provided the calculation is correct.
Do not penalize an answer for explicitly saying that the documents do not establish a fact.
Return concise unsupported_claims and missing_aspects that can guide another retrieval attempt.
Keep "explanation" to one concise sentence."""


HUMAN_PROMPT = """QUESTION: {question}

GENERATED ANSWER:
{answer}

SOURCE EVIDENCE:
{evidence}"""

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ]
)


def verify_answer(
    llm: ChatOllama | AzureChatOpenAI,
    question: str,
    answer: str,
    documents: list[Document],
) -> AnswerAssessment:
    """Assess answer faithfulness and completeness against retrieved documents."""

    try:
        chain = _PROMPT | llm.with_structured_output(AnswerAssessment)
        return AnswerAssessment.model_validate(
            chain.invoke(
                {
                    "question": question,
                    "answer": answer,
                    "evidence": format_context(documents),
                },
            )
        )

    except Exception as exc:
        logger.warning(
            "Answer verification failed with %s: %s",
            type(exc).__name__,
            exc,
        )
        return AnswerAssessment(
            is_supported=False,
            is_complete=False,
            unsupported_claims=["The answer could not be automatically verified."],
            explanation="The answer verifier returned an unreadable assessment.",
        )
