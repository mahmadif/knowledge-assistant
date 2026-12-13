"""Grade retrieved evidence for relevance and question-level sufficiency."""

import logging

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import AzureChatOpenAI
from pydantic import BaseModel, Field

from rag_assistant.qa import format_context

logger = logging.getLogger(__name__)


class RetrievalAssessment(BaseModel):
    """Assessment of the complete retrieved evidence set."""

    relevant: bool = Field(
        description="True if at least one passage is related to the question.",
    )
    sufficient: bool = Field(
        description="True ONLY if passages explicitly answer every part of the question.",
    )
    missing_information: list[str] = Field(
        default_factory=list,
        description="Short searchable phrases for missing facts. Empty list if sufficient=true.",
    )
    explanation: str = Field(
        default="",
        description="One brief sentence (max 20 words) justifying the verdict.",
    )


SYSTEM_PROMPT = """You evaluate retrieved passages for a document-grounded QA system.
Assess all passages collectively against every part of the user's question.

Rules:
- "relevant": true if at least one passage is meaningfully related to the question.
- "sufficient": true ONLY if the passages contain explicit evidence for EVERY material part of the question. 
Relevance alone IS NOT sufficiency.
- Do not use outside knowledge or assume unmentioned policies exist.
- Be conservative: set "sufficient" to false if any important condition, threshold, or step is missing.
- "missing_information": If "sufficient" is false, provide 1-3 short, keyword-rich search queries for the missing facts
 (not full narrative sentences). If "sufficient" is true, return [].
- "explanation": One concise sentence justifying the verdict."""

HUMAN_PROMPT = """QUESTION: {question}

RETRIEVED CONTEXT:
{context}"""

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ]
)


def grade_retrieval(
    llm: ChatOllama | AzureChatOpenAI,
    question: str,
    documents: list[Document],
) -> RetrievalAssessment:
    """Evaluate relevance and completeness of retrieved documents."""
    if not documents:
        return RetrievalAssessment(
            relevant=False,
            sufficient=False,
            missing_information=[question],
            explanation="No documents were retrieved.",
        )

    try:
        chain = _PROMPT | llm.with_structured_output(RetrievalAssessment)
        return RetrievalAssessment.model_validate(
            chain.invoke(
                {"question": question, "context": format_context(documents)},
            )
        )
    except Exception as exc:
        logger.warning(
            "Retrieval grader failed (%s: %s). Falling back to unreadable assessment.",
            type(exc).__name__,
            exc,
        )
        # malformed grading output must not be treated as sufficient.
        return RetrievalAssessment(
            relevant=True,
            sufficient=False,
            missing_information=[question],
            explanation="The retrieval grader returned an unreadable assessment.",
        )
