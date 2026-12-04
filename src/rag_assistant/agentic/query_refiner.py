"""Generate targeted follow-up searches for missing evidence."""

import logging

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import AzureChatOpenAI
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class RefinedQueries(BaseModel):
    """Search queries intended to retrieve specifically missing evidence."""

    queries: list[str] = Field(
        default_factory=list,
        max_length=4,
        description="Up to three distinct queries that target only the missing information.",
    )


SYSTEM_PROMPT = """You formulate search queries for a document knowledge base.
Create up to three concise, distinct queries that target only the missing information.
Preserve important names, terms, dates, and policy terminology from the original question.
Do not answer the question. Avoid repeating a query that has already been tried.
Return an empty list if no useful targeted query can be formulated."""


_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "ORIGINAL QUESTION:\n{question}\n\n"
            "MISSING INFORMATION:\n{missing_information}\n\n"
            "PREVIOUS QUERIES (do not repeat):\n{previous_queries}",
        ),
    ]
)


def refine_queries(
    llm: ChatOllama | AzureChatOpenAI,
    question: str,
    missing_information: list[str],
    previous_queries: list[str],
) -> list[str]:
    """Generate new search queries targeting the missing information.
    Return targeted follow-up queries, with deterministic fallback queries."""
    try:
        chain = _PROMPT | llm.with_structured_output(RefinedQueries)
        refined_queries = RefinedQueries.model_validate(
            chain.invoke(
                {
                    "question": question,
                    "missing_information": missing_information,
                    "previous_queries": previous_queries,
                },
            )
        )
        queries = refined_queries.queries
    except Exception as exc:
        logger.warning(
            "Query refiner failed (%s: %s). Falling back to basic query construction.",
            type(exc).__name__,
            exc,
        )
        queries = []

    seen: set[str] = {query.casefold().strip() for query in previous_queries}
    cleaned = []
    for query in queries:
        query = query.strip()
        if query and query.casefold() not in seen:
            cleaned.append(query)
            seen.add(query.casefold())

    if not cleaned:
        logger.info(
            "No valid queries generated. Falling back to basic query construction: "
            "combining the original question with the first missing-information item."
        )
        for missing in missing_information:
            candidate = f"{question} {missing}".strip()
            if candidate.casefold() not in seen:
                cleaned.append(candidate)
                break

    return cleaned[:3]
