"""Analyze and, when useful, decompose user's question."""

import logging
from typing import Literal

from langchain.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import AzureChatOpenAI
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class QueryAnalysis(BaseModel):
    """Structured query-analysis result."""

    complexity: Literal["simple", "multi_hop", "ambiguous"] = Field(
        description="Must be 'simple', 'multi_hop', or 'ambiguous'."
    )
    sub_questions: list[str] = Field(
        default_factory=list,
        description="Empty list if 'simple' or 'ambiguous'. Independent search questions if 'multi_hop'.",
    )
    explanation: str = Field(description="One short sentence explaining the classification or what info is missing.")


SYSTEM_PROMPT = """You are a query analyzer for a company knowledge assistant.
Classify the user's question and output valid JSON matching the schema.

Rules:
1. "simple": Answerable from a single policy or engineering guide (even if asking two details from that same document). 
Set "sub_questions" to [].
2. "multi_hop": Requires combining rules or thresholds from TWO OR MORE DIFFERENT policies or domains 
(e.g., HR rules + finance approval rules, or onboarding + database access). 
Split into 2-3 short, self-contained search questions in "sub_questions". Do NOT answer or guess facts.
3. "ambiguous": Missing critical context (such as system, environment, role, or policy type) needed to search 
effectively. Set "sub_questions" to [] and state what is missing in "explanation".

Keep "explanation" to one concise sentence."""

HUMAN_PROMPT = """USER'S QUESTION: {question}"""

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ]
)


def analyze_query(llm: ChatOllama | AzureChatOpenAI, question: str) -> QueryAnalysis:
    """Analyze a question; return a safe single-query fallback on parsing failure."""
    try:
        chain = _PROMPT | llm.with_structured_output(QueryAnalysis)
        return QueryAnalysis.model_validate(
            chain.invoke({"question": question}),
        )
    except Exception as exc:
        logger.warning(
            "Query analysis failed (%s: %s). Falling back to simple query.",
            type(exc).__name__,
            exc,
        )
        return QueryAnalysis(
            complexity="simple",
            sub_questions=[],
            explanation="Fallback to simple query due to analysis error.",
        )
