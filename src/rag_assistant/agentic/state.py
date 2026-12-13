"""State container for the self-reflective RAG workflow."""

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field


class RAGState(BaseModel):
    """Mutable state shared by the stages of one agentic RAG request."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    question: str
    retrieval_queries: list[str] = Field(default_factory=list)
    retrieved_documents: list[Document] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    retrieval_iterations: int = Field(default=0, ge=0)
    verification_retries: int = Field(default=0, ge=0)
    answer: str = ""
    final_decision: str = "in_progress"
