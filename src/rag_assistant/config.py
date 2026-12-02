"""Application settings loaded and validated from environment variables."""

from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
        populate_by_name=True,
    )

    # LLM provider settings
    llm_provider: Literal["ollama", "azure"] = "ollama"
    ollama_model: str = "qwen2.5:3b"
    ollama_base_url: str = "http://localhost:11434"

    # Indexing settings
    chroma_persist_dir: str = "./chroma_db"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)
    data_dir: str = "./data"

    # Retrieval settings
    retrieval_k: int = Field(default=3, gt=0)

    # Agentic RAG settings (disabled by default)
    agentic_rag_enabled: bool = False
    max_retrieval_iterations: int = Field(default=2, ge=0)
    additional_retrieval_k: int = Field(default=3, gt=0)
    max_verification_retries: int = Field(default=1, ge=0)

    # Azure settings. Explicit aliases preserve the existing environment
    # variable names used by the repository.
    azure_endpoint: str = Field(default="", validation_alias="AZURE_OPENAI_ENDPOINT")
    azure_api_key: str = Field(default="", validation_alias="AZURE_OPENAI_API_KEY")
    azure_api_version: str = Field(
        default="2024-10-21",
        validation_alias="AZURE_OPENAI_API_VERSION",
    )
    azure_deployment: str = Field(default="", validation_alias="AZURE_OPENAI_DEPLOYMENT")

    # Confluence settings
    confluence_url: str = ""
    confluence_username: str = ""
    confluence_api_token: str = ""
    confluence_space_key: str = ""

    @model_validator(mode="after")
    def validate_chunk_configuration(self) -> "Settings":
        """Ensure chunk overlap is smaller than the chunk size."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    def validate_llm_configs(self) -> None:
        """Raise an error if the selected LLM provider is not fully configured."""
        if self.llm_provider == "azure":
            required = {
                "AZURE_OPENAI_ENDPOINT": self.azure_endpoint,
                "AZURE_OPENAI_API_KEY": self.azure_api_key,
                "AZURE_OPENAI_DEPLOYMENT": self.azure_deployment,
            }
        else:
            required = {"OLLAMA_MODEL": self.ollama_model}

        missing = [key for key, value in required.items() if not value]

        if missing:
            raise RuntimeError(f"Missing settings for LLM_PROVIDER={self.llm_provider}: " + ", ".join(missing))


settings = Settings()
