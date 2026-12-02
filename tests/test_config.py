"""Tests for the Pydantic-based application settings."""

import pytest
from pydantic import ValidationError

from rag_assistant.config import Settings

ENV_VARS = tuple(
    str(field.validation_alias or field.alias or field_name).upper()
    for field_name, field in Settings.model_fields.items()
)


@pytest.fixture
def clean_environment(monkeypatch):
    """Remove application environment variables for isolated settings tests."""
    for variable in ENV_VARS:
        monkeypatch.delenv(variable, raising=False)


def make_settings(**overrides):
    """Create settings without reading a repository-level .env file."""
    return Settings(_env_file=None, **overrides)


def test_default_settings(clean_environment):
    settings = make_settings()

    assert settings.llm_provider == "ollama"
    assert settings.ollama_model == "qwen2.5:3b"
    assert settings.ollama_base_url == "http://localhost:11434"

    assert settings.chroma_persist_dir == "./chroma_db"
    assert settings.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.chunk_size == 1000
    assert settings.chunk_overlap == 150
    assert settings.data_dir == "./data"
    assert settings.retrieval_k == 3

    assert settings.agentic_rag_enabled is False
    assert settings.max_retrieval_iterations == 2
    assert settings.additional_retrieval_k == 3
    assert settings.max_verification_retries == 1

    assert settings.azure_endpoint == ""
    assert settings.azure_api_key == ""
    assert settings.azure_api_version == "2024-10-21"
    assert settings.azure_deployment == ""


def test_environment_variables_are_loaded_and_typed(clean_environment, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("CHUNK_SIZE", "1200")
    monkeypatch.setenv("CHUNK_OVERLAP", "200")
    monkeypatch.setenv("RETRIEVAL_K", "5")
    monkeypatch.setenv("AGENTIC_RAG_ENABLED", "true")
    monkeypatch.setenv("MAX_RETRIEVAL_ITERATIONS", "4")
    monkeypatch.setenv("ADDITIONAL_RETRIEVAL_K", "6")
    monkeypatch.setenv("MAX_VERIFICATION_RETRIES", "2")

    settings = make_settings()

    assert settings.chunk_size == 1200
    assert isinstance(settings.chunk_size, int)
    assert settings.chunk_overlap == 200
    assert settings.retrieval_k == 5
    assert settings.agentic_rag_enabled is True
    assert isinstance(settings.agentic_rag_enabled, bool)
    assert settings.max_retrieval_iterations == 4
    assert settings.additional_retrieval_k == 6
    assert settings.max_verification_retries == 2


def test_azure_environment_aliases_are_preserved(clean_environment, monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-api-key")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-01-01")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "test-deployment")

    settings = make_settings()

    assert settings.azure_endpoint == "https://example.openai.azure.com/"
    assert settings.azure_api_key == "test-api-key"
    assert settings.azure_api_version == "2025-01-01"
    assert settings.azure_deployment == "test-deployment"


def test_confluence_environment_variables_are_loaded(clean_environment, monkeypatch):
    monkeypatch.setenv("CONFLUENCE_URL", "https://example.atlassian.net")
    monkeypatch.setenv("CONFLUENCE_USERNAME", "user@example.com")
    monkeypatch.setenv("CONFLUENCE_API_TOKEN", "test-token")
    monkeypatch.setenv("CONFLUENCE_SPACE_KEY", "DEMO")

    settings = make_settings()

    assert settings.confluence_url == "https://example.atlassian.net"
    assert settings.confluence_username == "user@example.com"
    assert settings.confluence_api_token == "test-token"
    assert settings.confluence_space_key == "DEMO"


def test_settings_can_be_loaded_from_env_file(clean_environment, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=ollama\nCHUNK_SIZE=1400\nAGENTIC_RAG_ENABLED=true\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.llm_provider == "ollama"
    assert settings.chunk_size == 1400
    assert settings.agentic_rag_enabled is True


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("chunk_size", 0),
        ("chunk_size", -1),
        ("chunk_overlap", -1),
        ("retrieval_k", 0),
        ("retrieval_k", -1),
        ("additional_retrieval_k", 0),
        ("additional_retrieval_k", -1),
        ("max_retrieval_iterations", -1),
        ("max_verification_retries", -1),
    ],
)
def test_numeric_field_constraints(clean_environment, field, value):
    with pytest.raises(ValidationError):
        make_settings(**{field: value})


def test_chunk_overlap_must_be_smaller_than_chunk_size(clean_environment):
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP must be smaller"):
        make_settings(chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValidationError, match="CHUNK_OVERLAP must be smaller"):
        make_settings(chunk_size=100, chunk_overlap=101)


def test_chunk_overlap_equal_to_chunk_size_is_invalid(clean_environment):
    with pytest.raises(ValidationError):
        make_settings(chunk_size=150, chunk_overlap=150)


def test_supported_llm_providers_are_enforced(clean_environment):
    assert make_settings(llm_provider="ollama").llm_provider == "ollama"
    assert make_settings(llm_provider="azure").llm_provider == "azure"

    with pytest.raises(ValidationError):
        make_settings(llm_provider="openai")


def test_settings_are_immutable(clean_environment):
    settings = make_settings()

    with pytest.raises(ValidationError):
        settings.chunk_size = 2000


def test_ollama_configuration_validation_succeeds(clean_environment):
    settings = make_settings(llm_provider="ollama", ollama_model="qwen2.5:3b")

    settings.validate_llm_configs()


def test_ollama_configuration_validation_rejects_empty_model(clean_environment):
    settings = make_settings(llm_provider="ollama", ollama_model="")

    with pytest.raises(RuntimeError, match="OLLAMA_MODEL"):
        settings.validate_llm_configs()


def test_azure_configuration_validation_succeeds(clean_environment):
    settings = make_settings(
        llm_provider="azure",
        azure_endpoint="https://example.openai.azure.com/",
        azure_api_key="test-api-key",
        azure_deployment="test-deployment",
    )

    settings.validate_llm_configs()


def test_azure_configuration_validation_reports_missing_values(clean_environment):
    settings = make_settings(llm_provider="azure")

    with pytest.raises(RuntimeError) as exc_info:
        settings.validate_llm_configs()

    message = str(exc_info.value)
    assert "AZURE_OPENAI_ENDPOINT" in message
    assert "AZURE_OPENAI_API_KEY" in message
    assert "AZURE_OPENAI_DEPLOYMENT" in message


def test_extra_env_file_entries_are_ignored(clean_environment, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=ollama\nUNRECOGNIZED_SETTING=ignored\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.llm_provider == "ollama"
    assert not hasattr(settings, "unrecognized_setting")
