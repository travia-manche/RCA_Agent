"""Runtime configuration for AIFT.

Configuration comes from three layers, later layers winning:

1. Defaults declared on the Pydantic models in this module.
2. ``config/settings.yaml`` - non-secret, reviewable, version-controlled.
3. Environment variables prefixed ``AIFT_`` - secrets and per-deploy overrides.

Secrets are *only* ever read from the environment. Nothing sensitive should
appear in a YAML file that lives in git.

Typical use::

    from aift.config import get_settings

    settings = get_settings()
    print(settings.llm.rca_model)
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repository root, derived from this file's location:
#   src/aift/config.py -> src/aift -> src -> <root>
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
DEFAULT_SETTINGS_FILE = CONFIG_DIR / "settings.yaml"


# ---------------------------------------------------------------------------
# Section models
# ---------------------------------------------------------------------------


class LLMSettings(BaseModel):
    """Per-node model selection and sampling configuration.

    Each agent gets its own model and effort setting because the nodes have
    genuinely different shapes: extraction is high-volume and shallow, RCA is
    low-volume and is the only output an engineer will act on directly.
    """

    extraction_model: str = "claude-opus-5"
    history_model: str = "claude-opus-5"
    rca_model: str = "claude-opus-5"
    ticketing_model: str = "claude-opus-5"

    # Effort controls reasoning depth and total token spend. Valid values are
    # low | medium | high | xhigh | max.
    extraction_effort: str = "low"
    history_effort: str = "medium"
    rca_effort: str = "high"
    ticketing_effort: str = "low"

    max_tokens: int = 16000
    request_timeout_seconds: int = 180
    max_retries: int = 3


class IngestionSettings(BaseModel):
    """Limits and windowing for reading logs out of S3.

    These are deliberately hard caps rather than advisory budgets. A 2 GiB log
    file produced by a runaway retry loop should fail this stage loudly, not
    silently become a very large model invoice.
    """

    max_files_per_run: int = 200
    max_bytes_per_file: int = 256 * 1024 * 1024
    max_total_bytes_per_run: int = 1024 * 1024 * 1024
    context_lines_before: int = 5
    context_lines_after: int = 15
    max_excerpt_chars: int = 4000
    max_clusters_per_run: int = 40


class RAGSettings(BaseModel):
    """Index locations and hybrid-retrieval tuning.

    Two separate indexes with different lifecycles: incidents (synced from
    MySQL, answers "has this happened before?") and knowledge (runbooks and
    postmortems, answers "why does this happen and what fixes it?").
    """

    incident_index_path: Path = Path(".aift/index/incidents")
    knowledge_index_path: Path = Path(".aift/index/knowledge")
    knowledge_source_dir: Path = Path("knowledge_base")
    chunk_target_tokens: int = 600
    chunk_overlap_tokens: int = 80
    top_k_incidents: int = 8
    top_k_knowledge: int = 6
    dense_weight: float = 0.6
    sparse_weight: float = 0.4
    min_similarity: float = 0.35


class ThresholdSettings(BaseModel):
    """Confidence and similarity cut-offs that gate the graph's branches."""

    incident_match_similarity_floor: float = 0.55
    rca_min_confidence: float = 0.6
    rca_auto_approve_confidence: float = 0.85


class SafetySettings(BaseModel):
    """Controls on the system's only irreversible action: creating a ticket."""

    require_human_approval: bool = True
    dry_run: bool = False
    max_tickets_per_run: int = 10
    max_tickets_per_hour: int = 50


class ObservabilitySettings(BaseModel):
    """Logging and tracing configuration."""

    log_level: str = "INFO"
    log_format: str = "json"
    trace_enabled: bool = True


class DatabaseSettings(BaseModel):
    """MySQL connection parameters for the incident store.

    ``password`` is a ``SecretStr`` so it does not leak into logs, tracebacks,
    or ``repr()`` output. Call ``.get_secret_value()`` only at the point of use.
    """

    host: str = "localhost"
    port: int = 3306
    user: str = "aift"
    password: SecretStr = SecretStr("")
    database: str = "incidents"
    echo_sql: bool = False

    # Optional full DSN. When set, it wins over the individual fields above -
    # convenient for managed databases that hand you a single URL.
    url: str | None = None

    def sqlalchemy_url(self) -> str:
        """Build the SQLAlchemy connection URL.

        Returns:
            A ``mysql+pymysql://`` DSN, or the explicitly configured ``url``
            when one was supplied.
        """
        if self.url:
            return self.url
        pwd = self.password.get_secret_value()
        return f"mysql+pymysql://{self.user}:{pwd}@{self.host}:{self.port}/{self.database}?charset=utf8mb4"


class S3Settings(BaseModel):
    """Where pipeline logs live.

    Credentials are intentionally absent: boto3 resolves them from the standard
    chain (environment, shared config, instance role). Putting AWS keys in
    application config is how they end up in git.
    """

    bucket: str = ""
    prefix_template: str = "logs/{run_id}/"
    region: str | None = None
    endpoint_url: str | None = None  # set for MinIO / LocalStack


class TicketingSettings(BaseModel):
    """Ticketing backend configuration.

    ``provider`` selects the adapter in ``aift.ticketing``. The ``memory``
    provider is the default so the full pipeline runs end to end with no
    external dependency.
    """

    provider: str = "memory"  # memory | jira | servicenow
    base_url: str | None = None
    project_key: str = "OPS"
    user_email: str | None = None
    api_token: SecretStr = SecretStr("")
    default_assignee: str | None = None


class Settings(BaseSettings):
    """Top-level application settings.

    Prefer :func:`get_settings` over constructing this directly - it caches the
    result and applies the YAML layer.
    """

    model_config = SettingsConfigDict(
        env_prefix="AIFT_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    anthropic_api_key: SecretStr = SecretStr("")
    voyage_api_key: SecretStr = SecretStr("")

    llm: LLMSettings = Field(default_factory=LLMSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    rag: RAGSettings = Field(default_factory=RAGSettings)
    thresholds: ThresholdSettings = Field(default_factory=ThresholdSettings)
    safety: SafetySettings = Field(default_factory=SafetySettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    s3: S3Settings = Field(default_factory=S3Settings)
    ticketing: TicketingSettings = Field(default_factory=TicketingSettings)

    # Where LangGraph checkpoints live. SQLite by default so the system is
    # runnable with zero infrastructure; point at Postgres for production.
    checkpoint_db: Path = Path(".aift/checkpoints.sqlite")

    def resolve_path(self, path: Path) -> Path:
        """Resolve a possibly-relative configured path against the repo root.

        Relative paths in config files are much easier to read than absolute
        ones, but they must not depend on the caller's working directory.

        Args:
            path: A path from configuration, absolute or relative.

        Returns:
            An absolute path.
        """
        return path if path.is_absolute() else (PROJECT_ROOT / path)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _load_yaml_layer(path: Path) -> dict[str, Any]:
    """Read a YAML config file, tolerating absence.

    Args:
        path: Path to a YAML file.

    Returns:
        The parsed mapping, or an empty dict when the file does not exist or is
        empty. A missing settings file is a valid state - the defaults on the
        models are a complete configuration on their own.
    """
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


@functools.lru_cache(maxsize=1)
def get_settings(settings_file: Path | None = None) -> Settings:
    """Load (and cache) application settings.

    Layering, lowest precedence first: model defaults, then ``settings.yaml``,
    then ``AIFT_``-prefixed environment variables.

    Args:
        settings_file: Override the YAML layer. Primarily for tests.

    Returns:
        A fully populated, cached :class:`Settings` instance. The cache means
        config is read once per process; call :func:`reset_settings_cache` in
        tests that need to re-read it.
    """
    path = settings_file or Path(os.getenv("AIFT_SETTINGS_FILE", DEFAULT_SETTINGS_FILE))
    yaml_layer = _load_yaml_layer(path)
    # Pydantic-settings applies environment variables on top of whatever we
    # pass as keyword arguments, so env wins over YAML automatically.
    return Settings(**yaml_layer)


def reset_settings_cache() -> None:
    """Clear the settings cache.

    Only useful in tests, where a single process legitimately needs to load
    several different configurations.
    """
    get_settings.cache_clear()
