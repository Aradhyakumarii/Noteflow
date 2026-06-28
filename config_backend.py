from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    whisper_model: str = "base"
    embedding_model: str = "text-embedding-3-small"
    gpt_model: str = "gpt-4"
    chunk_size: int = 512
    chunk_overlap: int = 64
    database_url: str = "postgresql://noteflow:noteflow@localhost:5432/noteflow"
    embedding_dimensions: int = 1536
    vector_store_path: Path = PROJECT_ROOT / "data" / "vector_store"
    transcripts_path: Path = PROJECT_ROOT / "data" / "transcripts"

    def ensure_dirs(self) -> None:
        self.transcripts_path.mkdir(parents=True, exist_ok=True)


settings = Settings()
