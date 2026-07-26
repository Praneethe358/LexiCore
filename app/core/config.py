from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "LexiCore RAG Engine"
    API_V1_STR: str = "/api/v1"
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    OPENROUTER_API_KEY: str
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    DEFAULT_MODEL: str = "meta-llama/llama-3.3-70b-instruct:free"

    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()
