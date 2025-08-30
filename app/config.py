# app/config.py
import os
from pydantic import Field
from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import Optional

# --- NEW: Determine which .env file to load ---
# Defaults to '.env' if the ENV_FILE environment variable is not set.
env_file_name = os.getenv("ENV_FILE", ".env")
env_file_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), env_file_name)


class Settings(BaseSettings):
    # API Keys
    openai_api_key: str

    # Milvus Settings
    # milvus_host: str = "milvus-standalone"   # change to this in prod
    milvus_host: str = "localhost" # change to the milvus-standalone in prod
    milvus_port: int = 19530
    milvus_uri: Optional[str] = None

    # PostgreSQL Settings
    postgres_host: str
    postgres_user: str
    postgres_password: str
    postgres_db: str
    postgres_table: str
    postgres_feedback_table: str
    postgres_user_queries_table: str
    postgres_port: int = 5432

    # Redis Settings
    redis_host: str = "redis" 
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: Optional[str] = None

    # Model and Collection settings
    embedding_model_name: str = 'sentence-transformers/paraphrase-mpnet-base-v2'
    milvus_collection_name: str = "mylava_support_vector"
    vector_dimension: int = 768
    INDICLID_MODEL_PATH: str

    # Session settings
    session_ttl: int = 3600  # Session TTL in seconds (1 hour)

    def __init__(self, **values):
        super().__init__(**values)
        # Construct the Milvus URI after loading other variables
        self.milvus_uri = f"tcp://{self.milvus_host}:{self.milvus_port}"

    class Config:
        # Use the dynamically determined path
        env_file = env_file_path
        env_file_encoding = 'utf-8'

@lru_cache()
def get_settings():
    return Settings()

settings = get_settings()
