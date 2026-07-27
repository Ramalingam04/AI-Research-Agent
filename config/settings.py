from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    app_name: str = "AI Research Assistant"
    database_url: str = "sqlite:///./data/metadata.db"
    vector_db_dir: str = "./data/vector_db"
    upload_dir: str = "./data/raw_documents"
    openai_api_key: str = ""

    class Config:
        env_file = ".env"

settings = Settings()