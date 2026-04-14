from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    chroma_persist_dir: str = "./chroma_db"
    chunk_size: int = 500
    chunk_overlap: int = 50
    collection_name: str = "support_docs"
    retriever_k: int = 4               # number of chunks to retrieve per query
    temperature: float = 0.0

    class Config:
        env_file = ".env"


settings = Settings()
