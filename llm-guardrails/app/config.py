from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str = ""
    guardrails_strict: bool = True
    max_output_tokens: int = 1000
    blocked_topics: str = "violence,self-harm,illegal-activity"
    # Prompt injection detection sensitivity (0.0–1.0)
    injection_sensitivity: float = 0.8
    # Max input tokens before we reject (cost + abuse guard)
    max_input_tokens: int = 4000

    @property
    def blocked_topic_list(self) -> list[str]:
        return [t.strip().lower() for t in self.blocked_topics.split(",") if t.strip()]

    class Config:
        env_file = ".env"


settings = Settings()
