from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    line_channel_secret: str
    line_channel_access_token: str

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    ollama_timeout: float = 120.0

    system_prompt: str = (
        "你是一個親切且專業的繁體中文 AI 助理，請用簡潔清楚的方式回答問題。"
    )
    max_history_turns: int = 10
    ai_watchlist: str = "2330,2317,2382,NVDA,AVGO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
