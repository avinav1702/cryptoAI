"""Application settings loaded from environment variables.

All settings have sensible defaults so the app works out of the box
with only Ollama running locally.
"""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central config — override any value via .env or environment variable."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ---------------------------------------------------------------------------
    # Ollama (local LLM)
    # ---------------------------------------------------------------------------
    ollama_base_url: str = "http://localhost:11434"

    # ── Per-agent model assignment ──────────────────────────────────────────
    # Each agent has its own model — tune independently based on your hardware.

    # ── Optimised for RTX 3070/3080/4070 (8-12 GB VRAM) ──────────────────────
    # All models ≤ 14B — max 9 GB VRAM at any one time.
    # Ollama runs one model at a time, so only the largest needs to fit.

    # Technical Analysis Agent — qwen2.5:7b (5 GB VRAM, fast, excellent JSON output)
    technical_model: str = "qwen2.5:7b"

    # Sentiment & News Agent — gemma3:12b (8 GB VRAM, Google 12B, best language model here)
    sentiment_model: str = "gemma3:12b"

    # On-Chain Analysis Agent — qwen2.5:14b (9 GB VRAM, best reasoning in this tier)
    onchain_model: str = "qwen2.5:14b"

    # Macro Environment Agent — qwen2.5:7b (5 GB VRAM, fast, good macro reasoning)
    macro_model: str = "qwen2.5:7b"

    # Risk Assessment Agent — deepseek-r1:7b (5 GB VRAM, thinking model, shows reasoning)
    risk_model: str = "deepseek-r1:7b"

    # Critic Agent — deepseek-r1:7b (chain-of-thought built-in, ideal for critique)
    critic_model: str = "deepseek-r1:7b"

    # Final Decision Agent — deepseek-r1:14b (9 GB VRAM, best synthesiser available locally)
    decision_model: str = "deepseek-r1:14b"

    # Legacy fallbacks
    analyst_model: str = "qwen2.5:7b"
    orchestrator_model: str = "deepseek-r1:14b"

    # ---------------------------------------------------------------------------
    # Optional external APIs (leave blank to use mock data)
    # ---------------------------------------------------------------------------
    tavily_api_key: str = ""          # https://tavily.com  (free tier available)
    coingecko_api_key: str = ""       # https://coingecko.com/api (free plan ok)
    news_api_key: str = ""            # https://newsapi.org  (free plan ok)

    # ---------------------------------------------------------------------------
    # App
    # ---------------------------------------------------------------------------
    debug: bool = True
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Decision thresholds (tune these to adjust buy/sell sensitivity)
    buy_threshold: float = 0.60    # weighted score above this → BUY
    sell_threshold: float = 0.40   # weighted score below this → SELL
    # Between sell_threshold and buy_threshold → HOLD

    # Council agent weights (must sum to 1.0)
    weight_technical: float = 0.25
    weight_onchain: float = 0.20
    weight_sentiment: float = 0.20
    weight_macro: float = 0.15
    weight_risk: float = 0.20


@lru_cache()
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
