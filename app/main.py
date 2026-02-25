"""FastAPI application entry point.

Run with:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config.settings import get_settings

# ─────────────────────────────────────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────────────────────────────────────

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Lifespan (startup / shutdown hooks)
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run startup checks, yield to serve requests, then clean up."""
    logger.info("=" * 60)
    logger.info("  Crypto AI Council — starting up")
    logger.info("  Orchestrator model : %s", settings.orchestrator_model)
    logger.info("  Analyst model      : %s", settings.analyst_model)
    logger.info("  Critic model       : %s", settings.critic_model)
    logger.info("  Ollama URL         : %s", settings.ollama_base_url)
    logger.info("=" * 60)

    # Warm-up: import the graph so it's compiled before first request
    from app.graph.workflow import crypto_graph  # noqa: F401
    logger.info("LangGraph compiled and ready.")

    yield

    logger.info("Crypto AI Council — shutting down.")


# ─────────────────────────────────────────────────────────────────────────────
# App factory
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Crypto AI Council",
    description=(
        "A multi-agent LLM system that runs a 'Council of LLMs' to analyse "
        "cryptocurrency markets and produce structured BUY / SELL / HOLD decisions. "
        "Powered by LangGraph + local Ollama models — no cloud API keys required."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",      # Swagger UI
    redoc_url="/redoc",    # ReDoc UI
)

# Allow browser-based frontends to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Tighten this in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(router)


# ─────────────────────────────────────────────────────────────────────────────
# Root redirect to docs
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/docs")


# ─────────────────────────────────────────────────────────────────────────────
# Run directly: python -m app.main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )
