"""API routes — FastAPI endpoint definitions.

Keeps routing logic separate from business logic (which lives in services/).
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse

from app.models.schemas import AnalysisRequest, AnalysisResponse
from app.services.analysis import run_analysis

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Crypto Analysis"])


# ─────────────────────────────────────────────────────────────────────────────
# POST /analyze  — Main endpoint
# ─────────────────────────────────────────────────────────────────────────────

@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    summary="Run the full Council of LLMs crypto analysis",
    description=(
        "Accepts a symbol, timeframe, and optional question. "
        "Runs the full multi-agent pipeline and returns a structured "
        "BUY / SELL / HOLD decision with full agent breakdowns."
    ),
)
async def analyze(request: AnalysisRequest) -> AnalysisResponse:
    """Full multi-agent crypto analysis endpoint.

    Example request body:
    ```json
    {
        "symbol": "BTC",
        "timeframe": "24h",
        "question": "Should I buy BTC today?"
    }
    ```
    """
    logger.info("POST /analyze — %s %s", request.symbol, request.timeframe)

    result = await run_analysis(request)

    if result.error and not result.final_decision:
        # A critical error occurred — the pipeline couldn't finish
        raise HTTPException(
            status_code=500,
            detail=f"Analysis pipeline failed: {result.error}",
        )

    return result


# ─────────────────────────────────────────────────────────────────────────────
# GET /health — Liveness probe
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/health", summary="Health check")
async def health() -> dict:
    """Returns 200 OK if the service is running."""
    from app.config.settings import get_settings
    settings = get_settings()
    return {
        "status": "healthy",
        "orchestrator_model": settings.orchestrator_model,
        "analyst_model": settings.analyst_model,
        "critic_model": settings.critic_model,
        "ollama_url": settings.ollama_base_url,
    }


# ─────────────────────────────────────────────────────────────────────────────
# GET /models — List configured models
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/models", summary="List configured Ollama models")
async def list_models() -> dict:
    """Shows which Ollama models are configured for each role."""
    from app.config.settings import get_settings
    s = get_settings()
    return {
        "orchestrator_model": s.orchestrator_model,
        "analyst_model": s.analyst_model,
        "critic_model": s.critic_model,
        "ollama_base_url": s.ollama_base_url,
        "note": (
            "Change models via environment variables: "
            "ORCHESTRATOR_MODEL, ANALYST_MODEL, CRITIC_MODEL"
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# GET /symbols — Supported tickers
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/symbols", summary="List supported crypto symbols")
async def list_symbols() -> dict:
    """Returns the list of well-supported symbols (others use generic mock data)."""
    return {
        "well_supported": ["BTC", "ETH", "SOL", "BNB", "ADA", "XRP", "DOGE", "MATIC", "AVAX", "DOT"],
        "note": "Any symbol is accepted; unsupported ones use generic mock data.",
    }
