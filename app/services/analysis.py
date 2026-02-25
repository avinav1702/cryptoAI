"""Analysis service — thin business logic layer between FastAPI and the graph.

Keeps route handlers clean and makes the pipeline easy to test independently.
"""

from __future__ import annotations

import logging
import time

from app.graph.workflow import crypto_graph
from app.models.schemas import AnalysisRequest, AnalysisResponse

logger = logging.getLogger(__name__)


async def run_analysis(request: AnalysisRequest) -> AnalysisResponse:
    """Execute the full Council of LLMs pipeline for a crypto analysis request.

    Args:
        request: Validated API request with symbol, timeframe, and question.

    Returns:
        AnalysisResponse with all agent outputs and the final BUY/SELL/HOLD.
    """
    start = time.monotonic()
    symbol = request.symbol.upper().strip()

    logger.info(
        "Starting analysis: symbol=%s timeframe=%s question='%s'",
        symbol, request.timeframe, request.question,
    )

    initial_state = {
        "symbol": symbol,
        "timeframe": request.timeframe,
        "question": request.question,
        "market_data": None,
        "news_data": None,
        "onchain_data": None,
        "technical_analysis": None,
        "onchain_analysis": None,
        "sentiment_analysis": None,
        "macro_analysis": None,
        "risk_assessment": None,
        "critic_feedback": None,
        "final_decision": None,
        "error": None,
    }

    try:
        final_state = await crypto_graph.ainvoke(initial_state)
    except Exception as exc:
        logger.exception("Graph execution failed for %s", symbol)
        elapsed = time.monotonic() - start
        return AnalysisResponse(
            symbol=symbol,
            timeframe=request.timeframe,
            question=request.question,
            processing_time_seconds=round(elapsed, 2),
            error=str(exc),
        )

    elapsed = time.monotonic() - start
    logger.info(
        "Analysis complete for %s in %.1fs — Decision: %s",
        symbol,
        elapsed,
        final_state.get("final_decision", {}) and final_state["final_decision"].decision,
    )

    return AnalysisResponse(
        symbol=symbol,
        timeframe=request.timeframe,
        question=request.question,
        market_data=final_state.get("market_data"),
        news_data=final_state.get("news_data"),
        onchain_data=final_state.get("onchain_data"),
        technical_analysis=final_state.get("technical_analysis"),
        onchain_analysis=final_state.get("onchain_analysis"),
        sentiment_analysis=final_state.get("sentiment_analysis"),
        macro_analysis=final_state.get("macro_analysis"),
        risk_assessment=final_state.get("risk_assessment"),
        critic_feedback=final_state.get("critic_feedback"),
        final_decision=final_state.get("final_decision"),
        processing_time_seconds=round(elapsed, 2),
        error=final_state.get("error"),
    )
