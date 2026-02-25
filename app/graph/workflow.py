"""LangGraph workflow — the Council of LLMs pipeline.

Flow:
  fetch_data_node
      ↓
  analyze_node  (runs 4 agents in PARALLEL with asyncio.gather)
      ↓
  risk_node
      ↓
  critic_node
      ↓
  decision_node
      ↓
  END

Each node reads from the shared CryptoState and writes its results back.
"""

from __future__ import annotations

import asyncio
import logging

from langgraph.graph import StateGraph, END

from app.graph.state import CryptoState
from app.models.schemas import MarketData, NewsData, OnChainData

# Tools
from app.tools.market_data import _mock_market_data, _fetch_coingecko
from app.tools.indicators import compute_indicators
from app.tools.news import _mock_news, _fetch_newsapi
from app.tools.onchain_data import _mock_onchain

# Agents
from app.agents.technical import run_technical_agent
from app.agents.onchain import run_onchain_agent
from app.agents.sentiment import run_sentiment_agent
from app.agents.macro import run_macro_agent
from app.agents.risk import run_risk_agent
from app.agents.critic import run_critic_agent
from app.agents.decision import run_decision_agent

from app.config.settings import get_settings

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Node 1 — Data Fetcher
# ─────────────────────────────────────────────────────────────────────────────

async def fetch_data_node(state: CryptoState) -> CryptoState:
    """Fetch market, news, and on-chain data concurrently.

    Uses real APIs if keys are configured, otherwise falls back to mock data.
    """
    symbol = state["symbol"]
    logger.info("[fetch_data] Fetching data for %s", symbol)

    settings = get_settings()

    async def _get_market() -> MarketData:
        if settings.coingecko_api_key:
            data = await _fetch_coingecko(symbol)
            if data:
                return data
        return _mock_market_data(symbol)

    async def _get_news() -> NewsData:
        if settings.news_api_key:
            data = await _fetch_newsapi(symbol)
            if data:
                return data
        return _mock_news(symbol)

    async def _get_onchain() -> OnChainData:
        return _mock_onchain(symbol)

    market_data, news_data, onchain_data = await asyncio.gather(
        _get_market(), _get_news(), _get_onchain()
    )

    logger.info(
        "[fetch_data] Done. Price=$%.2f  Sentiment=%.2f  Active Addresses=%d",
        market_data.price_usd,
        news_data.sentiment_raw,
        onchain_data.active_addresses_24h,
    )

    return {
        **state,
        "market_data": market_data,
        "news_data": news_data,
        "onchain_data": onchain_data,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 2 — Parallel Council Analysis
# ─────────────────────────────────────────────────────────────────────────────

async def analyze_node(state: CryptoState) -> CryptoState:
    """Run all 4 analysis agents in PARALLEL.

    This is the "Council" phase. All agents get the same data snapshot
    and produce independent assessments simultaneously.
    """
    symbol = state["symbol"]
    timeframe = state["timeframe"]
    market_data: MarketData = state["market_data"]
    news_data: NewsData = state["news_data"]
    onchain_data: OnChainData = state["onchain_data"]

    logger.info("[analyze] Starting parallel council analysis for %s", symbol)

    # Pre-compute technical indicators (CPU-bound, no network call)
    indicators_result = compute_indicators.invoke(
        {"price_history": market_data.price_history or [market_data.price_usd]}
    )

    # Run all 4 agents concurrently
    technical, onchain, sentiment, macro = await asyncio.gather(
        run_technical_agent(market_data, indicators_result, timeframe, symbol),
        run_onchain_agent(onchain_data, market_data, symbol, timeframe),
        run_sentiment_agent(news_data, symbol, timeframe),
        run_macro_agent(market_data, symbol, timeframe),
    )

    logger.info(
        "[analyze] Council scores — Tech:%.2f  OnChain:%.2f  Sentiment:%.2f  Macro:%.2f",
        technical.bullish_score,
        onchain.bullish_score,
        sentiment.bullish_score,
        macro.bullish_score,
    )

    return {
        **state,
        "technical_analysis": technical,
        "onchain_analysis": onchain,
        "sentiment_analysis": sentiment,
        "macro_analysis": macro,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 3 — Risk Assessment
# ─────────────────────────────────────────────────────────────────────────────

async def risk_node(state: CryptoState) -> CryptoState:
    """Risk agent reviews all four analyses and produces a risk-adjusted score."""
    logger.info("[risk] Running risk assessment for %s", state["symbol"])

    risk = await run_risk_agent(
        technical=state["technical_analysis"],
        onchain=state["onchain_analysis"],
        sentiment=state["sentiment_analysis"],
        macro=state["macro_analysis"],
        market_data=state["market_data"],
        symbol=state["symbol"],
        timeframe=state["timeframe"],
    )

    logger.info("[risk] Risk score — Bull:%.2f  Bear:%.2f  Conf:%.2f",
                risk.bullish_score, risk.bearish_score, risk.confidence)

    return {**state, "risk_assessment": risk}


# ─────────────────────────────────────────────────────────────────────────────
# Node 4 — Critic / Debate
# ─────────────────────────────────────────────────────────────────────────────

async def critic_node(state: CryptoState) -> CryptoState:
    """Critic agent challenges assumptions and flags contradictions."""
    logger.info("[critic] Running adversarial critique for %s", state["symbol"])

    feedback = await run_critic_agent(
        technical=state["technical_analysis"],
        onchain=state["onchain_analysis"],
        sentiment=state["sentiment_analysis"],
        macro=state["macro_analysis"],
        risk=state["risk_assessment"],
        symbol=state["symbol"],
        timeframe=state["timeframe"],
    )

    logger.info("[critic] Critique complete. Adjusted confidence=%.2f",
                feedback.adjusted_confidence)
    if feedback.contradictions:
        logger.info("[critic] Contradictions: %s", "; ".join(feedback.contradictions))

    return {**state, "critic_feedback": feedback}


# ─────────────────────────────────────────────────────────────────────────────
# Node 5 — Final Decision
# ─────────────────────────────────────────────────────────────────────────────

async def decision_node(state: CryptoState) -> CryptoState:
    """Final decision agent synthesises everything into a BUY/SELL/HOLD."""
    logger.info("[decision] Computing final decision for %s", state["symbol"])

    decision = await run_decision_agent(
        technical=state["technical_analysis"],
        onchain=state["onchain_analysis"],
        sentiment=state["sentiment_analysis"],
        macro=state["macro_analysis"],
        risk=state["risk_assessment"],
        critic=state["critic_feedback"],
        market_data=state["market_data"],
        symbol=state["symbol"],
        timeframe=state["timeframe"],
        question=state.get("question", ""),
    )

    logger.info(
        "[decision] FINAL: %s (confidence=%d%%, weighted_score=%.3f)",
        decision.decision,
        decision.confidence,
        decision.weighted_score,
    )

    return {**state, "final_decision": decision}


# ─────────────────────────────────────────────────────────────────────────────
# Graph Construction
# ─────────────────────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """Build and compile the LangGraph state machine.

    Returns a compiled graph ready to be invoked with:
        result = await graph.ainvoke(initial_state)
    """
    graph = StateGraph(CryptoState)

    # Register nodes
    graph.add_node("fetch_data", fetch_data_node)
    graph.add_node("analyze", analyze_node)
    graph.add_node("risk", risk_node)
    graph.add_node("critic", critic_node)
    graph.add_node("decision", decision_node)

    # Wire the edges (execution order)
    graph.set_entry_point("fetch_data")
    graph.add_edge("fetch_data", "analyze")
    graph.add_edge("analyze", "risk")
    graph.add_edge("risk", "critic")
    graph.add_edge("critic", "decision")
    graph.add_edge("decision", END)

    return graph.compile()


# Singleton compiled graph — created once at startup
crypto_graph = build_graph()
