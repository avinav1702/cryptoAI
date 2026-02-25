"""LangGraph state definition.

LangGraph passes this TypedDict between every node in the graph.
Think of it as a shared whiteboard all agents read from and write to.
"""

from __future__ import annotations

from typing import Optional
from typing_extensions import TypedDict

from app.models.schemas import (
    AgentOutput,
    CriticFeedback,
    FinalDecision,
    MarketData,
    NewsData,
    OnChainData,
)


class CryptoState(TypedDict, total=False):
    """Full state that flows through the LangGraph pipeline.

    Each node reads what it needs and writes its results back.
    `total=False` means every key is optional — nodes only populate
    the keys they're responsible for.
    """

    # ── Input (set once at the start) ─────────────────────────────────────
    symbol: str
    timeframe: str
    question: str

    # ── Raw data (populated by fetch_data_node) ───────────────────────────
    market_data: Optional[MarketData]
    news_data: Optional[NewsData]
    onchain_data: Optional[OnChainData]

    # ── Council agent outputs (populated in parallel analysis phase) ───────
    technical_analysis: Optional[AgentOutput]
    onchain_analysis: Optional[AgentOutput]
    sentiment_analysis: Optional[AgentOutput]
    macro_analysis: Optional[AgentOutput]

    # ── Sequential refinement phase ───────────────────────────────────────
    risk_assessment: Optional[AgentOutput]
    critic_feedback: Optional[CriticFeedback]

    # ── Final answer ──────────────────────────────────────────────────────
    final_decision: Optional[FinalDecision]

    # ── Error tracking ────────────────────────────────────────────────────
    error: Optional[str]
