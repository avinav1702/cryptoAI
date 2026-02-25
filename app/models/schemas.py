"""Pydantic schemas — the single source of truth for data shapes.

Every API request, agent input/output, and final decision is typed here.
"""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# API request
# ---------------------------------------------------------------------------

class AnalysisRequest(BaseModel):
    """What the user sends to POST /analyze."""

    symbol: str = Field(
        ...,
        description="Crypto ticker, e.g. 'BTC', 'ETH', 'SOL'",
        examples=["BTC"],
    )
    timeframe: str = Field(
        default="24h",
        description="Analysis window: '1h', '24h', '7d', '30d'",
        examples=["24h"],
    )
    question: str = Field(
        default="",
        description="Optional natural-language question",
        examples=["Should I buy BTC today?"],
    )


# ---------------------------------------------------------------------------
# Raw data snapshots (fetched before agents run)
# ---------------------------------------------------------------------------

class MarketData(BaseModel):
    symbol: str
    price_usd: float
    change_24h_pct: float
    volume_24h_usd: float
    market_cap_usd: float
    high_24h: float
    low_24h: float
    # Price history as list of closing prices (oldest → newest)
    price_history: list[float] = Field(default_factory=list)
    ath: float = 0.0
    ath_change_pct: float = 0.0


class NewsData(BaseModel):
    symbol: str
    headlines: list[str] = Field(default_factory=list)
    sentiment_raw: float = 0.0   # -1 (very bearish) to +1 (very bullish)
    article_count: int = 0


class OnChainData(BaseModel):
    symbol: str
    active_addresses_24h: int = 0
    exchange_inflow_usd: float = 0.0   # coins moving TO exchanges (sell signal)
    exchange_outflow_usd: float = 0.0  # coins moving FROM exchanges (hold signal)
    large_txn_count: int = 0           # whale-level transactions
    network_hash_rate: Optional[float] = None   # BTC/ETH PoW only
    nvt_ratio: float = 0.0             # Network Value to Transactions


# ---------------------------------------------------------------------------
# Per-agent output (every agent must return this)
# ---------------------------------------------------------------------------

class AgentOutput(BaseModel):
    """Standardised output every council agent returns."""

    agent_name: str
    bullish_score: float = Field(..., ge=0.0, le=1.0)
    bearish_score: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: str
    key_factors: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Critic feedback
# ---------------------------------------------------------------------------

class CriticFeedback(BaseModel):
    contradictions: list[str] = Field(default_factory=list)
    weak_assumptions: list[str] = Field(default_factory=list)
    adjusted_confidence: float = Field(..., ge=0.0, le=1.0)
    overall_critique: str


# ---------------------------------------------------------------------------
# Final structured decision
# ---------------------------------------------------------------------------

class FinalDecision(BaseModel):
    """The council's final answer — returned to the user."""

    decision: Literal["BUY", "SELL", "HOLD"]
    confidence: int = Field(..., ge=0, le=100, description="0-100 confidence score")
    bullish_factors: list[str] = Field(default_factory=list)
    bearish_factors: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    summary: str
    time_horizon: str

    # Detailed agent breakdown
    agent_scores: dict[str, float] = Field(
        default_factory=dict,
        description="Per-agent weighted bullish score",
    )
    weighted_score: float = Field(
        0.0,
        description="Final composite score (0=full bear, 1=full bull)",
    )


# ---------------------------------------------------------------------------
# Full API response
# ---------------------------------------------------------------------------

class AnalysisResponse(BaseModel):
    """Everything the API returns."""

    symbol: str
    timeframe: str
    question: str

    # Raw data snapshot
    market_data: Optional[MarketData] = None
    news_data: Optional[NewsData] = None
    onchain_data: Optional[OnChainData] = None

    # Council outputs
    technical_analysis: Optional[AgentOutput] = None
    onchain_analysis: Optional[AgentOutput] = None
    sentiment_analysis: Optional[AgentOutput] = None
    macro_analysis: Optional[AgentOutput] = None
    risk_assessment: Optional[AgentOutput] = None
    critic_feedback: Optional[CriticFeedback] = None

    # The money shot
    final_decision: Optional[FinalDecision] = None

    # Meta
    processing_time_seconds: float = 0.0
    error: Optional[str] = None
