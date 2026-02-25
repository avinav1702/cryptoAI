"""News & sentiment data tool.

Uses NewsAPI when NEWS_API_KEY is set, otherwise returns realistic mock data.
"""

from __future__ import annotations

import logging
import random

import httpx
from langchain_core.tools import tool

from app.config.settings import get_settings
from app.models.schemas import NewsData

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Mock headlines bank — rotated randomly for variety
# ---------------------------------------------------------------------------

_BULLISH_HEADLINES = [
    "{sym} breaks key resistance — analysts eye new all-time high",
    "Institutional demand for {sym} surges as ETF inflows hit record",
    "{sym} network upgrade deemed a success; developer activity spikes",
    "Major payment processor adds {sym} support for 50 M users",
    "On-chain data shows {sym} holders accumulating at current levels",
    "Positive macro outlook lifts {sym} above 200-day moving average",
    "Crypto venture capital pours $1 B into {sym} ecosystem projects",
    "{sym} futures open interest reaches 12-month high — bullish signal",
]

_BEARISH_HEADLINES = [
    "Regulatory crackdown fears weigh on {sym} ahead of Senate hearing",
    "{sym} faces selling pressure as early miners move coins to exchanges",
    "Whale wallet transfers 50,000 {sym} to exchange — market on edge",
    "Macro headwinds: Fed signals higher-for-longer rates, {sym} drops 5 %",
    "{sym} network congestion leads to sky-high fees, users frustrated",
    "Short interest in {sym} hits 6-month high as bears pile in",
    "Hack of DeFi protocol linked to {sym} chain sparks sell-off",
]

_NEUTRAL_HEADLINES = [
    "{sym} consolidates after recent rally; traders await catalyst",
    "Analysts divided on {sym} short-term outlook — key level to watch",
    "{sym} daily volume drops; market in wait-and-see mode",
    "SEC seeks public comment on proposed {sym} ETF rules",
    "Crypto market correlation with equities rises amid uncertainty",
]


def _mock_news(symbol: str) -> NewsData:
    sym = symbol.upper()
    n_bull = random.randint(2, 5)
    n_bear = random.randint(1, 4)
    n_neutral = random.randint(1, 3)

    headlines = (
        [h.format(sym=sym) for h in random.sample(_BULLISH_HEADLINES, min(n_bull, len(_BULLISH_HEADLINES)))]
        + [h.format(sym=sym) for h in random.sample(_BEARISH_HEADLINES, min(n_bear, len(_BEARISH_HEADLINES)))]
        + [h.format(sym=sym) for h in random.sample(_NEUTRAL_HEADLINES, min(n_neutral, len(_NEUTRAL_HEADLINES)))]
    )
    random.shuffle(headlines)

    total = n_bull + n_bear + n_neutral or 1
    sentiment_raw = round((n_bull - n_bear) / total, 3)

    return NewsData(
        symbol=sym,
        headlines=headlines,
        sentiment_raw=sentiment_raw,
        article_count=len(headlines),
    )


# ---------------------------------------------------------------------------
# Real NewsAPI integration
# ---------------------------------------------------------------------------

async def _fetch_newsapi(symbol: str) -> NewsData | None:
    settings = get_settings()
    if not settings.news_api_key:
        return None

    url = "https://newsapi.org/v2/everything"
    params = {
        "q": f"{symbol} crypto cryptocurrency",
        "sortBy": "publishedAt",
        "pageSize": 10,
        "language": "en",
        "apiKey": settings.news_api_key,
    }
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            articles = resp.json().get("articles", [])
            headlines = [a["title"] for a in articles if a.get("title")]
            # Rough sentiment: keyword scan
            bull_kw = ["surge", "rise", "bull", "gain", "rally", "high", "buy"]
            bear_kw = ["drop", "fall", "bear", "lose", "crash", "low", "sell", "hack"]
            score = 0.0
            for h in headlines:
                h_lower = h.lower()
                score += sum(1 for k in bull_kw if k in h_lower)
                score -= sum(1 for k in bear_kw if k in h_lower)
            normalised = max(-1.0, min(1.0, score / max(len(headlines), 1)))
            return NewsData(
                symbol=symbol.upper(),
                headlines=headlines,
                sentiment_raw=round(normalised, 3),
                article_count=len(headlines),
            )
    except Exception as exc:
        logger.warning("NewsAPI fetch failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# LangChain tool
# ---------------------------------------------------------------------------

@tool
async def fetch_news(symbol: str) -> dict:
    """Fetch recent crypto news headlines and a raw sentiment score.

    Args:
        symbol: Crypto ticker (BTC, ETH, SOL, …)

    Returns:
        Dict with headlines list, sentiment_raw (-1 bearish → +1 bullish),
        and article_count.
    """
    data = await _fetch_newsapi(symbol)
    if data is None:
        logger.info("Using mock news data for %s", symbol)
        data = _mock_news(symbol)
    return data.model_dump()
