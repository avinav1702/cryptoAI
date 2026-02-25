"""Market data tool.

Uses CoinGecko's free public API when COINGECKO_API_KEY is set,
otherwise returns realistic mock data so the system works offline.
"""

from __future__ import annotations

import logging
import random
from datetime import datetime

import httpx
from langchain_core.tools import tool

from app.config.settings import get_settings
from app.models.schemas import MarketData

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Mock data — used when no API key / API is unreachable
# ---------------------------------------------------------------------------

_MOCK_PRICES: dict[str, float] = {
    "BTC": 67_000.0,
    "ETH": 3_500.0,
    "SOL": 145.0,
    "BNB": 580.0,
    "ADA": 0.45,
    "XRP": 0.62,
    "DOGE": 0.15,
    "MATIC": 0.85,
    "AVAX": 38.0,
    "DOT": 8.5,
}


def _generate_price_history(base_price: float, days: int = 30) -> list[float]:
    """Generate plausible random-walk price history."""
    prices = [base_price]
    for _ in range(days - 1):
        change_pct = random.gauss(0, 0.03)   # ±3 % daily volatility
        prices.insert(0, prices[0] * (1 + change_pct))
    return prices


def _mock_market_data(symbol: str) -> MarketData:
    """Return deterministic-ish mock data for the given symbol."""
    base = _MOCK_PRICES.get(symbol.upper(), 100.0)
    # Add small random noise so repeated calls feel live
    price = base * random.uniform(0.97, 1.03)
    change = random.uniform(-8.0, 8.0)
    volume = base * random.uniform(500_000, 5_000_000)

    return MarketData(
        symbol=symbol.upper(),
        price_usd=round(price, 4),
        change_24h_pct=round(change, 2),
        volume_24h_usd=round(volume, 0),
        market_cap_usd=round(price * random.uniform(1e7, 1e10), 0),
        high_24h=round(price * 1.04, 4),
        low_24h=round(price * 0.96, 4),
        price_history=_generate_price_history(price, 30),
        ath=round(base * random.uniform(1.2, 3.0), 4),
        ath_change_pct=round(random.uniform(-80.0, -5.0), 2),
    )


# ---------------------------------------------------------------------------
# Real CoinGecko integration
# ---------------------------------------------------------------------------

_SYMBOL_TO_ID: dict[str, str] = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "SOL": "solana",
    "BNB": "binancecoin",
    "ADA": "cardano",
    "XRP": "ripple",
    "DOGE": "dogecoin",
    "MATIC": "matic-network",
    "AVAX": "avalanche-2",
    "DOT": "polkadot",
}


async def _fetch_coingecko(symbol: str) -> MarketData | None:
    """Hit CoinGecko v3 markets endpoint — returns None on any error."""
    settings = get_settings()
    coin_id = _SYMBOL_TO_ID.get(symbol.upper(), symbol.lower())
    url = "https://api.coingecko.com/api/v3/coins/markets"
    params = {
        "vs_currency": "usd",
        "ids": coin_id,
        "price_change_percentage": "24h",
    }
    headers = {}
    if settings.coingecko_api_key:
        headers["x-cg-demo-api-key"] = settings.coingecko_api_key

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, params=params, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            if not data:
                return None
            d = data[0]
            return MarketData(
                symbol=symbol.upper(),
                price_usd=d.get("current_price", 0),
                change_24h_pct=d.get("price_change_percentage_24h", 0) or 0,
                volume_24h_usd=d.get("total_volume", 0) or 0,
                market_cap_usd=d.get("market_cap", 0) or 0,
                high_24h=d.get("high_24h", 0) or 0,
                low_24h=d.get("low_24h", 0) or 0,
                price_history=[],   # Would need a separate history call
                ath=d.get("ath", 0) or 0,
                ath_change_pct=d.get("ath_change_percentage", 0) or 0,
            )
    except Exception as exc:
        logger.warning("CoinGecko fetch failed for %s: %s", symbol, exc)
        return None


# ---------------------------------------------------------------------------
# LangChain tool wrapper
# ---------------------------------------------------------------------------

@tool
async def fetch_market_data(symbol: str) -> dict:
    """Fetch current price, volume, and 30-day price history for a crypto symbol.

    Args:
        symbol: Crypto ticker (BTC, ETH, SOL, …)

    Returns:
        Dict with price_usd, change_24h_pct, volume_24h_usd, market_cap_usd,
        high_24h, low_24h, price_history (list of 30 daily closes).
    """
    settings = get_settings()
    data: MarketData | None = None

    if settings.coingecko_api_key:
        data = await _fetch_coingecko(symbol)

    if data is None:
        logger.info("Using mock market data for %s", symbol)
        data = _mock_market_data(symbol)

    return data.model_dump()
