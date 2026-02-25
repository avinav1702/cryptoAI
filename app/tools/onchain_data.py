"""On-chain data tool.

Returns mock on-chain metrics. Plug in Glassnode / Dune Analytics / CryptoQuant
by replacing the _fetch_real() function while keeping the same return shape.
"""

from __future__ import annotations

import logging
import random

from langchain_core.tools import tool

from app.models.schemas import OnChainData

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Mock on-chain data generator
# ---------------------------------------------------------------------------

_BASE_ADDRESSES: dict[str, int] = {
    "BTC": 950_000,
    "ETH": 500_000,
    "SOL": 200_000,
    "BNB": 100_000,
}


def _mock_onchain(symbol: str) -> OnChainData:
    sym = symbol.upper()
    base_addr = _BASE_ADDRESSES.get(sym, 80_000)
    active = int(base_addr * random.uniform(0.85, 1.15))

    # Exchange inflow > outflow → selling pressure (bearish signal)
    # Exchange outflow > inflow → accumulation (bullish signal)
    inflow = random.uniform(50_000, 500_000)
    outflow = random.uniform(50_000, 500_000)

    # Network Value to Transaction ratio — lower = more fairly valued
    price_proxy = {"BTC": 67000, "ETH": 3500, "SOL": 145}.get(sym, 100)
    daily_txn_value = random.uniform(1e9, 1e11)
    market_cap = price_proxy * random.uniform(1e7, 1e10)
    nvt = round(market_cap / daily_txn_value * 365, 2) if daily_txn_value else 50

    return OnChainData(
        symbol=sym,
        active_addresses_24h=active,
        exchange_inflow_usd=round(inflow, 0),
        exchange_outflow_usd=round(outflow, 0),
        large_txn_count=random.randint(10, 500),
        network_hash_rate=random.uniform(5e17, 7e17) if sym == "BTC" else None,
        nvt_ratio=nvt,
    )


# ---------------------------------------------------------------------------
# LangChain tool
# ---------------------------------------------------------------------------

@tool
async def fetch_onchain(symbol: str) -> dict:
    """Fetch on-chain metrics: active addresses, exchange flows, NVT ratio.

    Args:
        symbol: Crypto ticker (BTC, ETH, SOL, …)

    Returns:
        Dict with active_addresses_24h, exchange_inflow_usd, exchange_outflow_usd,
        large_txn_count, nvt_ratio. Exchange outflow > inflow is bullish
        (coins leaving exchanges = people accumulating, not selling).
    """
    logger.info("Using mock on-chain data for %s", symbol)
    data = _mock_onchain(symbol)
    return data.model_dump()
