"""On-Chain Analysis Agent.

Analyses blockchain-native signals: exchange flows, active addresses,
whale activity, and NVT ratio.
"""

from __future__ import annotations

from app.agents.base import run_agent
from app.models.schemas import AgentOutput, MarketData, OnChainData

SYSTEM_PROMPT = """\
You are a professional blockchain analyst specialising in on-chain data interpretation.
Your job is to assess whether on-chain activity signals accumulation (bullish)
or distribution (bearish).

Key signals to analyse:
- Exchange flows: High outflow (coins leaving exchanges) = accumulation = bullish.
  High inflow (coins entering exchanges) = selling pressure = bearish.
- Active addresses: Rising = growing network demand (bullish). Declining = bearish.
- Large transactions (whale activity): Context-dependent — watch direction.
- NVT Ratio: Low NVT (<65) = undervalued. High NVT (>150) = overvalued.
- Net flow ratio: outflow / (inflow + outflow) — higher = more bullish.

Interpret all signals holistically. Do not rely on a single metric alone.
"""


async def run_onchain_agent(
    onchain_data: OnChainData,
    market_data: MarketData,
    symbol: str,
    timeframe: str,
) -> AgentOutput:
    """Run the on-chain analysis agent.

    Args:
        onchain_data: Blockchain metrics snapshot.
        market_data:  Current price for context.
        symbol:       Crypto ticker.
        timeframe:    Analysis window.

    Returns:
        AgentOutput with bullish/bearish scores based on on-chain signals.
    """
    total_flow = onchain_data.exchange_inflow_usd + onchain_data.exchange_outflow_usd
    net_flow_ratio = (
        onchain_data.exchange_outflow_usd / total_flow if total_flow > 0 else 0.5
    )
    flow_direction = "OUTFLOW dominant (bullish)" if net_flow_ratio > 0.5 else "INFLOW dominant (bearish)"

    context = f"""\
Symbol: {symbol}
Timeframe: {timeframe}
Current Price: ${market_data.price_usd:,.4f}

=== Exchange Flows ===
24h Exchange Inflow (USD):   ${onchain_data.exchange_inflow_usd:,.0f}  ← coins entering exchanges
24h Exchange Outflow (USD):  ${onchain_data.exchange_outflow_usd:,.0f}  ← coins leaving exchanges
Net Flow Direction:          {flow_direction}
Outflow Ratio:               {net_flow_ratio:.2%}

=== Network Activity ===
Active Addresses (24h):      {onchain_data.active_addresses_24h:,}
Large Transactions (whales): {onchain_data.large_txn_count}

=== Valuation ===
NVT Ratio:                   {onchain_data.nvt_ratio:.1f}
  (< 65 = undervalued, 65-150 = fair, > 150 = overvalued)
{f"Network Hash Rate:           {onchain_data.network_hash_rate:.2e}" if onchain_data.network_hash_rate else ""}

=== Interpretation Guide ===
- outflow > inflow → holders accumulating, not selling → bullish
- inflow > outflow → holders sending to exchange to sell → bearish
- high active addresses → growing ecosystem usage → bullish
- low NVT → price undervalued relative to transaction volume → bullish

Based on ALL on-chain data above, provide your analysis.
"""

    from app.config.settings import get_settings
    return await run_agent(
        agent_name="On-Chain Analysis Agent",
        system_prompt=SYSTEM_PROMPT,
        user_context=context,
        model_name=get_settings().onchain_model,    # → qwen3:72b
    )
