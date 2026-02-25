"""Macro Environment Agent.

Assesses the broader macro backdrop: risk appetite, crypto market structure,
and whether external conditions favour or hinder crypto appreciation.
"""

from __future__ import annotations

from datetime import datetime

from app.agents.base import run_agent
from app.models.schemas import AgentOutput, MarketData

SYSTEM_PROMPT = """\
You are a macro-economic analyst specialising in crypto market conditions.
Your job is to assess how the broader financial environment affects crypto assets.

Key macro signals to consider:
- Overall crypto market condition: Is the broader market in an uptrend or downtrend?
- Risk appetite: Risk-ON (investors seeking yield, buying crypto) vs Risk-OFF (flight to safety).
- Price vs ATH: How far is the asset from its all-time high? (ATH proximity indicates cycle position)
- Market cap context: Large-cap coins (BTC, ETH) are more stable; small-caps are riskier.
- Liquidity conditions: High volume = healthy market. Low volume = risk of manipulation.
- Volume-to-market-cap ratio: High ratio signals active trading, lower signals stagnation.

Macro Risk-ON conditions (bullish for crypto):
- Low interest rates / rate cuts expected
- Strong equity markets
- Weak dollar (DXY declining)
- Rising institutional participation

Macro Risk-OFF conditions (bearish for crypto):
- Rate hikes / tight monetary policy
- Equity market sell-off
- Regulatory crackdown fears
- Geopolitical uncertainty

Note: You only have crypto price data — make reasonable inferences about the broader
macro environment based on price action and volume patterns.
"""


async def run_macro_agent(
    market_data: MarketData,
    symbol: str,
    timeframe: str,
) -> AgentOutput:
    """Run the macro environment agent.

    Args:
        market_data: Current price and volume snapshot.
        symbol:      Crypto ticker.
        timeframe:   Analysis window.

    Returns:
        AgentOutput with risk-on/risk-off assessment.
    """
    volume_to_mcap = (
        market_data.volume_24h_usd / market_data.market_cap_usd
        if market_data.market_cap_usd > 0
        else 0
    )

    # Classify cycle position based on distance from ATH
    ath_pct = abs(market_data.ath_change_pct)
    if ath_pct < 10:
        cycle_position = "Near ATH — potential overheating or breakout zone"
    elif ath_pct < 30:
        cycle_position = "Close to ATH — late bull market territory"
    elif ath_pct < 60:
        cycle_position = "Mid-cycle — recovery or consolidation phase"
    else:
        cycle_position = "Deep correction — potential accumulation / bear market"

    market_cap_tier = (
        "Blue-chip (>$10B)" if market_data.market_cap_usd > 10e9
        else "Mid-cap ($1B-$10B)" if market_data.market_cap_usd > 1e9
        else "Small-cap (<$1B)"
    )

    context = f"""\
Symbol: {symbol}
Timeframe: {timeframe}
Analysis Date: {datetime.now().strftime("%Y-%m-%d")}

=== Asset Overview ===
Current Price:      ${market_data.price_usd:,.4f}
24h Change:         {market_data.change_24h_pct:+.2f}%
Market Cap:         ${market_data.market_cap_usd:,.0f}  ({market_cap_tier})
24h Volume:         ${market_data.volume_24h_usd:,.0f}
Volume/Market Cap:  {volume_to_mcap:.4f}  (higher = more liquidity / activity)

=== Cycle Position ===
All-Time High:      ${market_data.ath:,.4f}
% Below ATH:        {market_data.ath_change_pct:.2f}%
Cycle Assessment:   {cycle_position}

=== Key Macro Questions to Address ===
1. Does current price/volume suggest risk-ON or risk-OFF behaviour?
2. Where are we in the crypto market cycle based on ATH distance?
3. Is the asset liquid enough to absorb institutional buying?
4. What macroeconomic headwinds or tailwinds are implied by price action?
5. Is the overall crypto market environment favourable right now?

Provide your macro assessment based on all of the above.
"""

    from app.config.settings import get_settings
    return await run_agent(
        agent_name="Macro Environment Agent",
        system_prompt=SYSTEM_PROMPT,
        user_context=context,
        model_name=get_settings().macro_model,      # → glm4
    )
