"""Technical Analysis Agent.

Analyses price action, moving averages, RSI, MACD, and Bollinger Bands
to produce a trend/momentum signal.
"""

from __future__ import annotations

from app.agents.base import run_agent
from app.models.schemas import AgentOutput, MarketData

SYSTEM_PROMPT = """\
You are an expert cryptocurrency technical analyst with 10+ years of experience.
Your job is to interpret technical indicators and price action to determine
whether the market is showing bullish or bearish signals.

Focus on:
- Trend direction (SMA crossovers, price vs moving averages)
- Momentum (RSI: oversold <30 = bullish setup, overbought >70 = bearish risk)
- MACD crossovers (histogram positive = bullish momentum)
- Bollinger Band position (below lower band = oversold bounce potential)
- Support & resistance levels relative to current price
- Overall price change over the analysis period

Be precise and data-driven. Do not speculate beyond the numbers provided.
"""


async def run_technical_agent(
    market_data: MarketData,
    indicators: dict,
    timeframe: str,
    symbol: str,
) -> AgentOutput:
    """Run the technical analysis agent.

    Args:
        market_data: Current price snapshot.
        indicators:  Pre-computed technical indicators dict.
        timeframe:   Analysis window (24h, 7d, etc.).
        symbol:      Crypto ticker.

    Returns:
        AgentOutput with bullish/bearish scores based on technical signals.
    """
    context = f"""\
Symbol: {symbol}
Timeframe: {timeframe}

=== Price Snapshot ===
Current Price:     ${market_data.price_usd:,.4f}
24h Change:        {market_data.change_24h_pct:+.2f}%
24h High:          ${market_data.high_24h:,.4f}
24h Low:           ${market_data.low_24h:,.4f}
24h Volume:        ${market_data.volume_24h_usd:,.0f}
ATH:               ${market_data.ath:,.4f}
% from ATH:        {market_data.ath_change_pct:.2f}%

=== Technical Indicators ===
Trend:             {indicators.get('trend', 'N/A')}
RSI (14):          {indicators.get('rsi', 'N/A')}
MACD:
  - Line:          {indicators.get('macd', {}).get('macd_line', 'N/A')}
  - Signal:        {indicators.get('macd', {}).get('signal_line', 'N/A')}
  - Histogram:     {indicators.get('macd', {}).get('histogram', 'N/A')}
Bollinger Bands:
  - Upper:         {indicators.get('bollinger_bands', {}).get('upper', 'N/A')}
  - Middle (SMA20):{indicators.get('bollinger_bands', {}).get('middle', 'N/A')}
  - Lower:         {indicators.get('bollinger_bands', {}).get('lower', 'N/A')}
  - Bandwidth:     {indicators.get('bollinger_bands', {}).get('bandwidth', 'N/A')}
SMA 20:            {indicators.get('sma_20', 'N/A')}
SMA 50:            {indicators.get('sma_50', 'N/A')}
Support:           {indicators.get('support_resistance', {}).get('support', 'N/A')}
Resistance:        {indicators.get('support_resistance', {}).get('resistance', 'N/A')}

=== Momentum Signals ===
{chr(10).join('- ' + s for s in indicators.get('momentum_signals', ['None detected']))}

Based on ALL of the above technical data, provide your analysis.
"""

    from app.config.settings import get_settings
    return await run_agent(
        agent_name="Technical Analysis Agent",
        system_prompt=SYSTEM_PROMPT,
        user_context=context,
        model_name=get_settings().technical_model,   # → llama4:scout
    )
