"""Risk Assessment Agent.

Synthesises all four council agent outputs to identify conflicts,
assess volatility, and produce an overall risk-adjusted score.
"""

from __future__ import annotations

from app.agents.base import run_agent
from app.models.schemas import AgentOutput, MarketData

SYSTEM_PROMPT = """\
You are a senior crypto risk manager at a quantitative hedge fund.
Your job is to review the outputs of four specialist agents (Technical, On-Chain,
Sentiment, Macro) and produce a risk-adjusted assessment.

Your responsibilities:
1. Detect CONFLICTS between agents (e.g., technicals bullish but on-chain bearish).
2. Assess VOLATILITY risk from price data.
3. Evaluate LIQUIDITY risk from volume data.
4. Adjust CONFIDENCE downward when agents disagree significantly.
5. Flag tail risks (extreme drawdown scenarios, black swan events).

Risk levels:
- LOW RISK: agents agree, low volatility, high volume, small ATH gap
- MEDIUM RISK: some disagreement, moderate volatility
- HIGH RISK: agents disagree, high volatility, low volume, or near ATH

IMPORTANT: Your bullish/bearish scores should reflect the risk-adjusted view,
not just your personal directional bias. A highly bullish market with extreme
risk deserves a moderate bullish score, not a 0.95.
"""


async def run_risk_agent(
    technical: AgentOutput,
    onchain: AgentOutput,
    sentiment: AgentOutput,
    macro: AgentOutput,
    market_data: MarketData,
    symbol: str,
    timeframe: str,
) -> AgentOutput:
    """Run the risk assessment agent.

    Args:
        technical:    Technical analysis agent output.
        onchain:      On-chain agent output.
        sentiment:    Sentiment agent output.
        macro:        Macro agent output.
        market_data:  Current market snapshot.
        symbol:       Crypto ticker.
        timeframe:    Analysis window.

    Returns:
        AgentOutput representing the risk-adjusted view.
    """
    # Calculate average bull/bear from all 4 agents
    avg_bull = (
        technical.bullish_score + onchain.bullish_score
        + sentiment.bullish_score + macro.bullish_score
    ) / 4

    # Measure agent disagreement (standard deviation proxy)
    scores = [
        technical.bullish_score,
        onchain.bullish_score,
        sentiment.bullish_score,
        macro.bullish_score,
    ]
    mean = sum(scores) / 4
    disagreement = (sum((s - mean) ** 2 for s in scores) / 4) ** 0.5

    # Price range as volatility proxy
    price_range_pct = (
        (market_data.high_24h - market_data.low_24h) / market_data.low_24h * 100
        if market_data.low_24h > 0 else 0
    )

    volatility_label = (
        "HIGH" if price_range_pct > 8
        else "MEDIUM" if price_range_pct > 3
        else "LOW"
    )

    disagreement_label = (
        "HIGH (agents strongly disagree — caution)"
        if disagreement > 0.2
        else "MODERATE (some divergence)"
        if disagreement > 0.1
        else "LOW (agents broadly agree)"
    )

    context = f"""\
Symbol: {symbol}
Timeframe: {timeframe}

=== Council Agent Summary ===
Technical Analysis:
  Bullish: {technical.bullish_score:.2f}  Bearish: {technical.bearish_score:.2f}  Confidence: {technical.confidence:.2f}
  Key: {'; '.join(technical.key_factors[:2])}

On-Chain Analysis:
  Bullish: {onchain.bullish_score:.2f}  Bearish: {onchain.bearish_score:.2f}  Confidence: {onchain.confidence:.2f}
  Key: {'; '.join(onchain.key_factors[:2])}

Sentiment & News:
  Bullish: {sentiment.bullish_score:.2f}  Bearish: {sentiment.bearish_score:.2f}  Confidence: {sentiment.confidence:.2f}
  Key: {'; '.join(sentiment.key_factors[:2])}

Macro Environment:
  Bullish: {macro.bullish_score:.2f}  Bearish: {macro.bearish_score:.2f}  Confidence: {macro.confidence:.2f}
  Key: {'; '.join(macro.key_factors[:2])}

=== Aggregate Stats ===
Average Bullish Score:   {avg_bull:.3f}
Agent Disagreement:      {disagreement:.3f}  → {disagreement_label}

=== Market Risk Factors ===
24h Price Range:         {price_range_pct:.2f}%  → Volatility: {volatility_label}
24h Volume:              ${market_data.volume_24h_usd:,.0f}
24h Price Change:        {market_data.change_24h_pct:+.2f}%
% Below ATH:             {market_data.ath_change_pct:.2f}%

=== Your Task ===
1. Identify any significant CONFLICTS between the four agents.
2. Assess the overall risk level (LOW / MEDIUM / HIGH).
3. Determine whether the data quality and agent agreement justify high confidence.
4. Output a risk-adjusted bullish/bearish score.
   - If agents strongly agree + low volatility → maintain their direction, high confidence
   - If agents disagree + high volatility → move toward 0.5, lower confidence

Provide your complete risk assessment.
"""

    from app.config.settings import get_settings
    return await run_agent(
        agent_name="Risk Assessment Agent",
        system_prompt=SYSTEM_PROMPT,
        user_context=context,
        model_name=get_settings().risk_model,       # → deepseek-v3
    )
