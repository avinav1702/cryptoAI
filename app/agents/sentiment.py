"""Sentiment & News Agent.

Analyses news headlines and social sentiment to gauge market narrative.
"""

from __future__ import annotations

from app.agents.base import run_agent
from app.models.schemas import AgentOutput, NewsData

SYSTEM_PROMPT = """\
You are a cryptocurrency market sentiment analyst and media strategist.
Your job is to read news headlines and sentiment data to determine the
prevailing narrative around a crypto asset.

Key principles:
- Sentiment leads price in the short term — very bullish news can push prices
  higher regardless of fundamentals (and vice versa).
- Extreme sentiment (very bullish OR very bearish) can signal contrarian reversal.
- Distinguish between noise and meaningful catalysts:
  * MEANINGFUL: regulatory decisions, exchange listings, protocol upgrades, ETF news
  * NOISE:      opinion pieces, price predictions, social media trends
- Sentiment raw score: -1.0 = extremely bearish, 0 = neutral, +1.0 = extremely bullish.

Score based on the QUALITY of news, not just headline count.
"""


async def run_sentiment_agent(
    news_data: NewsData,
    symbol: str,
    timeframe: str,
) -> AgentOutput:
    """Run the sentiment/news agent.

    Args:
        news_data:  Recent headlines and raw sentiment score.
        symbol:     Crypto ticker.
        timeframe:  Analysis window.

    Returns:
        AgentOutput with bullish/bearish scores based on news sentiment.
    """
    # Interpret raw sentiment score
    sentiment_label = (
        "Very Bearish" if news_data.sentiment_raw < -0.4
        else "Bearish" if news_data.sentiment_raw < -0.1
        else "Neutral" if news_data.sentiment_raw < 0.1
        else "Bullish" if news_data.sentiment_raw < 0.4
        else "Very Bullish"
    )

    headlines_text = "\n".join(
        f"  {i+1}. {h}" for i, h in enumerate(news_data.headlines)
    ) or "  No headlines available."

    context = f"""\
Symbol: {symbol}
Timeframe: {timeframe}

=== Sentiment Overview ===
Raw Sentiment Score:  {news_data.sentiment_raw:+.3f}  (range: -1.0 bearish to +1.0 bullish)
Sentiment Label:      {sentiment_label}
Article Count:        {news_data.article_count}

=== Recent Headlines ===
{headlines_text}

=== Your Task ===
1. Read each headline carefully and classify it as bullish, bearish, or neutral.
2. Identify any MAJOR catalysts (regulatory, exchange, tech upgrade, ETF, partnership).
3. Consider whether sentiment is at an extreme (contrarian reversal risk).
4. Provide an overall bullish/bearish score based on the NEWS QUALITY, not just count.

Provide your complete sentiment analysis.
"""

    from app.config.settings import get_settings
    return await run_agent(
        agent_name="Sentiment & News Agent",
        system_prompt=SYSTEM_PROMPT,
        user_context=context,
        model_name=get_settings().sentiment_model,  # → gemma3:27b
    )
