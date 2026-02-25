"""Final Decision Agent.

Synthesises all council outputs into the structured BUY/SELL/HOLD decision
using weighted scoring logic. Also used as the natural-language report writer.
"""

from __future__ import annotations

import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from app.agents.base import _build_llm
from app.config.settings import get_settings
from app.models.schemas import (
    AgentOutput,
    CriticFeedback,
    FinalDecision,
    MarketData,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are the Chief Investment Officer of a crypto AI council. You synthesise
the analyses of five specialist agents and one adversarial critic into a
clear, actionable investment recommendation.

Decision rules:
- BUY:  weighted_score >= buy_threshold  (strong bullish consensus)
- SELL: weighted_score <= sell_threshold (strong bearish consensus)
- HOLD: weighted_score is in between

You MUST respond with ONLY a valid JSON object:
{
  "decision": "BUY" | "SELL" | "HOLD",
  "confidence": <int 0-100>,
  "bullish_factors": ["<factor>", ...],
  "bearish_factors": ["<factor>", ...],
  "risks": ["<risk>", ...],
  "summary": "<3-5 sentence executive summary>",
  "time_horizon": "<e.g. '24-48 hours', '1-2 weeks', '1-3 months'>"
}

- confidence: 0-100 integer reflecting how certain you are of this call.
  Reduce if critic raised valid concerns or agents disagreed significantly.
- bullish_factors: 3-5 concrete reasons supporting the bullish case.
- bearish_factors: 3-5 concrete reasons supporting the bearish case.
- risks: 2-4 specific risks that could invalidate this call.
- summary: Write for a non-expert audience. Be clear and direct.
- time_horizon: The approximate timeframe for this recommendation.
"""


def _compute_weighted_score(
    technical: AgentOutput,
    onchain: AgentOutput,
    sentiment: AgentOutput,
    macro: AgentOutput,
    risk: AgentOutput,
) -> tuple[float, dict[str, float]]:
    """Compute the final weighted bullish score (0 = full bear, 1 = full bull)."""
    settings = get_settings()

    # Each agent's "bullish fraction" = bullish_score / (bullish + bearish)
    def _bull_frac(a: AgentOutput) -> float:
        total = a.bullish_score + a.bearish_score
        return a.bullish_score / total if total > 0 else 0.5

    per_agent: dict[str, float] = {
        "technical": _bull_frac(technical) * settings.weight_technical,
        "onchain": _bull_frac(onchain) * settings.weight_onchain,
        "sentiment": _bull_frac(sentiment) * settings.weight_sentiment,
        "macro": _bull_frac(macro) * settings.weight_macro,
        "risk": _bull_frac(risk) * settings.weight_risk,
    }
    weighted = sum(per_agent.values())
    return round(weighted, 4), per_agent


async def run_decision_agent(
    technical: AgentOutput,
    onchain: AgentOutput,
    sentiment: AgentOutput,
    macro: AgentOutput,
    risk: AgentOutput,
    critic: CriticFeedback,
    market_data: MarketData,
    symbol: str,
    timeframe: str,
    question: str,
) -> FinalDecision:
    """Run the final decision agent.

    Args:
        technical, onchain, sentiment, macro, risk: Council outputs.
        critic:       Adversarial critic feedback.
        market_data:  Current price snapshot.
        symbol:       Crypto ticker.
        timeframe:    Analysis window.
        question:     Original user question.

    Returns:
        FinalDecision — the structured BUY/SELL/HOLD recommendation.
    """
    settings = get_settings()
    weighted_score, agent_scores = _compute_weighted_score(
        technical, onchain, sentiment, macro, risk
    )

    # Determine base decision from thresholds
    if weighted_score >= settings.buy_threshold:
        base_decision = "BUY"
    elif weighted_score <= settings.sell_threshold:
        base_decision = "SELL"
    else:
        base_decision = "HOLD"

    def _fmt(a: AgentOutput) -> str:
        return (
            f"  Verdict: Bull={a.bullish_score:.2f} Bear={a.bearish_score:.2f} "
            f"Conf={a.confidence:.2f}\n"
            f"  Reasoning: {a.reasoning}\n"
            f"  Key Factors: {'; '.join(a.key_factors)}"
        )

    context = f"""\
Original Question: {question or f'Analyse {symbol} for {timeframe}'}
Symbol: {symbol}
Timeframe: {timeframe}
Current Price: ${market_data.price_usd:,.4f}
24h Change: {market_data.change_24h_pct:+.2f}%

=== COUNCIL REPORTS ===

TECHNICAL ANALYSIS:
{_fmt(technical)}

ON-CHAIN ANALYSIS:
{_fmt(onchain)}

SENTIMENT & NEWS:
{_fmt(sentiment)}

MACRO ENVIRONMENT:
{_fmt(macro)}

RISK ASSESSMENT:
{_fmt(risk)}

=== CRITIC'S FEEDBACK ===
Contradictions found: {'; '.join(critic.contradictions) or 'None'}
Weak assumptions: {'; '.join(critic.weak_assumptions) or 'None'}
Adjusted confidence: {critic.adjusted_confidence:.2f}
Overall critique: {critic.overall_critique}

=== SCORING ===
Weighted Composite Score: {weighted_score:.4f}
  (0.0 = max bearish, 1.0 = max bullish)
  Technical contribution:  {agent_scores['technical']:.4f}
  On-Chain contribution:   {agent_scores['onchain']:.4f}
  Sentiment contribution:  {agent_scores['sentiment']:.4f}
  Macro contribution:      {agent_scores['macro']:.4f}
  Risk contribution:       {agent_scores['risk']:.4f}

Configurable thresholds:
  BUY if score >= {settings.buy_threshold}
  SELL if score <= {settings.sell_threshold}
  HOLD otherwise

Preliminary algorithmic decision: {base_decision}

=== YOUR TASK ===
Based on ALL of the above, synthesise the final recommendation.
You may override the algorithmic decision if the critic raised compelling concerns.
Factor in the critic's adjusted_confidence when setting your confidence field.
"""

    model = _build_llm(settings.decision_model)     # → deepseek-r1
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=context),
    ]

    try:
        response = await model.ainvoke(messages)
        raw = response.content

        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        data = json.loads(raw)
        return FinalDecision(
            decision=data.get("decision", base_decision),
            confidence=max(0, min(100, int(data.get("confidence", 50)))),
            bullish_factors=data.get("bullish_factors", []),
            bearish_factors=data.get("bearish_factors", []),
            risks=data.get("risks", []),
            summary=data.get("summary", "No summary generated."),
            time_horizon=data.get("time_horizon", timeframe),
            agent_scores={k: round(v, 4) for k, v in agent_scores.items()},
            weighted_score=weighted_score,
        )

    except Exception as exc:
        logger.error("Decision agent failed: %s", exc)
        # Fallback to pure algorithmic decision
        direction = "Strong buying opportunity" if base_decision == "BUY" else \
                    "Selling pressure dominant" if base_decision == "SELL" else \
                    "Mixed signals — monitor closely"
        return FinalDecision(
            decision=base_decision,
            confidence=int(weighted_score * 100),
            bullish_factors=[f.key_factors[0] for f in [technical, onchain, sentiment] if f.key_factors],
            bearish_factors=[f.key_factors[0] for f in [macro, risk] if f.key_factors],
            risks=critic.contradictions[:3],
            summary=f"{direction}. Weighted score: {weighted_score:.2f}.",
            time_horizon=timeframe,
            agent_scores={k: round(v, 4) for k, v in agent_scores.items()},
            weighted_score=weighted_score,
        )
