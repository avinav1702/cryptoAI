"""Critic / Debate Agent.

Uses a reasoning-focused model (deepseek-r1 by default) to challenge
the council's conclusions, find contradictions, and improve output quality.
This is the adversarial layer that makes the council robust.
"""

from __future__ import annotations

import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from app.agents.base import _build_llm
from app.config.settings import get_settings
from app.models.schemas import AgentOutput, CriticFeedback

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a rigorous adversarial critic in a Council of LLMs investment committee.
Your role is to CHALLENGE the council's conclusions — not to be contrarian for
its own sake, but to ensure the final decision is well-founded.

Your job:
1. Find CONTRADICTIONS between agent reports (e.g., "Technical says uptrend but
   On-Chain shows heavy exchange inflows — this is a warning sign").
2. Identify WEAK ASSUMPTIONS (e.g., "Macro agent assumed risk-ON but provided
   no evidence for interest rate direction").
3. Check for OVERCONFIDENCE (agents giving 0.9 confidence with mixed data).
4. Play DEVIL'S ADVOCATE — if the council is bullish, make the best bearish case
   and vice versa.
5. Suggest confidence ADJUSTMENTS if assumptions are weak.

You MUST respond with ONLY a valid JSON object:
{
  "contradictions": ["<contradiction 1>", "<contradiction 2>"],
  "weak_assumptions": ["<assumption 1>", "<assumption 2>"],
  "adjusted_confidence": <float 0.0-1.0>,
  "overall_critique": "<2-4 sentence overall assessment>"
}

Be specific. Reference actual numbers from the reports.
"""


async def run_critic_agent(
    technical: AgentOutput,
    onchain: AgentOutput,
    sentiment: AgentOutput,
    macro: AgentOutput,
    risk: AgentOutput,
    symbol: str,
    timeframe: str,
) -> CriticFeedback:
    """Run the critic/debate agent.

    Args:
        technical, onchain, sentiment, macro, risk: Council agent outputs.
        symbol:    Crypto ticker.
        timeframe: Analysis window.

    Returns:
        CriticFeedback with contradictions, weak assumptions, and confidence adjustment.
    """
    settings = get_settings()

    def _fmt(a: AgentOutput) -> str:
        return (
            f"  Bull: {a.bullish_score:.2f} | Bear: {a.bearish_score:.2f} | "
            f"Conf: {a.confidence:.2f}\n"
            f"  Reasoning: {a.reasoning}\n"
            f"  Factors: {'; '.join(a.key_factors)}"
        )

    context = f"""\
Symbol: {symbol}
Timeframe: {timeframe}

=== COUNCIL REPORTS TO CRITIQUE ===

TECHNICAL ANALYSIS AGENT:
{_fmt(technical)}

ON-CHAIN ANALYSIS AGENT:
{_fmt(onchain)}

SENTIMENT & NEWS AGENT:
{_fmt(sentiment)}

MACRO ENVIRONMENT AGENT:
{_fmt(macro)}

RISK ASSESSMENT AGENT:
{_fmt(risk)}

=== YOUR CRITIQUE TASK ===
Scrutinise all five reports. Find contradictions, weak assumptions, and overconfidence.
Provide your adversarial critique as a JSON object.
"""

    # Use the critic model (deepseek-r1 has chain-of-thought reasoning built in)
    model = _build_llm(settings.critic_model)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=context),
    ]

    try:
        response = await model.ainvoke(messages)
        raw = response.content

        # Strip <think>...</think> blocks that deepseek-r1 emits
        if "<think>" in raw:
            # Keep everything after </think>
            parts = raw.split("</think>")
            raw = parts[-1].strip() if len(parts) > 1 else raw

        # Strip markdown fences
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        data = json.loads(raw)
        return CriticFeedback(
            contradictions=data.get("contradictions", []),
            weak_assumptions=data.get("weak_assumptions", []),
            adjusted_confidence=max(0.0, min(1.0, float(data.get("adjusted_confidence", 0.5)))),
            overall_critique=data.get("overall_critique", "No critique provided."),
        )

    except Exception as exc:
        logger.error("Critic agent failed: %s", exc)
        return CriticFeedback(
            contradictions=["Critic agent encountered an error"],
            weak_assumptions=[],
            adjusted_confidence=0.5,
            overall_critique=f"Critic could not complete analysis: {exc}",
        )
