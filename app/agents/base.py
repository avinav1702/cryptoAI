"""Base agent factory.

Every specialised agent in the council is created with this function.
It wraps a ChatOllama model + structured-output parsing into a simple
async callable that returns an AgentOutput.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser

from app.config.settings import get_settings
from app.models.schemas import AgentOutput

logger = logging.getLogger(__name__)


def _build_llm(model_name: str) -> ChatOllama:
    """Create a ChatOllama instance pointed at the local Ollama server."""
    settings = get_settings()
    return ChatOllama(
        model=model_name,
        base_url=settings.ollama_base_url,
        temperature=0.1,          # low temp for consistent structured output
        format="json",            # force Ollama to output JSON
    )


# JSON schema embedded in every agent system prompt so the model
# knows exactly what shape to output.
AGENT_OUTPUT_SCHEMA = """\
You MUST respond with ONLY a valid JSON object — no markdown fences, no commentary.

Schema:
{
  "agent_name": "<your agent name as a string>",
  "bullish_score": <float 0.0-1.0>,
  "bearish_score": <float 0.0-1.0>,
  "confidence": <float 0.0-1.0>,
  "reasoning": "<2-4 sentence explanation>",
  "key_factors": ["<factor 1>", "<factor 2>", "<factor 3>"]
}

Rules:
- bullish_score + bearish_score should sum to roughly 1.0
- confidence reflects how certain you are given the data quality
- key_factors: list 3-5 concise bullet points driving your score
"""


async def run_agent(
    agent_name: str,
    system_prompt: str,
    user_context: str,
    model_name: str | None = None,
) -> AgentOutput:
    """Run a single council agent and return a validated AgentOutput.

    Args:
        agent_name:    Human-readable name for this agent (used in logs + output).
        system_prompt: The agent's role, expertise, and what to focus on.
        user_context:  All the data/context for this analysis request.
        model_name:    Ollama model to use (defaults to settings.analyst_model).

    Returns:
        Validated AgentOutput with bullish/bearish scores and reasoning.
    """
    settings = get_settings()
    model = _build_llm(model_name or settings.analyst_model)

    full_system = f"{system_prompt}\n\n{AGENT_OUTPUT_SCHEMA}"

    messages = [
        SystemMessage(content=full_system),
        HumanMessage(content=user_context),
    ]

    try:
        response = await model.ainvoke(messages)
        raw = response.content

        # Strip markdown fences if the model ignored format="json"
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        data: dict[str, Any] = json.loads(raw)
        data["agent_name"] = agent_name   # always override to be safe

        # Clamp scores to valid range
        for field in ("bullish_score", "bearish_score", "confidence"):
            data[field] = max(0.0, min(1.0, float(data.get(field, 0.5))))

        return AgentOutput(**data)

    except Exception as exc:
        logger.error("Agent %s failed: %s", agent_name, exc)
        # Return a neutral fallback so the pipeline doesn't break
        return AgentOutput(
            agent_name=agent_name,
            bullish_score=0.5,
            bearish_score=0.5,
            confidence=0.1,
            reasoning=f"Agent encountered an error: {exc}. Returning neutral score.",
            key_factors=["Analysis unavailable due to model error"],
        )
