"""
reward.py — Multi-Faceted Reward System

LLM-as-a-Judge evaluator that scores trading strategies across 6 dimensions.
Weights are calibrated to prioritize risk management and evidence-grounded reasoning,
mirroring professional trading desk standards.
"""

import json
from typing import Optional

from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from state import TradingStrategy
from agents import REVIEW_LLM


# ─────────────────────────────────────────────
# Evaluation Rubric (Pydantic schema)
# ─────────────────────────────────────────────


class EvaluationOutput(BaseModel):
    risk_management: float = Field(
        description="0.0-1.0: Quality of stop-losses, position sizing, and drawdown protection."
    )
    conviction: float = Field(
        description="0.0-1.0: Strength, specificity, and edge clarity of the investment thesis."
    )
    timing: float = Field(
        description="0.0-1.0: Precision and measurability of entry/exit conditions."
    )
    groundedness: float = Field(
        description="0.0-1.0: How well the strategy is supported by actual data/evidence (vs hallucination)."
    )
    risk_reward: float = Field(
        description="0.0-1.0: Attractiveness of the risk/reward ratio and expected value."
    )
    clarity: float = Field(
        description="0.0-1.0: Actionability — is the strategy specific, measurable, and executable?"
    )


# Weight distribution — risk management is paramount in trading
REWARD_WEIGHTS = {
    "risk_management": 0.25,
    "groundedness": 0.20,
    "risk_reward": 0.20,
    "conviction": 0.15,
    "timing": 0.15,
    "clarity": 0.05,
}


# ─────────────────────────────────────────────
# Evaluator
# ─────────────────────────────────────────────

JUDGE_PROMPT = """You are an expert panel of senior portfolio managers and risk officers.
Evaluate the following trading strategy strictly and objectively on each criterion from 0.0 to 1.0.

Be harsh on vague or generic strategies. Reward specific, evidence-backed, risk-aware plans.

Market Context (ground truth evidence available):
{context}

Trading Strategy to Evaluate:
{strategy}

Return ONLY a JSON object with these exact keys and float values between 0.0 and 1.0:
{{
  "risk_management": 0.0,
  "conviction": 0.0,
  "timing": 0.0,
  "groundedness": 0.0,
  "risk_reward": 0.0,
  "clarity": 0.0
}}"""

_FALLBACK_SCORES = {k: 0.1 for k in REWARD_WEIGHTS}


def strategy_evaluator(strategy: Optional[TradingStrategy], context: str) -> dict:
    """
    Calls the LLM judge to score a strategy against 6 criteria.
    Returns a dict of {criterion: float} scores.
    Falls back to low scores on failure.
    """
    if not strategy:
        return _FALLBACK_SCORES.copy()

    strategy_text = json.dumps(strategy, indent=2)
    prompt = JUDGE_PROMPT.format(context=context, strategy=strategy_text)

    try:
        response = REVIEW_LLM.invoke(prompt)
        raw = response.content.strip()

        # Strip markdown fences
        if raw.startswith("```"):
            raw = "\n".join(raw.split("\n")[1:]).rsplit("```", 1)[0]

        scores = json.loads(raw)

        # Validate all keys present and in [0,1]
        validated = {}
        for k in REWARD_WEIGHTS:
            v = float(scores.get(k, 0.1))
            validated[k] = max(0.0, min(1.0, v))
        return validated

    except Exception as e:
        print(f"  [Reward] Evaluator failed: {e} — using fallback scores")
        return _FALLBACK_SCORES.copy()


def get_weighted_reward(scores: dict) -> float:
    """Collapses 6 criterion scores into a single scalar reward in [0, 1]."""
    return sum(scores.get(k, 0.0) * w for k, w in REWARD_WEIGHTS.items())


def evaluate_final_state(state: dict, context: str) -> tuple[dict, float]:
    """
    Convenience wrapper: takes a completed AgentState and returns
    (score_breakdown, weighted_reward).
    """
    strategy = state.get("final_strategy") or state.get("trading_strategy")
    scores = strategy_evaluator(strategy, context)
    reward = get_weighted_reward(scores)
    return scores, reward
