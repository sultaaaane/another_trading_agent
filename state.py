"""
state.py — Hierarchical AgentState for the Multi-Agent Trading System

Defines the shared memory (state) that flows through all LangGraph nodes,
enabling collaboration between all agent roles in the investment team.
"""

from typing import List, TypedDict, Literal, Annotated, Optional
import operator
from langchain_core.messages import BaseMessage


# ─────────────────────────────────────────────
# Sub-state structs for each pipeline stage
# ─────────────────────────────────────────────


class AnalystThesis(TypedDict):
    """Output from each Junior Analyst agent."""

    thesis: str  # Core investment thesis
    supporting_evidence: List[str]  # Evidence gathered via tools
    agent_name: str  # Which analyst proposed it (Technical/Fundamental/Sentiment)


class TradingStrategy(TypedDict):
    """Actionable trade plan produced by the Senior Strategist."""

    title: str
    entry_conditions: List[str]  # Specific conditions to enter the trade
    exit_conditions: List[str]  # Take-profit and stop-loss levels
    position_sizing: str  # Capital allocation guidance
    risk_reward_ratio: float  # Expected risk/reward ratio


class ReviewDecision(TypedDict):
    """Structured feedback from Risk Analyst and Compliance Officer."""

    decision: Literal["APPROVE", "REVISE"]
    critique_severity: Literal["CRITICAL", "MAJOR", "MINOR"]
    feedback: str


# ─────────────────────────────────────────────
# Master AgentState — flows through every node
# ─────────────────────────────────────────────


class AgentState(TypedDict):
    # Conversation history — reducer appends new messages instead of replacing
    messages: Annotated[List[BaseMessage], operator.add]

    trading_goal: str  # The initial investment question / ticker task
    sender: Annotated[
        str, lambda x, y: y if y is not None else x
    ]  # Tracks which agent last acted (enables ReAct return routing)
    turn_count: Annotated[int, operator.add]  # Safety counter — prevents infinite loops

    # ── Junior Analysts ──────────────────────
    initial_theses: Annotated[
        List[AnalystThesis], operator.add
    ]  # Accumulates from 3 parallel runs

    # ── CIO ──────────────────────────────────
    selected_thesis: Optional[AnalystThesis]
    cio_justification: str

    # ── Senior Strategist ────────────────────
    refined_thesis: str
    trading_strategy: Optional[TradingStrategy]

    # ── Review Board ─────────────────────────
    risk_review: Optional[ReviewDecision]
    compliance_review: Optional[ReviewDecision]

    # ── Portfolio Manager ────────────────────
    final_strategy: Optional[TradingStrategy]
    final_decision: Optional[Literal["GO", "NO-GO"]]
    final_rationale: str

    # ── RL / Evaluation ──────────────────────
    final_evaluation: dict  # Scores from LLM-as-a-Judge reward function
    reward_history: List[float]  # Running history for bandit & PPO
