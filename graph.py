"""
graph.py — LangGraph StateGraph Builder

Assembles all agents into a complete, runnable workflow with:
  - Parallel Junior Analyst execution
  - ReAct (Reason-Act) tool-call loops
  - Multi-level review routing (CRITICAL → rethink thesis, MAJOR → redo execution, MINOR → finalize)
  - Safety turn counter to prevent infinite loops
"""

import json
from typing import Optional

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from state import AgentState, AnalystThesis, TradingStrategy, ReviewDecision
from tools import ALL_TOOLS
from agents import build_all_runners

MAX_TURNS = 20  # Hard limit on total node activations per rollout


# ─────────────────────────────────────────────
# Node factory
# ─────────────────────────────────────────────


def create_agent_node(agent_name: str, runner):
    """
    Wraps an agent runner into a LangGraph node function.
    Handles JSON parsing for structured-output agents and
    updates the `sender` field for ReAct return routing.
    """

    def node(state: AgentState) -> dict:
        print(f"  → [{agent_name}] (turn {state['turn_count']})")
        updates = {"turn_count": state["turn_count"] + 1, "sender": agent_name}

        result = runner.invoke({"messages": state["messages"]})

        # ── Parse structured JSON outputs ────────────────────────────
        raw = result.content if hasattr(result, "content") else str(result)
        try:
            # Strip markdown code fences if present
            clean = raw.strip()
            if clean.startswith("```"):
                clean = "\n".join(clean.split("\n")[1:])
                clean = clean.rsplit("```", 1)[0]
            data = json.loads(clean)

            if agent_name == "TechnicalAnalyst":
                thesis = AnalystThesis(
                    thesis=data.get("thesis", ""),
                    supporting_evidence=data.get("supporting_evidence", []),
                    agent_name="TechnicalAnalyst",
                )
                current = state.get("initial_theses") or []
                updates["initial_theses"] = current + [thesis]

            elif agent_name == "FundamentalAnalyst":
                thesis = AnalystThesis(
                    thesis=data.get("thesis", ""),
                    supporting_evidence=data.get("supporting_evidence", []),
                    agent_name="FundamentalAnalyst",
                )
                current = state.get("initial_theses") or []
                updates["initial_theses"] = current + [thesis]

            elif agent_name == "SentimentAnalyst":
                thesis = AnalystThesis(
                    thesis=data.get("thesis", ""),
                    supporting_evidence=data.get("supporting_evidence", []),
                    agent_name="SentimentAnalyst",
                )
                current = state.get("initial_theses") or []
                updates["initial_theses"] = current + [thesis]

            elif agent_name == "CIO":
                idx = data.get("selected_thesis_index", 0)
                theses = state.get("initial_theses", [])
                if theses and idx < len(theses):
                    updates["selected_thesis"] = theses[idx]
                updates["cio_justification"] = data.get("justification", "")

            elif agent_name == "StrategyRefiner":
                updates["refined_thesis"] = data.get("refined_thesis", raw)

            elif agent_name == "ExecutionPlanDesigner":
                updates["trading_strategy"] = TradingStrategy(
                    title=data.get("title", ""),
                    entry_conditions=data.get("entry_conditions", []),
                    exit_conditions=data.get("exit_conditions", []),
                    position_sizing=data.get("position_sizing", ""),
                    risk_reward_ratio=float(data.get("risk_reward_ratio", 1.0)),
                )

            elif agent_name == "RiskAnalyst":
                updates["risk_review"] = ReviewDecision(
                    decision=data.get("decision", "REVISE"),
                    critique_severity=data.get("critique_severity", "MAJOR"),
                    feedback=data.get("feedback", ""),
                )

            elif agent_name == "ComplianceOfficer":
                updates["compliance_review"] = ReviewDecision(
                    decision=data.get("decision", "REVISE"),
                    critique_severity=data.get("critique_severity", "MAJOR"),
                    feedback=data.get("feedback", ""),
                )

            elif agent_name == "PortfolioManager":
                updates["final_decision"] = data.get("final_decision", "NO-GO")
                updates["final_rationale"] = data.get("final_rationale", "")
                # Carry forward the existing strategy with any PM overrides
                existing = state.get("trading_strategy") or {}
                updates["final_strategy"] = {
                    **existing,
                    "position_sizing": data.get(
                        "position_approved", existing.get("position_sizing", "")
                    ),
                }

        except (json.JSONDecodeError, TypeError, KeyError):
            # Non-JSON response — store raw text as a message and continue
            pass

        updates["messages"] = [result]
        return updates

    node.__name__ = agent_name
    return node


# ─────────────────────────────────────────────
# Conditional edge functions
# ─────────────────────────────────────────────


def tools_or_next(next_node: str):
    """
    ReAct router: if the agent called a tool, go to execute_tools.
    Otherwise proceed to the designated next node.
    Respects MAX_TURNS safety limit.
    """

    def router(state: AgentState) -> str:
        if state["turn_count"] >= MAX_TURNS:
            return next_node
        last = state["messages"][-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            return "execute_tools"
        return next_node

    return router


def route_after_tools(state: AgentState) -> str:
    """Returns execution to whichever agent made the tool call."""
    return state.get("sender", END)


def route_after_review(state: AgentState) -> str:
    """
    Multi-level routing after both reviewers have responded:
      CRITICAL → back to StrategyRefiner (fundamental rethink)
      MAJOR    → back to ExecutionPlanDesigner (execution-level fix)
      MINOR/APPROVE → PortfolioManager (final decision)
    """
    if state["turn_count"] >= MAX_TURNS:
        return "PortfolioManager"

    risk = state.get("risk_review") or {}
    comp = state.get("compliance_review") or {}

    risk_sev = risk.get("critique_severity", "MINOR")
    comp_sev = comp.get("critique_severity", "MINOR")

    if risk_sev == "CRITICAL" or comp_sev == "CRITICAL":
        return "StrategyRefiner"
    if risk_sev == "MAJOR" or comp_sev == "MAJOR":
        return "ExecutionPlanDesigner"
    return "PortfolioManager"


def route_cio_theses(state: AgentState) -> str:
    """
    After CIO selects a thesis, inject the theses as context into messages
    so the CIO node can see them, then route to CIO.
    Called as a node, not a conditional edge.
    """
    return "CIO"


# ─────────────────────────────────────────────
# Thesis aggregator node
# ─────────────────────────────────────────────


def aggregate_theses_node(state: AgentState) -> dict:
    """
    Runs after all 3 Junior Analysts complete. Formats their theses
    into a single message for the CIO to evaluate.
    """
    theses = state.get("initial_theses", [])
    if not theses:
        summary = "No theses were generated."
    else:
        lines = []
        for i, t in enumerate(theses):
            lines.append(
                f"Thesis {i} ({t['agent_name']}):\n{t['thesis']}\nEvidence: {'; '.join(t['supporting_evidence'])}"
            )
        summary = "\n\n".join(lines)

    msg = HumanMessage(
        content=f"Here are the analyst theses for your evaluation:\n\n{summary}"
    )
    return {"messages": [msg]}


# ─────────────────────────────────────────────
# Graph builder
# ─────────────────────────────────────────────


def build_graph(strategist_override=None) -> StateGraph:
    """
    Compiles the full multi-agent LangGraph StateGraph.

    Pass `strategist_override` to swap in a different LLM for the
    Senior Strategist nodes (used during PPO training).
    """
    runners = build_all_runners(strategist_override)
    workflow = StateGraph(AgentState)

    # ── Add all agent nodes ──────────────────────────────────────────
    for name, runner in runners.items():
        workflow.add_node(name, create_agent_node(name, runner))

    workflow.add_node("execute_tools", ToolNode(ALL_TOOLS))
    workflow.add_node("aggregate_theses", aggregate_theses_node)

    # ── Junior Analysts run IN PARALLEL from START ───────────────────
    workflow.add_edge(START, "TechnicalAnalyst")
    workflow.add_edge(START, "FundamentalAnalyst")
    workflow.add_edge(START, "SentimentAnalyst")

    # ── ReAct edges for Junior Analysts ─────────────────────────────
    for analyst in ["TechnicalAnalyst", "FundamentalAnalyst", "SentimentAnalyst"]:
        workflow.add_conditional_edges(
            analyst,
            tools_or_next("aggregate_theses"),
            {
                "execute_tools": "execute_tools",
                "aggregate_theses": "aggregate_theses",
            },
        )

    # ── After aggregation → CIO selects best thesis ──────────────────
    workflow.add_edge("aggregate_theses", "CIO")
    workflow.add_edge("CIO", "StrategyRefiner")

    # ── ReAct edges for Senior Strategist nodes ──────────────────────
    workflow.add_conditional_edges(
        "StrategyRefiner",
        tools_or_next("ExecutionPlanDesigner"),
        {
            "execute_tools": "execute_tools",
            "ExecutionPlanDesigner": "ExecutionPlanDesigner",
        },
    )
    workflow.add_edge("ExecutionPlanDesigner", "RiskAnalyst")

    # ── Tool return routing ──────────────────────────────────────────
    workflow.add_conditional_edges(
        "execute_tools",
        route_after_tools,
        {
            "TechnicalAnalyst": "TechnicalAnalyst",
            "FundamentalAnalyst": "FundamentalAnalyst",
            "SentimentAnalyst": "SentimentAnalyst",
            "StrategyRefiner": "StrategyRefiner",
            "ExecutionPlanDesigner": "ExecutionPlanDesigner",
        },
    )

    # ── Review board ─────────────────────────────────────────────────
    workflow.add_edge("RiskAnalyst", "ComplianceOfficer")
    workflow.add_conditional_edges(
        "ComplianceOfficer",
        route_after_review,
        {
            "StrategyRefiner": "StrategyRefiner",  # CRITICAL: rethink
            "ExecutionPlanDesigner": "ExecutionPlanDesigner",  # MAJOR: revise plan
            "PortfolioManager": "PortfolioManager",  # MINOR/APPROVE: finalize
        },
    )

    # ── Final decision ───────────────────────────────────────────────
    workflow.add_edge("PortfolioManager", END)

    return workflow


def compile_graph(strategist_override=None):
    """Builds and compiles the graph, ready to invoke."""
    return build_graph(strategist_override).compile()
