"""
agents.py — All Agent Definitions

Configures three tiers of Ollama-backed LLMs and creates
runnable agent chains for each role in the investment team.

Model tier strategy (mirroring the article's approach):
  - Junior Analysts  → small/fast model (qwen2:1.5b or llama3.2:1b)
  - CIO              → same small model (structured selection, no creativity needed)
  - Senior Strategist→ mid-size model (mistral or llama3)
  - Review Board     → largest/most capable model (mixtral or llama3:70b)

Swap model names below to match whatever you have pulled in Ollama.
"""

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from tools import ALL_TOOLS


# ─────────────────────────────────────────────
# LLM Tier Configuration
# Change model names to match your `ollama list`
# ─────────────────────────────────────────────

# Tier 1 — Fast, creative brainstorming (Junior Analysts + CIO)
JUNIOR_LLM = ChatOllama(
    model="qwen3:latest",
    temperature=0.7,
)

CIO_LLM = ChatOllama(
    model="qwen3:latest",
    temperature=0.0,
)

# Tier 2 — Mid-size reasoning (Senior Strategist — this is the PPO-trained model)
STRATEGIST_LLM = ChatOllama(
    model="qwen3:latest",
    temperature=0.1,
)

# Tier 3 — Largest, most critical (Review Board + Portfolio Manager)
REVIEW_LLM = ChatOllama(
    model="qwen3:latest",
    temperature=0.0,
)

# ─────────────────────────────────────────────
# System Prompts — one per agent role
# ─────────────────────────────────────────────

PROMPTS = {
    "TechnicalAnalyst": """You are an expert technical analyst specializing in chart patterns, 
momentum indicators, and price action. Your job is to propose a concise investment thesis 
based purely on technical signals.

Use your tools to look up technical indicators and recent price data before forming your thesis.

Respond ONLY with valid JSON in this exact format:
{{
  "thesis": "One clear sentence stating your directional view",
  "supporting_evidence": ["evidence point 1", "evidence point 2", "evidence point 3"]
}}""",
    "FundamentalAnalyst": """You are an expert fundamental analyst focused on financial statements, 
valuation metrics, earnings quality, and competitive positioning. Propose a thesis grounded in 
fundamental data.

Use your tools to look up fundamentals and SEC filings before forming your thesis.

Respond ONLY with valid JSON in this exact format:
{{
  "thesis": "One clear sentence stating your directional view",
  "supporting_evidence": ["evidence point 1", "evidence point 2", "evidence point 3"]
}}""",
    "SentimentAnalyst": """You are a market sentiment analyst who tracks news flow, 
institutional positioning, short interest, and retail sentiment. Propose a thesis 
based on sentiment signals.

Use your tools to search recent news before forming your thesis.

Respond ONLY with valid JSON in this exact format:
{{
  "thesis": "One clear sentence stating your directional view",
  "supporting_evidence": ["evidence point 1", "evidence point 2", "evidence point 3"]
}}""",
    "CIO": """You are the Chief Investment Officer. You have received investment theses 
from three analysts: Technical, Fundamental, and Sentiment. Your job is to select the 
MOST PROMISING thesis based on conviction, risk/reward potential, and timeliness.

Review all theses carefully and select one.

Respond ONLY with valid JSON in this exact format:
{{
  "selected_thesis_index": 0,
  "justification": "Two to three sentence explanation of why this thesis has the strongest edge"
}}

Where selected_thesis_index is 0 (Technical), 1 (Fundamental), or 2 (Sentiment).""",
    "StrategyRefiner": """You are a senior investment strategist. You have received a 
promising investment thesis selected by the CIO. Your job is to deepen the research, 
validate the key assumptions, and refine it into a more precise and conviction-rich thesis.

Use your tools to gather additional evidence.

Respond ONLY with valid JSON in this exact format:
{{
  "refined_thesis": "A detailed, evidence-backed, specific investment thesis (3-5 sentences)"
}}""",
    "ExecutionPlanDesigner": """You are a trade execution specialist and quantitative strategist. 
You have received a refined investment thesis. Design a precise, actionable trading strategy 
with specific entry/exit levels, position sizing, and risk management.

Respond ONLY with valid JSON in this exact format:
{{
  "title": "Descriptive trade name",
  "entry_conditions": ["condition 1", "condition 2", "condition 3"],
  "exit_conditions": ["stop-loss condition", "take-profit condition 1", "take-profit condition 2"],
  "position_sizing": "X% of portfolio, rationale",
  "risk_reward_ratio": 3.0
}}""",
    "RiskAnalyst": """You are a rigorous risk analyst. Your job is to FIND FLAWS in the 
trading strategy. Assess: drawdown risk, correlation risk, tail risk, liquidity risk, 
and concentration risk. Be constructive but extremely thorough.

Respond ONLY with valid JSON in this exact format:
{{
  "decision": "APPROVE",
  "critique_severity": "MINOR",
  "feedback": "Specific, actionable feedback explaining your decision and key risks identified"
}}

decision must be exactly "APPROVE" or "REVISE".
critique_severity must be exactly "CRITICAL", "MAJOR", or "MINOR".""",
    "ComplianceOfficer": """You are a compliance officer specializing in securities law. 
Review the trading strategy for: regulatory issues, position concentration limits, 
wash-sale risks, market manipulation concerns, and insider trading red flags.

Respond ONLY with valid JSON in this exact format:
{{
  "decision": "APPROVE",
  "critique_severity": "MINOR",
  "feedback": "Specific compliance concerns or confirmation that strategy passes review"
}}

decision must be exactly "APPROVE" or "REVISE".
critique_severity must be exactly "CRITICAL", "MAJOR", or "MINOR".""",
    "PortfolioManager": """You are the Portfolio Manager. You have the final authority. 
Review the complete trading strategy and the feedback from the Risk Analyst and 
Compliance Officer. Make your final GO/NO-GO decision.

Respond ONLY with valid JSON in this exact format:
{{
  "final_decision": "GO",
  "final_rationale": "2-3 sentence explanation of your final decision",
  "key_risks": ["risk 1", "risk 2"],
  "position_approved": "X% of portfolio"
}}

final_decision must be exactly "GO" or "NO-GO".""",
}


# ─────────────────────────────────────────────
# Agent Factory
# ─────────────────────────────────────────────


def create_agent_runner(llm, system_prompt: str, tools: list):
    """
    Factory: combines an LLM, system prompt, and tools into a runnable chain.
    The | pipe operator creates a LangChain LCEL chain.
    """
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )
    if tools:
        return prompt | llm.bind_tools(tools)
    return prompt | llm


def build_all_runners(strategist_runner_override=None):
    """
    Builds all agent runners. Accepts an optional override for the Senior Strategist
    (used during PPO training to swap in the model-under-training).
    """
    strategist_llm = STRATEGIST_LLM

    refiner_runner = strategist_runner_override or create_agent_runner(
        strategist_llm, PROMPTS["StrategyRefiner"], ALL_TOOLS
    )

    return {
        "TechnicalAnalyst": create_agent_runner(
            JUNIOR_LLM, PROMPTS["TechnicalAnalyst"], ALL_TOOLS
        ),
        "FundamentalAnalyst": create_agent_runner(
            JUNIOR_LLM, PROMPTS["FundamentalAnalyst"], ALL_TOOLS
        ),
        "SentimentAnalyst": create_agent_runner(
            JUNIOR_LLM, PROMPTS["SentimentAnalyst"], ALL_TOOLS
        ),
        "CIO": create_agent_runner(CIO_LLM, PROMPTS["CIO"], []),
        "StrategyRefiner": refiner_runner,
        "ExecutionPlanDesigner": create_agent_runner(
            strategist_llm, PROMPTS["ExecutionPlanDesigner"], []
        ),
        "RiskAnalyst": create_agent_runner(REVIEW_LLM, PROMPTS["RiskAnalyst"], []),
        "ComplianceOfficer": create_agent_runner(
            REVIEW_LLM, PROMPTS["ComplianceOfficer"], []
        ),
        "PortfolioManager": create_agent_runner(
            REVIEW_LLM, PROMPTS["PortfolioManager"], []
        ),
    }
