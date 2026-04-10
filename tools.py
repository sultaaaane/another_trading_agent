"""
tools.py — Financial Tooling System

Provides real and mock data tools that agents can call during analysis.
In production, replace mocks with Bloomberg/Reuters API calls.
"""

import json
import random
from typing import List, TypedDict

import yfinance as yf
from langchain_core.tools import tool


# ─────────────────────────────────────────────
# TradingTask — the unit of work for training
# ─────────────────────────────────────────────


class TradingTask(TypedDict):
    id: str  # Unique task identifier
    goal: str  # Investment question the agent must investigate
    context: str  # Market data, fundamentals, news providing evidence
    expected_decision: str  # Ground truth: 'buy', 'sell', or 'hold'


# ─────────────────────────────────────────────
# Mock internal databases (swap for real APIs)
# ─────────────────────────────────────────────

MOCK_FUNDAMENTALS = {
    "aapl": "P/E: 28.5, Revenue Growth: 12% YoY, Market Cap: $3.2T, Gross Margin: 46%, FCF Yield: 3.8%",
    "nvda": "P/E: 65.2, Revenue Growth: 122% YoY, Market Cap: $3.1T, Gross Margin: 76%, FCF Yield: 2.1%",
    "tsla": "P/E: 72.1, Revenue Growth: -8% YoY, Market Cap: $780B, Gross Margin: 18%, FCF Yield: 1.2%",
    "msft": "P/E: 35.0, Revenue Growth: 17% YoY, Market Cap: $3.0T, Gross Margin: 70%, FCF Yield: 2.9%",
    "amzn": "P/E: 42.0, Revenue Growth: 13% YoY, Market Cap: $2.0T, Gross Margin: 48%, FCF Yield: 2.5%",
    "meta": "P/E: 25.0, Revenue Growth: 27% YoY, Market Cap: $1.4T, Gross Margin: 81%, FCF Yield: 4.0%",
    "goog": "P/E: 24.0, Revenue Growth: 15% YoY, Market Cap: $2.1T, Gross Margin: 58%, FCF Yield: 3.5%",
    "jpm": "P/E: 12.0, Revenue Growth: 9% YoY, Market Cap: $600B, ROE: 17%, Tier 1 Capital: 15.3%",
}

MOCK_TECHNICALS = {
    "aapl": "RSI: 62 (neutral), MACD: bullish crossover, 50-day MA above 200-day MA, Volume: avg",
    "nvda": "RSI: 71 (overbought), MACD: bearish divergence, BB upper breach, Volume: declining",
    "tsla": "RSI: 38 (oversold), MACD: neutral, Price below 50-day MA, Support at $160",
    "msft": "RSI: 58 (neutral), MACD: bullish, Golden cross confirmed, Volume: above avg",
    "amzn": "RSI: 55 (neutral), MACD: mild bullish, Ascending triangle forming, Volume: normal",
    "meta": "RSI: 65 (mild overbought), MACD: bullish, Strong uptrend, Volume: high",
    "goog": "RSI: 52 (neutral), MACD: flat, Consolidation range $170-$185, Volume: avg",
    "jpm": "RSI: 60 (neutral), MACD: bullish crossover, New 52-week high, Volume: above avg",
}


# ─────────────────────────────────────────────
# LangChain Tools (decorated with @tool)
# ─────────────────────────────────────────────


@tool
def stock_fundamentals_lookup(ticker: str) -> str:
    """Looks up fundamental financial data for a stock ticker (P/E, revenue growth, margins, etc.)."""
    key = ticker.lower().replace("$", "")
    return MOCK_FUNDAMENTALS.get(
        key, f"No fundamental data found for '{ticker}'. Try a major ticker."
    )


@tool
def technical_indicators_lookup(ticker: str) -> str:
    """Retrieves technical analysis indicators (RSI, MACD, moving averages) for a given stock."""
    key = ticker.lower().replace("$", "")
    return MOCK_TECHNICALS.get(key, f"No technical data found for '{ticker}'.")


@tool
def live_price_lookup(ticker: str) -> str:
    """Fetches the latest live market price and recent 5-day price history for a stock."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        hist = stock.history(period="5d")
        closes = hist["Close"].round(2).to_dict()
        return (
            f"Ticker: {ticker.upper()}\n"
            f"Current Price: ${info.get('currentPrice', info.get('regularMarketPrice', 'N/A'))}\n"
            f"52-Week High: ${info.get('fiftyTwoWeekHigh', 'N/A')}\n"
            f"52-Week Low: ${info.get('fiftyTwoWeekLow', 'N/A')}\n"
            f"5-Day Closes: {closes}"
        )
    except Exception as e:
        return f"Could not fetch live data for {ticker}: {e}"


@tool
def market_news_search(query: str) -> str:
    """
    Searches for recent financial news and analyst opinions about a stock or market event.
    Returns simulated news summaries (replace with Tavily/NewsAPI in production).
    """
    # Mock news — replace with: TavilySearchResults(max_results=5).invoke(query)
    mock_news = [
        f"[Reuters] Analysts raise price target on {query.split()[0]} citing strong demand outlook.",
        f"[Bloomberg] {query.split()[0]} beats earnings estimates; management guides higher for next quarter.",
        f"[WSJ] Macro headwinds weigh on {query.split()[0]} as Fed signals higher-for-longer rates.",
    ]
    return "\n".join(mock_news)


@tool
def sec_filing_search(query: str) -> str:
    """
    Searches SEC filings (10-K, 10-Q) for fundamental data and risk disclosures.
    Returns simulated filing summaries (replace with SEC EDGAR API in production).
    """
    return (
        f"SEC Filing Summary for '{query}':\n"
        f"- 10-K FY2024: Revenue $XX.XB (+12% YoY), Operating Income margin 28%\n"
        f"- Key risks: Regulatory uncertainty, supply chain concentration, FX headwinds\n"
        f"- Share buyback program: $90B authorized, $15B remaining\n"
        f"- Insider activity: CFO purchased 5,000 shares at market price last month"
    )


# Bundle all tools for agent binding
ALL_TOOLS = [
    stock_fundamentals_lookup,
    technical_indicators_lookup,
    live_price_lookup,
    market_news_search,
    sec_filing_search,
]


# ─────────────────────────────────────────────
# Dataset generation
# ─────────────────────────────────────────────

SCENARIOS = [
    {
        "context": "Revenue up 12% YoY, P/E at 28x, strong iPhone demand in Asia, RSI 62",
        "decision": "buy",
    },
    {
        "context": "Data center GPU demand 3x backlog, 122% revenue growth, AI tailwind",
        "decision": "buy",
    },
    {
        "context": "Regulatory headwinds EU, slowing ad revenue, P/E at 35x elevated",
        "decision": "hold",
    },
    {
        "context": "Revenue declining 8% YoY, margin compression, EV demand softening",
        "decision": "sell",
    },
    {
        "context": "Cloud growth re-accelerating, AI Copilot adoption strong, FCF 3%",
        "decision": "buy",
    },
    {
        "context": "RSI overbought 71, MACD divergence, insider selling detected",
        "decision": "sell",
    },
    {
        "context": "Golden cross confirmed, earnings beat 3 consecutive quarters, buybacks",
        "decision": "buy",
    },
    {
        "context": "Flat revenue, macro uncertainty, rate-sensitive sector under pressure",
        "decision": "hold",
    },
    {
        "context": "New product cycle starting, analyst upgrades, institutional accumulation",
        "decision": "buy",
    },
    {
        "context": "Debt levels rising, FCF declining, management guidance cut twice",
        "decision": "sell",
    },
]

TICKERS = ["AAPL", "NVDA", "TSLA", "MSFT", "AMZN", "META", "GOOG", "JPM"]


def load_and_prepare_dataset(
    n_samples: int = 80,
) -> tuple[List[TradingTask], List[TradingTask]]:
    """Constructs and splits a financial analysis dataset (80/20 train/val split)."""
    print(f"Preparing financial analysis dataset ({n_samples} samples)...")
    tasks = []
    for i in range(n_samples):
        scenario = SCENARIOS[i % len(SCENARIOS)]
        ticker = random.choice(TICKERS)
        tasks.append(
            TradingTask(
                id=f"trade_{i:04d}",
                goal=f"Analyze {ticker} and provide a trading recommendation given current market conditions.",
                context=scenario["context"],
                expected_decision=scenario["decision"],
            )
        )

    split = int(0.8 * len(tasks))
    train, val = tasks[:split], tasks[split:]
    print(f"  Train: {len(train)} | Val: {len(val)}")
    return train, val
