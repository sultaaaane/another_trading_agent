from typing import TypedDict, Annotated
import operator


class TradingAgentState(TypedDict):
    ticker: str
    market_data: str
    decision: str
    reflection: str
    refined_decision: str
    iteration: int
    max_iterations: int
    final_output: str
