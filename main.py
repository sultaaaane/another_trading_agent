"""
main.py — 3-Phase Training Loop

Orchestrates the full self-improving multi-agent training pipeline:

  Phase 1: Initial data gathering — run baseline agent, collect rollouts
  Phase 2: SFT on Junior Analysts — save high-reward conversations as fine-tuning data
  Phase 3: PPO-style prompt evolution — optimize Senior Strategist prompts
  Phase 4: Contextual Bandit — train CIO selection policy

Run:
  python main.py                     # Full training pipeline (5 rollouts per phase)
  python main.py --rollouts 20       # More rollouts for better training signal
  python main.py --ticker NVDA       # Single inference run, no training
"""

import argparse
import json
import time
from typing import List

from langchain_core.messages import HumanMessage
from rich.console import Console
from rich.panel import Panel
from rich.progress import track

from graph import compile_graph
from reward import evaluate_final_state
from tools import load_and_prepare_dataset, TradingTask
from training import SFTOnSuccess, PromptPPO, ContextualBanditRL, RolloutRecord
from agents import STRATEGIST_LLM, PROMPTS, create_agent_runner, ALL_TOOLS
from langchain_ollama import ChatOllama

console = Console()


# ─────────────────────────────────────────────
# Single rollout execution
# ─────────────────────────────────────────────


def run_rollout(
    task: TradingTask,
    graph,
    rollout_id: str = "ro-000",
) -> RolloutRecord:
    """Executes one full agent workflow and scores the result."""

    initial_state = {
        "trading_goal": task["goal"],
        "messages": [HumanMessage(content=task["goal"])],
        "turn_count": 0,
        "initial_theses": [],
        "selected_thesis": None,
        "cio_justification": "",
        "refined_thesis": "",
        "trading_strategy": None,
        "risk_review": None,
        "compliance_review": None,
        "final_strategy": None,
        "final_decision": None,
        "final_rationale": "",
        "final_evaluation": {},
        "reward_history": [],
        "sender": "",
    }

    console.print(
        f"\n[bold cyan]── Rollout {rollout_id} | Task: {task['id']} ──[/bold cyan]"
    )
    console.print(f"   Goal: {task['goal'][:80]}…")

    try:
        final_state = graph.invoke(initial_state)
    except Exception as e:
        console.print(f"[red]  ✗ Rollout failed: {e}[/red]")
        return RolloutRecord(
            task_id=task["id"],
            final_state={},
            reward=0.0,
            scores={},
        )

    scores, reward = evaluate_final_state(final_state, task["context"])
    final_state["final_evaluation"] = scores

    # Extract CIO choice info for bandit training
    theses = final_state.get("initial_theses", [])
    selected = final_state.get("selected_thesis")
    cio_choice = None
    if selected and theses:
        for i, t in enumerate(theses):
            if t.get("agent_name") == selected.get("agent_name"):
                cio_choice = i
                break

    thesis_texts = [t.get("thesis", "") for t in theses]

    console.print(
        f"   [bold]Decision:[/bold] {final_state.get('final_decision','—')}  "
        f"[bold]Reward:[/bold] [green]{reward:.3f}[/green]"
    )

    return RolloutRecord(
        task_id=task["id"],
        final_state=final_state,
        reward=reward,
        scores=scores,
        cio_choice=cio_choice,
        thesis_texts=thesis_texts,
    )


# ─────────────────────────────────────────────
# Training phases
# ─────────────────────────────────────────────


def phase1_gather(tasks: List[TradingTask], n_rollouts: int) -> List[RolloutRecord]:
    """Phase 1: Baseline data collection with the default graph."""
    console.print(
        Panel(
            "[bold]Phase 1 — Initial Data Gathering[/bold]\nRunning baseline agent rollouts…"
        )
    )
    graph = compile_graph()
    records = []
    for i, task in enumerate(tasks[:n_rollouts]):
        record = run_rollout(task, graph, rollout_id=f"p1-{i:03d}")
        records.append(record)
    avg = sum(r.reward for r in records) / max(len(records), 1)
    console.print(
        f"\n[cyan]Phase 1 complete — {len(records)} rollouts, avg reward: {avg:.3f}[/cyan]"
    )
    return records


def phase2_sft(records: List[RolloutRecord]) -> SFTOnSuccess:
    """Phase 2: Fine-tuning data extraction for Junior Analysts."""
    console.print(
        Panel(
            "[bold]Phase 2 — SFT on Junior Analysts[/bold]\nExtracting high-reward conversations…"
        )
    )
    sft = SFTOnSuccess(reward_threshold=0.65)
    for r in records:
        sft.ingest_rollout(r)
    sft.summary()
    if sft.dataset:
        path = sft.save_dataset()
        console.print(
            f"[green]  → Load {path} into Unsloth/TRL SFTTrainer to fine-tune the junior LLM[/green]"
        )
    else:
        console.print(
            "[yellow]  No rollouts exceeded the reward threshold yet. Run more rollouts.[/yellow]"
        )
    return sft


def phase3_ppo(
    tasks: List[TradingTask],
    n_rollouts: int,
    existing_records: List[RolloutRecord],
) -> tuple[PromptPPO, List[RolloutRecord]]:
    """Phase 3: PromptPPO — evolve the Senior Strategist's system prompt."""
    console.print(
        Panel(
            "[bold]Phase 3 — PromptPPO for Senior Strategist[/bold]\nExploring prompt variants…"
        )
    )
    ppo = PromptPPO(epsilon=0.3, alpha=0.25)
    new_records = []

    # Seed Q-values from Phase 1 data (cold start)
    for r in existing_records:
        ppo.update(0, r.reward)  # All Phase 1 used variant 0

    for i, task in enumerate(tasks[:n_rollouts]):
        variant_idx, variant_prompt = ppo.select_variant()
        console.print(f"  [PPO] Using variant {variant_idx} for rollout p3-{i:03d}")

        # Build graph with the selected prompt variant for StrategyRefiner
        custom_llm = ChatOllama(model="mistral", temperature=0.1)
        override_runner = create_agent_runner(custom_llm, variant_prompt, ALL_TOOLS)
        graph = compile_graph(strategist_runner_override=override_runner)

        record = run_rollout(task, graph, rollout_id=f"p3-{i:03d}")
        ppo.update(variant_idx, record.reward)
        ppo.save()  # Save Q-values to disk
        new_records.append(record)

    ppo.summary_table()
    best_idx, best_prompt = ppo.best_variant()
    console.print(
        f"\n[green]  Best variant: {best_idx} (Q={ppo.q_values[best_idx]:.3f})[/green]"
    )
    return ppo, new_records


def phase4_bandit(records: List[RolloutRecord]) -> ContextualBanditRL:
    """Phase 4: Train the CIO's contextual bandit selection policy."""
    console.print(
        Panel(
            "[bold]Phase 4 — Contextual Bandit for CIO[/bold]\nLearning which analyst type wins…"
        )
    )
    bandit = ContextualBanditRL(n_actions=3)

    trained = 0
    for r in records:
        if r.cio_choice is not None and r.thesis_texts:
            bandit.update(r.thesis_texts, r.cio_choice, r.reward)
            bandit.save()  # Save CIO bandit policy to disk
            trained += 1

    console.print(f"  [Bandit] Trained on {trained} rollouts with valid CIO choices")
    bandit.summary()
    return bandit


# ─────────────────────────────────────────────
# Single inference (no training)
# ─────────────────────────────────────────────


def run_single(ticker: str):
    """Run one inference pass and print the final trading decision."""
    task = TradingTask(
        id="manual-001",
        goal=f"Analyze {ticker} and provide a trading recommendation.",
        context=f"User-requested analysis for {ticker}",
        expected_decision="unknown",
    )
    graph = compile_graph()
    record = run_rollout(task, graph, rollout_id="manual")

    state = record.final_state
    console.print(
        Panel(
            f"[bold]Ticker:[/bold] {ticker}\n"
            f"[bold]Decision:[/bold] {state.get('final_decision', 'N/A')}\n"
            f"[bold]Rationale:[/bold] {state.get('final_rationale', 'N/A')}\n"
            f"[bold]Reward Score:[/bold] {record.reward:.3f}",
            title="Final Trading Decision",
            border_style="green" if state.get("final_decision") == "GO" else "red",
        )
    )


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Self-Improving Multi-Agent Trading System"
    )
    parser.add_argument(
        "--rollouts", type=int, default=5, help="Rollouts per training phase"
    )
    parser.add_argument(
        "--ticker", type=str, default=None, help="Run single inference for a ticker"
    )
    parser.add_argument(
        "--phase", type=int, default=0, help="Run only a specific phase (1-4), 0=all"
    )
    args = parser.parse_args()

    if args.ticker:
        run_single(args.ticker)
        return

    train_tasks, val_tasks = load_and_prepare_dataset(n_samples=100)
    all_records: List[RolloutRecord] = []

    console.print(
        Panel(
            "[bold green]Self-Improving Multi-Agent Trading System[/bold green]\n"
            "Architecture: Junior Analysts → CIO → Senior Strategist → Review Board → Portfolio Manager\n"
            "RL Stack: SFT (Analysts) · PromptPPO (Strategist) · Contextual Bandit (CIO)",
            title="Starting Training Pipeline",
        )
    )

    # Phase 1 — Always run
    if args.phase in (0, 1):
        p1_records = phase1_gather(train_tasks, args.rollouts)
        all_records.extend(p1_records)

    # Phase 2 — SFT
    if args.phase in (0, 2):
        phase2_sft(all_records)

    # Phase 3 — PromptPPO
    if args.phase in (0, 3):
        _, p3_records = phase3_ppo(val_tasks, args.rollouts, all_records)
        all_records.extend(p3_records)

    # Phase 4 — Bandit
    if args.phase in (0, 4):
        phase4_bandit(all_records)

    # Final summary
    if all_records:
        rewards = [r.reward for r in all_records]
        console.print(
            Panel(
                f"Total rollouts: {len(all_records)}\n"
                f"Avg reward:     {sum(rewards)/len(rewards):.3f}\n"
                f"Best reward:    {max(rewards):.3f}\n"
                f"Worst reward:   {min(rewards):.3f}",
                title="Training Pipeline Complete",
                border_style="green",
            )
        )


if __name__ == "__main__":
    main()
