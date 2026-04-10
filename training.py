"""
training.py — Hierarchical RL Training Architecture

Implements three learning algorithms, one per agent tier:

  1. SFTOnSuccess          → Junior Analysts
     Filters high-reward rollouts, extracts their conversations,
     saves them as a fine-tuning dataset (JSONL). In production,
     pipe this into Unsloth or TRL's SFTTrainer.

  2. PromptPPO             → Senior Strategist
     Lightweight PPO-style prompt evolution: keeps a population
     of system prompt variants, runs rollouts, applies reward-weighted
     updates to select/mutate the best-performing variants.
     (Full VERL/vLLM PPO requires GPU; this version works CPU-only.)

  3. ContextualBanditRL    → CIO selection policy
     Online logistic regression bandit that learns which thesis type
     (Technical, Fundamental, Sentiment) tends to lead to the best
     downstream reward, updating after every rollout.
"""

from rich.table import Table
import joblib
import json

from tools import TradingTask
import json
import os
import time
import random
import copy
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from rich.console import Console
from rich.table import Table

from tools import TradingTask

console = Console()


# ─────────────────────────────────────────────
# Rollout record — stores one agent execution
# ─────────────────────────────────────────────


@dataclass
class RolloutRecord:
    task_id: str
    final_state: dict
    reward: float
    scores: dict
    messages: List[dict] = field(default_factory=list)  # serialized message history
    cio_choice: Optional[int] = None  # 0/1/2 — which thesis CIO selected
    thesis_texts: List[str] = field(default_factory=list)


# ─────────────────────────────────────────────
# 1. SFT on Success — Junior Analysts
# ─────────────────────────────────────────────


class SFTOnSuccess:
    """
    Collects high-reward rollouts and saves Junior Analyst conversations
    as a fine-tuning dataset.

    In production:
      - Load the JSONL with HuggingFace datasets
      - Pass to Unsloth's FastLanguageModel + TRL SFTTrainer
      - Serve the fine-tuned checkpoint via Ollama (Modelfile)
    """

    def __init__(self, reward_threshold: float = 0.75, output_dir: str = "./sft_data"):
        self.reward_threshold = reward_threshold
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dataset: List[dict] = []

    def ingest_rollout(self, record: RolloutRecord):
        """Add a rollout to the SFT dataset if reward exceeds threshold."""
        if record.reward < self.reward_threshold:
            return

        state = record.final_state
        theses = state.get("initial_theses", [])
        for thesis in theses:
            sample = {
                "messages": [
                    {"role": "user", "content": state.get("trading_goal", "")},
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "thesis": thesis.get("thesis", ""),
                                "supporting_evidence": thesis.get(
                                    "supporting_evidence", []
                                ),
                            }
                        ),
                    },
                ],
                "reward": record.reward,
                "agent": thesis.get("agent_name", ""),
            }
            self.dataset.append(sample)

    def save_dataset(self) -> str:
        """Saves the collected SFT dataset to JSONL."""
        ts = int(time.time())
        path = self.output_dir / f"junior_sft_{ts}.jsonl"
        with open(path, "w") as f:
            for sample in self.dataset:
                f.write(json.dumps(sample) + "\n")
        console.print(
            f"[green]  [SFT] Saved {len(self.dataset)} samples → {path}[/green]"
        )
        return str(path)

    def summary(self):
        console.print(
            f"  [SFT] Dataset size: {len(self.dataset)} high-reward examples "
            f"(threshold ≥ {self.reward_threshold})"
        )


# ─────────────────────────────────────────────
# 2. PromptPPO — Senior Strategist
# ─────────────────────────────────────────────

STRATEGIST_PROMPT_VARIANTS = [
    # Variant 0 — Base (concise)
    """You are a senior investment strategist. Deepen the thesis with additional research.
Respond ONLY with valid JSON: {"refined_thesis": "..."}""",
    # Variant 1 — Evidence-first
    """You are a senior investment strategist. Before forming a thesis, list the key data points.
Then synthesize them into a specific, evidence-backed thesis.
Respond ONLY with valid JSON: {"refined_thesis": "..."}""",
    # Variant 2 — Risk-aware framing
    """You are a senior investment strategist focused on asymmetric risk/reward.
Always frame the thesis in terms of what could go wrong AND the margin of safety.
Respond ONLY with valid JSON: {"refined_thesis": "..."}""",
    # Variant 3 — Catalyst-driven
    """You are a senior investment strategist who focuses on near-term catalysts.
Identify the specific event or datapoint that will prove or disprove the thesis.
Respond ONLY with valid JSON: {"refined_thesis": "..."}""",
]


class PromptPPO:
    """
    Lightweight prompt-space PPO for the Senior Strategist.

    Maintains a population of prompt variants and their estimated value (Q).
    After each rollout, updates Q using a reward-weighted exponential moving average.
    Selects the next prompt via ε-greedy exploration.

    For full gradient-based PPO: pipe rollout data into VERL/TRL PPOTrainer
    with a vLLM inference server. This version is hardware-agnostic.
    """

    def __init__(
        self, variants: List[str] = None, epsilon: float = 0.2, alpha: float = 0.3
    ):
        self.variants = variants or STRATEGIST_PROMPT_VARIANTS
        self.q_values = [0.5] * len(self.variants)  # Initial optimism
        self.counts = [0] * len(self.variants)
        self.epsilon = epsilon  # Exploration rate
        self.alpha = alpha  # EMA learning rate
        self.history: List[Tuple[int, float]] = []

    def select_variant(self) -> Tuple[int, str]:
        """ε-greedy selection: explore randomly or exploit best-known variant."""
        if random.random() < self.epsilon:
            idx = random.randrange(len(self.variants))
        else:
            idx = int(np.argmax(self.q_values))
        return idx, self.variants[idx]

    def update(self, variant_idx: int, reward: float):
        """EMA update of Q-value for the selected variant."""
        old_q = self.q_values[variant_idx]
        self.q_values[variant_idx] = (1 - self.alpha) * old_q + self.alpha * reward
        self.counts[variant_idx] += 1
        self.history.append((variant_idx, reward))

    def best_variant(self) -> Tuple[int, str]:
        idx = int(np.argmax(self.q_values))
        return idx, self.variants[idx]

    def summary_table(self):
        table = Table(title="PromptPPO — Strategist Variant Performance")
        table.add_column("Idx", style="cyan")
        table.add_column("Q-Value", style="green")
        table.add_column("Uses", style="yellow")
        table.add_column("Prompt Preview")
        for i, (q, c, p) in enumerate(zip(self.q_values, self.counts, self.variants)):
            table.add_row(str(i), f"{q:.3f}", str(c), p[:60] + "…")
        console.print(table)

    def save(self, filepath: str = "prompt_ppo_state.json"):
        """Saves the PPO Q-values to disk."""
        data = {
            "q_values": self.q_values,
            "counts": self.counts,
            "epsilon": self.epsilon,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f)


# ─────────────────────────────────────────────
# 3. Contextual Bandit — CIO selection policy
# ─────────────────────────────────────────────


class ContextualBanditRL:
    """
    Online logistic regression bandit for the CIO's thesis selection policy.

    Context:  concatenated thesis texts (hashed features)
    Action:   index of the selected thesis (0=Technical, 1=Fundamental, 2=Sentiment)
    Reward:   final weighted reward from downstream pipeline

    The SGDClassifier with warm_start=True enables online (incremental) learning —
    each new rollout immediately updates the policy without a full retrain.
    """

    def __init__(self, n_actions: int = 3):
        self.n_actions = n_actions
        self.policy = SGDClassifier(
            loss="log_loss",
            warm_start=True,
            max_iter=1,
            tol=None,
            learning_rate="optimal",
        )
        self.vectorizer = HashingVectorizer(n_features=2**12, alternate_sign=False)
        self.is_fitted = False
        self.update_count = 0
        self.reward_per_action = [[] for _ in range(n_actions)]

    def _featurize(self, thesis_texts: List[str]) -> np.ndarray:
        """Convert thesis texts into a single feature matrix."""
        combined = " [SEP] ".join(thesis_texts)
        return self.vectorizer.transform([combined])

    def update(self, thesis_texts: List[str], chosen_action: int, reward: float):
        """
        Update the policy after observing a reward for a (context, action) pair.
        Uses reward-proportional sample weights so high-reward actions
        are reinforced more strongly.
        """
        if not thesis_texts or chosen_action >= len(thesis_texts):
            return

        X = self._featurize(thesis_texts)
        y = np.array([chosen_action])
        weight = np.array([max(reward, 0.01)])  # weight ∝ reward

        if self.is_fitted:
            self.policy.partial_fit(
                X, y, sample_weight=weight, classes=np.arange(self.n_actions)
            )
        else:
            self.policy.fit(
                X, y, sample_weight=weight, classes=np.arange(self.n_actions)
            )
            self.is_fitted = True

        self.update_count += 1
        self.reward_per_action[chosen_action].append(reward)

    def predict(self, thesis_texts: List[str]) -> int:
        """Predict the best thesis index for a given set of theses."""
        if not self.is_fitted:
            return 0  # Default to Technical Analyst before any data
        X = self._featurize(thesis_texts)
        return int(self.policy.predict(X)[0])

    def summary(self):
        labels = ["Technical", "Fundamental", "Sentiment"]
        table = Table(title="Contextual Bandit — CIO Selection Policy")
        table.add_column("Analyst", style="cyan")
        table.add_column("Times Selected", style="yellow")
        table.add_column("Avg Reward", style="green")
        for i, label in enumerate(labels[: self.n_actions]):
            rewards = self.reward_per_action[i]
            avg = f"{np.mean(rewards):.3f}" if rewards else "—"
            table.add_row(label, str(len(rewards)), avg)
        console.print(f"  [Bandit] Total updates: {self.update_count}")
        console.print(table)

    def save(self, filepath: str = "bandit_policy.pkl"):
        """Saves the SGDClassifier policy to disk."""
        joblib.dump(self.policy, filepath)
