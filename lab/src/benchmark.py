from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Load the supplied JSON without modifying its bytes."""
    conversations = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(conversations, list):
        raise ValueError("Conversations must be a JSON list")
    return conversations


def recall_points(answer: str, expected: list[str]) -> float:
    """NFC/case-insensitive substring recall: none/partial/all = 0/0.5/1."""
    if not expected:
        return 0.0
    normalized = unicodedata.normalize("NFC", answer).casefold()
    hits = sum(unicodedata.normalize("NFC", value).casefold() in normalized for value in expected)
    return 1.0 if hits == len(expected) else 0.5 if hits else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Quality = 5 * recall; only a recall proxy, not semantic correctness.

    This cannot penalize contradictions, verbosity or failure to follow style.
    It is averaged over recall responses, just like recall_score.
    """
    return 5.0 * recall_points(answer, expected)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Train then immediately recall, one fresh thread per question.

    The caller supplies a fresh agent/state per suite. All training and recall
    threads enter counters; persistent profiles remain available across the suite.
    """
    users = {conversation["user_id"] for conversation in conversations}
    initial_bytes = sum(agent.memory_file_size(user) for user in users)
    threads: list[str] = []
    recall_scores: list[float] = []
    qualities: list[float] = []
    for index, conversation in enumerate(conversations):
        user = conversation["user_id"]
        training = f"train-{index}"
        threads.append(training)
        for message in conversation["turns"]:
            agent.reply(user, training, message)
        for question_index, question in enumerate(conversation.get("recall_questions", [])):
            thread = f"recall-{index}-{question_index}"
            threads.append(thread)
            # Expected answers are exclusively used by scoring, never by agents.
            answer = agent.reply(user, thread, question["question"])["response"]
            expected = question["expected_contains"]
            recall_scores.append(recall_points(answer, expected))
            qualities.append(heuristic_quality(answer, expected))
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread) for thread in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread) for thread in threads),
        recall_score=sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
        response_quality=sum(qualities) / len(qualities) if qualities else 0.0,
        memory_growth_bytes=sum(agent.memory_file_size(user) for user in users) - initial_bytes,
        compactions=sum(agent.compaction_count(thread) for thread in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    headers = ["Agent", "Agent tokens only", "Prompt tokens processed", "Cross-session recall",
               "Response quality", "Memory growth (bytes)", "Compactions"]
    values = [[row.agent_name, row.agent_tokens_only, row.prompt_tokens_processed,
               row.recall_score, row.response_quality, row.memory_growth_bytes, row.compactions]
              for row in rows]
    return tabulate(values, headers=headers, tablefmt="github", floatfmt=".3f")


def main() -> None:
    """Run both offline suites with independent temporary state per agent."""
    config = load_config(Path(__file__).resolve().parents[2])
    suites = [("Standard benchmark", "conversations.json"),
              ("Long-context stress benchmark", "advanced_long_context.json")]
    for title, filename in suites:
        conversations = load_conversations(config.data_dir / filename)
        rows = []
        for name, agent_class in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            with TemporaryDirectory(prefix="memory-benchmark-") as directory:
                suite_config = replace(config, state_dir=Path(directory), live_mode=False)
                agent = agent_class(suite_config, force_offline=True)
                rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
        turns = sum(len(conversation["turns"]) for conversation in conversations)
        questions = sum(len(conversation.get("recall_questions", [])) for conversation in conversations)
        print(f"\n## {title}")
        print(f"{len(conversations)} conversations / {turns} training turns / {questions} recall questions\n")
        print(format_rows(rows))
    print("\nQuality = 5 × recall; averaged over recall responses. Token estimates include recall turns.")
    print("Offline substring scoring does not measure semantic correctness or API billing.")


if __name__ == "__main__":
    main()
