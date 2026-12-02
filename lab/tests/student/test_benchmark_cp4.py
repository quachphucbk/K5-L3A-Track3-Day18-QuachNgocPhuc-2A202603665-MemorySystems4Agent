"""Benchmark edge cases beyond fixed protocol checks."""
from agent_advanced import AdvancedAgent
from benchmark import heuristic_quality, recall_points, run_agent_benchmark


def test_empty_suite_has_zero_metrics(config):
    row = run_agent_benchmark("Advanced", AdvancedAgent(config, force_offline=True), [], config)
    assert (row.agent_tokens_only, row.prompt_tokens_processed, row.recall_score,
            row.response_quality, row.memory_growth_bytes, row.compactions) == (0, 0, 0, 0, 0, 0)


def test_all_users_and_recall_threads_enter_totals(config):
    agent = AdvancedAgent(config, force_offline=True)
    conversations = [
        {"id": "same", "user_id": "alpha", "turns": ["Tôi tên là Mai Anh."],
         "recall_questions": [{"question": "Tôi tên gì?", "expected_contains": ["Mai Anh"]}]},
        {"id": "same", "user_id": "beta", "turns": ["Tôi tên là Bảo Ngọc."],
         "recall_questions": [{"question": "Tôi tên gì?", "expected_contains": ["Bảo Ngọc"]}]},
    ]
    row = run_agent_benchmark("Advanced", agent, conversations, config)
    threads = list(agent.thread_tokens)
    assert len(threads) == 4
    assert row.agent_tokens_only == sum(agent.token_usage(thread) for thread in threads)
    assert row.prompt_tokens_processed == sum(agent.prompt_token_usage(thread) for thread in threads)
    assert row.compactions == sum(agent.compaction_count(thread) for thread in threads)
    assert row.memory_growth_bytes == sum(agent.memory_file_size(user) for user in ("alpha", "beta"))
    assert row.recall_score == 1 and row.response_quality == 5


def test_quality_formula_and_known_limitation():
    assert heuristic_quality("Huế", ["Huế", "Python"]) == 2.5
    assert heuristic_quality("", []) == 0
    # Matching a negated fact still scores: this is deliberately documented.
    assert recall_points("Tôi không sống ở Huế", ["Huế"]) == 1
