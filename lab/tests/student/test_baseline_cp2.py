"""Independent checks for Baseline history and exact accounting."""
import pytest

from agent_baseline import BaselineAgent
from memory_store import estimate_tokens


def test_full_prompt_accounting_and_thread_isolation(config):
    agent = BaselineAgent(config, force_offline=True)
    history = []
    total_tokens = total_prompt = 0
    for message in ("Tôi tên là Thảo Vy.", "Tôi tên gì?", "Tôi sống ở Vinh."):
        history.append(message)
        expected_prompt = sum(estimate_tokens(text) for text in history)
        result = agent.reply("reader", "one", message)
        assert result["prompt_tokens"] == expected_prompt
        history.append(result["response"])
        total_tokens += estimate_tokens(message) + estimate_tokens(result["response"])
        total_prompt += expected_prompt
        assert agent.token_usage("one") == total_tokens
        assert agent.prompt_token_usage("one") == total_prompt
    assert "Thảo Vy" in agent.reply("reader", "one", "Tôi tên gì?")["response"]
    assert "Thảo Vy" not in agent.reply("reader", "fresh", "Tôi tên gì?")["response"]
    assert agent.token_usage("unseen") == agent.prompt_token_usage("unseen") == 0
    assert agent.compaction_count("one") == agent.memory_file_size("reader") == 0
    assert not list(config.state_dir.rglob("User.md"))


def test_correction_and_instance_restart(config):
    agent = BaselineAgent(config, force_offline=True)
    agent.reply("reader", "one", "Tôi sống ở Vinh.")
    agent.reply("reader", "one", "Tôi không còn ở Vinh, giờ tôi sống ở Hội An.")
    answer = agent.reply("reader", "one", "Tôi sống ở đâu?")["response"]
    assert "Hội An" in answer and "Vinh" not in answer
    restarted = BaselineAgent(config, force_offline=True)
    assert "Hội An" not in restarted.reply("reader", "one", "Tôi sống ở đâu?")["response"]
    with pytest.raises(ValueError):
        agent.reply("other", "one", "Tôi sống ở đâu?")


def test_offline_is_repeatable(config):
    first = BaselineAgent(config, force_offline=True)
    second = BaselineAgent(config, force_offline=True)
    for message in ("Mình tên là Thanh Hà.", "Mình tên gì?"):
        assert first.reply("person", "one", message) == second.reply("person", "one", message)
