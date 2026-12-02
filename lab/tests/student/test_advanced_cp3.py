"""Additional CP3 checks independent of benchmark data."""
import pytest

from agent_advanced import AdvancedAgent
from memory_store import estimate_tokens


def test_profile_correction_survives_restart_and_question(config):
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("reader", "old", "Tôi tên là Bảo Trâm. Tôi sống ở Đà Lạt.")
    agent.reply("reader", "old", "Tôi không còn ở Đà Lạt, giờ tôi sống ở Quy Nhơn.")
    before = agent.profile_store.read_text("reader")
    assert "Quy Nhơn" in before and "Đà Lạt" not in before
    agent.reply("reader", "question", "Tôi sống ở Đà Lạt phải không?")
    assert agent.profile_store.read_text("reader") == before
    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("reader", "new", "Tôi tên gì và sống ở đâu?")["response"]
    assert "Bảo Trâm" in answer and "Quy Nhơn" in answer and "Đà Lạt" not in answer
    assert "Bảo Trâm" not in restarted.reply("other", "other", "Tôi tên gì?")["response"]
    with pytest.raises(ValueError):
        restarted.reply("other", "new", "Tôi tên gì?")


def test_exact_prompt_and_conversation_accounting(config):
    config.compact_threshold_tokens = 10000
    agent = AdvancedAgent(config, force_offline=True)
    history = []
    total_prompt = total_tokens = 0
    for message in ("Tôi tên là Hải Anh.", "Tôi tên gì?"):
        result = agent.reply("reader", "one", message)
        history.append(message)
        expected = estimate_tokens(agent.profile_store.read_text("reader"))
        expected += sum(estimate_tokens(text) for text in history)
        assert result["prompt_tokens"] == expected
        history.append(result["response"])
        total_prompt += expected
        total_tokens += estimate_tokens(message) + estimate_tokens(result["response"])
        assert agent.prompt_token_usage("one") == total_prompt
        assert agent.token_usage("one") == total_tokens
    assert agent.token_usage("unknown") == agent.prompt_token_usage("unknown") == 0


def test_profile_notes_preserved_and_summary_used(config):
    agent = AdvancedAgent(config, force_offline=True)
    agent.profile_store.write_text("reader", "# Ghi chú riêng\nNội dung cần giữ.\n")
    agent.reply("reader", "one", "Tôi tên là Hải Anh.")
    assert "Nội dung cần giữ." in agent.profile_store.read_text("reader")
    # Thread-local facts can also be recovered from compact summary.
    agent.compact_memory.append("summary", "user", "Tôi sống ở Hội An.")
    for i in range(6):
        agent.compact_memory.append("summary", "user", "Bối cảnh kỹ thuật. " * 50 + str(i))
    assert "Hội An" in agent.reply("reader", "summary", "Tôi sống ở đâu?")["response"]
