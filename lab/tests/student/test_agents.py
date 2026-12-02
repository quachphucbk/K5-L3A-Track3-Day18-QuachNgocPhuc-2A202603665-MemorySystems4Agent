from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def make_config(tmp_path: Path):
    """Each test owns its offline runtime and compaction settings."""
    return replace(load_config(tmp_path), state_dir=tmp_path / "runtime",
                   compact_threshold_tokens=80, compact_keep_messages=2, live_mode=False)


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(make_config(tmp_path).state_dir / "profiles")
    assert store.read_text("person") == ""
    path = store.write_text("person", "Hội An và Hội An")
    store.write_text("other", "Vinh")
    assert path.is_file() and path.name == "User.md"
    assert store.edit_text("person", "Hội An", "Quy Nhơn") is True
    assert store.read_text("person") == "Quy Nhơn và Hội An"
    assert store.edit_text("person", "không có", "x") is False
    assert store.read_text("other") == "Vinh"
    assert UserProfileStore(store.root_dir).read_text("person") == "Quy Nhơn và Hội An"
    assert store.file_size("person") == len("Quy Nhơn và Hội An".encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    texts = ["Tôi tên là Thanh Hà."] + ["Bối cảnh dài cần nén. " * 50 + str(i) for i in range(8)]
    for text in texts:
        manager.append("one", "user", text)
    context = manager.context("one")
    assert context["messages"] == [{"role": "user", "content": text} for text in texts[-2:]]
    assert "Thanh Hà" in context["summary"]
    assert context["compactions"] == manager.compaction_count("one") >= 2
    assert estimate_tokens(context["summary"]) < sum(estimate_tokens(text) for text in texts[:-2])
    manager.append("other", "user", "độc lập")
    assert manager.compaction_count("other") == 0
    assert manager.context("other")["messages"] == [{"role": "user", "content": "độc lập"}]


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    statement = "Tôi tên là Bảo Trâm. Tôi sống ở Hội An."
    for agent in (baseline, advanced):
        agent.reply("reader", "learn", statement)
    assert "Bảo Trâm" in baseline.reply("reader", "learn", "Tôi tên gì?")["response"]
    assert "Bảo Trâm" not in baseline.reply("reader", "fresh", "Tôi tên gì?")["response"]
    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("reader", "fresh", "Tôi tên gì và sống ở đâu?")["response"]
    assert "Bảo Trâm" in answer and "Hội An" in answer
    assert "Bảo Trâm" not in restarted.reply("other", "other", "Tôi tên gì?")["response"]
    assert baseline.memory_file_size("reader") == 0
    assert advanced.memory_file_size("reader") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    messages = ["Tôi tên là Thanh Hà."] + ["Bối cảnh về vận hành hệ thống phần mềm. " * 30 + str(i) for i in range(24)]
    for text in messages:
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)
    assert advanced.compaction_count("long") > 1
    assert baseline.compaction_count("long") == 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
    assert "Thanh Hà" in advanced.reply("reader", "fresh", "Tôi tên gì?")["response"]
