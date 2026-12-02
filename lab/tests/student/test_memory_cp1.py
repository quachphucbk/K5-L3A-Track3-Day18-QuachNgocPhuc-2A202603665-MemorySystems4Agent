"""Additional CP1 checks using independent data and temporary state."""
import pytest

from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


def test_correction_and_noise():
    facts = extract_profile_updates("Mình sống ở Đà Lạt. Mình làm kỹ sư phần mềm.")
    facts.update(extract_profile_updates("Mình không còn ở Đà Lạt, giờ mình chuyển sang sống ở Quy Nhơn."))
    for text in ("Mình sống ở Tokyo phải không?", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.",
                 "Mình làm phi hành gia chỉ là câu đùa."):
        facts.update(extract_profile_updates(text))
    assert facts == {"location": "Quy Nhơn", "profession": "kỹ sư phần mềm"}


def test_symlink_cannot_escape_profile_root(tmp_path):
    root = tmp_path / "profiles"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "reader").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        UserProfileStore(root).write_text("reader", "private")
    assert not (outside / "User.md").exists()


def test_compaction_keeps_corrected_fact_and_reduces_context():
    manager = CompactMemoryManager(threshold_tokens=100, keep_messages=2)
    texts = ["Mình tên là Bảo Trâm. Mình sống ở Đà Lạt.",
             "Mình không còn ở Đà Lạt, giờ mình sống ở Quy Nhơn."]
    texts += [f"Bối cảnh số {i}: " + "Thông tin kỹ thuật bổ sung. " * 60 for i in range(12)]
    for text in texts:
        manager.append("a", "user", text)
    context = manager.context("a")
    assert context["messages"] == [{"role": "user", "content": text} for text in texts[-2:]]
    assert "name: Bảo Trâm" in context["summary"]
    assert "location: Quy Nhơn" in context["summary"]
    assert "location: Đà Lạt" not in context["summary"]
    assert manager.compaction_count("a") > 1
    load = estimate_tokens(context["summary"]) + sum(estimate_tokens(m["content"]) for m in context["messages"])
    assert load < sum(estimate_tokens(text) for text in texts)
    context["messages"].clear()
    assert len(manager.context("a")["messages"]) == 2
    assert manager.context("unseen") == {"messages": [], "summary": "", "compactions": 0}


def test_zero_recent_messages_still_preserves_fact():
    manager = CompactMemoryManager(threshold_tokens=0, keep_messages=0)
    manager.append("a", "user", "Tôi tên là Hải Anh.")
    assert manager.context("a")["messages"] == []
    assert "Hải Anh" in manager.context("a")["summary"]
    assert manager.compaction_count("a") == 1
