from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

from vi_text import normalize_text, split_sentences

PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    """Deterministic character-based estimate, not a provider tokenizer."""
    return (len(text.strip()) + 3) // 4


@dataclass
class UserProfileStore:
    """One UTF-8 Markdown profile per user, confined to root_dir."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        # Reject unsafe IDs instead of lossy slugification that can merge users.
        if not user_id or user_id in {".", ".."} or not re.fullmatch(r"[\w-]+", user_id):
            raise ValueError("User ID must contain only letters, digits, underscores or hyphens")
        root = Path(self.root_dir).resolve()
        path = root / user_id / "User.md"
        if not path.resolve().is_relative_to(root):
            raise ValueError("Profile path escapes root_dir")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        """Read managed fields, also accepting ordinary first-person notes."""
        text = self.read_text(user_id)
        facts = extract_profile_updates(text)
        for line in text.splitlines():
            key, separator, value = line.removeprefix("- ").partition(": ")
            if separator and key in PROFILE_FIELDS and value.strip():
                facts[key] = value.strip()
        return facts

    def update_facts(self, user_id: str, updates: dict[str, str]) -> None:
        """Replace managed fields while preserving unrelated Markdown notes."""
        if not updates:
            return
        text = self.read_text(user_id)
        facts = self.facts(user_id)
        facts.update(updates)
        notes = [line for line in text.splitlines()
                 if line.removeprefix("- ").partition(": ")[0] not in PROFILE_FIELDS]
        fields = [f"- {key}: {facts[key]}" for key in PROFILE_FIELDS if key in facts]
        self.write_text(user_id, "\n".join(notes + fields) + "\n")


# Explicit first-person assertions only. Matching each clause separately lets a
# later correction supersede an earlier statement without retaining the old value.
_SUBJECT = r"(?:mình|tôi|tớ|em)"
_FACT_PATTERNS = {
    "name": rf"{_SUBJECT}\s+(?:tên(?:\s+là)?|là tên)\s+(.+)",
    "location": rf"{_SUBJECT}\s+(?:(?:hiện tại|hiện|giờ|bây giờ)\s+)?(?:đang\s+)?(?:chuyển\s+(?:sang|đến|về)\s+)?(?:sinh sống\s+ở|sống\s+(?:ở|tại)|ở)\s+(.+)",
    "profession": rf"(?:{_SUBJECT}\s+(?:(?:hiện tại|giờ)\s+)?(?:đang\s+)?làm(?:\s+nghề)?|nghề(?: nghiệp)?\s+của\s+{_SUBJECT}\s+(?:vẫn\s+)?là)\s+(.+)",
    "response_style": rf"{_SUBJECT}\s+(?:muốn|thích)\s+(?:bạn\s+)?(?:trả lời|giải thích)\s+(.+)",
    "interests": rf"{_SUBJECT}\s+(?:quan tâm(?:\s+đến)?|thích học|thích tìm hiểu)\s+(.+)",
    "favorite_drink": rf"{_SUBJECT}\s+(?:rất\s+)?(?:thích|mê)(?:\s+nhất)?\s+uống\s+(.+)",
    "favorite_food": rf"{_SUBJECT}\s+(?:rất\s+)?(?:thích|mê)(?:\s+nhất)?\s+ăn\s+(.+)",
    "pet": rf"{_SUBJECT}\s+(?:đang\s+)?nuôi\s+(.+)",
}


def extract_profile_updates(message: str) -> dict[str, str]:
    """Conservative Vietnamese assertion extraction; last assertion wins.

    This offline heuristic intentionally ignores unsupported/ambiguous wording.
    It is not a general natural-language fact detector.
    """
    facts: dict[str, str] = {}
    for sentence in split_sentences(message):
        if "?" in sentence or re.search(r"\b(?:phải không|đúng không|liệu|hay không)\b", sentence, re.I):
            continue
        for clause in re.split(r"[,;]|\b(?:nhưng|chứ|còn|và)\b", sentence, flags=re.I):
            if re.search(r"\b(?:không|chẳng|chưa|câu đùa|nói đùa|giả sử|nếu|đi họp|công tác)\b", clause, re.I):
                continue
            for key, pattern in _FACT_PATTERNS.items():
                match = re.search(r"(?<!\w)" + pattern, clause, re.I)
                if match:
                    value = normalize_text(match.group(1)).rstrip(".! ")
                    if value:
                        facts[key] = value
    return facts


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Keep latest stable facts and a bounded sample of non-factual context.

    Structured summary lines can be read back during repeated compaction, so
    earlier facts survive even when all subsequent messages are filler.
    """
    if max_items <= 0:
        return ""
    facts: dict[str, str] = {}
    notes: list[str] = []
    for message in messages:
        content = normalize_text(message["content"])
        if message["role"] == "summary":
            for line in message["content"].splitlines():
                key, separator, value = line.partition(": ")
                if separator and key in PROFILE_FIELDS:
                    facts[key] = value
            continue
        updates = extract_profile_updates(content) if message["role"] == "user" else {}
        facts.update(updates)
        if content and not updates:
            # Retain a short context cue, never the complete long message.
            note = content[:96]
            if note not in notes:
                notes.append(note)
    lines = [f"{key}: {value}" for key, value in facts.items()]
    # Stable fields take priority over filler; max_items bounds context cues.
    remaining = max(0, max_items - len(lines))
    if remaining:
        lines.extend(f"Ghi chú: {note}" for note in notes[-remaining:])
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Thread-local recent messages plus a repeatedly merged compact summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.threshold_tokens < 0 or self.keep_messages < 0:
            raise ValueError("Compaction threshold and keep_messages must be nonnegative")

    def append(self, thread_id: str, role: str, content: str) -> None:
        ctx = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})
        messages = ctx["messages"]
        messages.append({"role": role, "content": content})
        load = estimate_tokens(ctx["summary"]) + sum(estimate_tokens(m["content"]) for m in messages)
        old_count = len(messages) - self.keep_messages
        if load > self.threshold_tokens and old_count > 0:
            older = [{"role": "summary", "content": ctx["summary"]}] + messages[:old_count]
            ctx["summary"] = summarize_messages(older)
            ctx["messages"] = messages[old_count:]
            ctx["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        ctx = self.state.get(thread_id, {"messages": [], "summary": "", "compactions": 0})
        # A caller inspecting context should not be able to mutate manager state.
        return {"messages": [dict(m) for m in ctx["messages"]],
                "summary": ctx["summary"], "compactions": ctx["compactions"]}

    def compaction_count(self, thread_id: str) -> int:
        return self.state.get(thread_id, {}).get("compactions", 0)
