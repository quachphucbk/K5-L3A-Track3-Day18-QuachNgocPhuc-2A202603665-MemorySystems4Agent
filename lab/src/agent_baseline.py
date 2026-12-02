from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from vi_text import normalize_text
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Deterministic offline agent with thread-local history.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self._thread_owners: dict[str, str] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Reply using only this thread; thread IDs belong to one user.

        Reusing another user's thread is rejected rather than leaking history.
        The required core always uses deterministic offline responses.
        """
        if thread_id in self._thread_owners and self._thread_owners[thread_id] != user_id:
            raise ValueError("Thread already belongs to another user")
        self._thread_owners[thread_id] = user_id
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Count full history at each turn, without any persistent storage."""
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = sum(estimate_tokens(item["content"]) for item in session.messages)

        # Reconstruct facts solely from user statements in this thread. Assistant
        # output must not become evidence, and later corrections replace old facts.
        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                facts.update(extract_profile_updates(item["content"]))
        question = normalize_text(message).casefold()
        is_question = "?" in question or any(word in question for word in (
            "ở đâu", "tên gì", "nghề gì", "là gì", "nhớ không", "phải không"))
        if is_question:
            keywords = {
                "name": ("tên",),
                "location": ("ở đâu", "nơi", "sống", "đang ở"),
                "profession": ("nghề", "công việc", "làm gì"),
                "response_style": ("trả lời", "phong cách", "style"),
                "interests": ("quan tâm", "kỹ thuật", "tìm hiểu"),
                "favorite_drink": ("uống",),
                "favorite_food": ("ăn",),
                "pet": ("thú cưng", "nuôi",),
            }
            requested = [key for key, words in keywords.items() if any(word in question for word in words)]
            selected = requested or list(facts)
            parts = [f"{PROFILE_FIELDS[key]}: {facts[key]}" for key in selected if key in facts]
            response = "; ".join(parts) if parts else "Mình chưa có thông tin đó trong cuộc trò chuyện này."
        else:
            response = "Mình đã ghi nhận thông tin trong cuộc trò chuyện này."

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
