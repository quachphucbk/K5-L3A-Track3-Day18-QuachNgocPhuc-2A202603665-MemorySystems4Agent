from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Offline agent combining persistent profiles and compact thread history.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self._thread_owners: dict[str, str] = {}
        self._current_message: dict[str, str] = {}
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Run the offline core; a thread ID is owned by a single user."""
        self.profile_store.path_for(user_id)  # Validate before changing state.
        if thread_id in self._thread_owners and self._thread_owners[thread_id] != user_id:
            raise ValueError("Thread already belongs to another user")
        self._thread_owners[thread_id] = user_id
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Persist facts before building the context for this turn."""
        self.profile_store.update_facts(user_id, extract_profile_updates(message))
        self.compact_memory.append(thread_id, "user", message)
        self._current_message[thread_id] = message
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self._current_message.pop(thread_id, None)
        self.compact_memory.append(thread_id, "assistant", response)
        self.thread_tokens[thread_id] = self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        context = self.compact_memory.context(thread_id)
        total = estimate_tokens(self.profile_store.read_text(user_id))
        total += estimate_tokens(context["summary"])
        total += sum(estimate_tokens(item["content"]) for item in context["messages"])
        # keep_messages=0 may compact the current user input as well. It is still
        # supplied separately to response generation and must be counted once.
        if not context["messages"] and thread_id in self._current_message:
            total += estimate_tokens(self._current_message[thread_id])
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Use summary/recent context, with the persistent profile authoritative."""
        context = self.compact_memory.context(thread_id)
        facts: dict[str, str] = {}
        for line in context["summary"].splitlines():
            key, separator, value = line.partition(": ")
            if separator and key in PROFILE_FIELDS:
                facts[key] = value
        for item in context["messages"]:
            if item["role"] == "user":
                facts.update(extract_profile_updates(item["content"]))
        facts.update(self.profile_store.facts(user_id))
        query = normalize_text(message).casefold()
        recall = "?" in query or any(phrase in query for phrase in (
            "nhắc lại", "nhớ không", "ở đâu", "tên gì", "nghề gì", "là gì"))
        if not recall:
            return "Mình đã ghi nhận thông tin trong cuộc trò chuyện này."
        if not facts:
            return "Mình chưa có thông tin đó trong hồ sơ hoặc cuộc trò chuyện này."
        return "; ".join(f"{PROFILE_FIELDS[key]}: {value}" for key, value in facts.items())

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
