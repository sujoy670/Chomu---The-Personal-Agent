"""Chomu brain turn orchestrator combining dual-mode routing, memory, and hybrid LLM."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re

from chomu.brain.llm import HybridLLM, create_llm
from chomu.brain.memory import MemoryFact, MemoryManager, extract_explicit_save_request
from chomu.brain.mode_router import AgentMode, ModeRouter
from chomu.config import ChomuConfig

_LIST_MEMORY_RE = re.compile(r"(?i)^\s*(?:what\s+do\s+you\s+remember|list\s+memory|মনে\s+আছে\s+কি)\s*\??\s*$")


@dataclass(frozen=True)
class AgentReply:
    text: str
    mode: AgentMode
    tts_style: str
    backend: str
    model: str
    memory_saved: MemoryFact | None = None


class ChomuAgent:
    """Stateless-by-default agent core with opt-in memory and dual-mode personality."""

    def __init__(
        self,
        router: ModeRouter,
        memory: MemoryManager,
        llm: HybridLLM,
        logger: logging.Logger | None = None,
    ) -> None:
        self.router = router
        self.memory = memory
        self.llm = llm
        self._logger = logger

    def handle_turn(
        self,
        user_text: str,
        cloud_permission_granted: bool = False,
        allow_sensitive_cloud: bool = False,
    ) -> AgentReply:
        decision = self.router.route(user_text)
        if decision.switched and self._logger:
            self._logger.info("mode_switched", extra={"extra_data": {"mode": decision.mode.value}})

        fact_to_save = extract_explicit_save_request(user_text)
        if fact_to_save is not None:
            saved = self.memory.remember(fact_to_save, explicit_user_consent=True)
            if self._logger:
                self._logger.info("memory_saved", extra={"extra_data": {"fact_id": saved.id}})
            reply_text = f"Saved to memory: {saved.fact}"
            self.memory.add_turn("user", user_text)
            self.memory.add_turn("assistant", reply_text)
            return AgentReply(
                text=reply_text,
                mode=decision.mode,
                tts_style=decision.tts_style,
                backend="memory",
                model="sqlite",
                memory_saved=saved,
            )

        if _LIST_MEMORY_RE.match(user_text):
            facts = self.memory.list_facts()
            reply_text = (
                "Nothing is saved in long-term memory yet."
                if not facts
                else "Saved facts: " + "; ".join(f"[{f.id}] {f.fact}" for f in facts)
            )
            return AgentReply(
                text=reply_text,
                mode=decision.mode,
                tts_style=decision.tts_style,
                backend="memory",
                model="sqlite",
            )

        recalled = self.memory.recall(user_text)
        system_content = decision.system_prompt
        if recalled:
            facts_block = "\n".join(f"- {item.fact}" for item in recalled)
            system_content = f"{system_content}\n\nUser-saved facts:\n{facts_block}"

        messages = [{"role": "system", "content": system_content}]
        messages.extend(self.memory.get_recent_messages())
        messages.append({"role": "user", "content": user_text})

        response = self.llm.chat(
            messages,
            cloud_permission_granted=cloud_permission_granted,
            allow_sensitive_cloud=allow_sensitive_cloud,
        )
        self.memory.add_turn("user", user_text)
        self.memory.add_turn("assistant", response.text)

        return AgentReply(
            text=response.text,
            mode=decision.mode,
            tts_style=decision.tts_style,
            backend=response.backend,
            model=response.model,
        )

    def shutdown(self) -> None:
        self.memory.clear_short_term()
        self.llm.unload()


def create_agent(cfg: ChomuConfig, logger: logging.Logger | None = None) -> ChomuAgent:
    """Construct a configured ChomuAgent instance."""
    router = ModeRouter(prompts_dir=cfg.prompts_path)
    memory = MemoryManager(
        db_path=cfg.data_path / cfg.memory.db_filename,
        short_term_max_turns=cfg.memory.short_term_max_turns,
        max_recall_items=cfg.memory.max_recall_items,
    )
    llm = create_llm(cfg, logger=logger)
    return ChomuAgent(router=router, memory=memory, llm=llm, logger=logger)
