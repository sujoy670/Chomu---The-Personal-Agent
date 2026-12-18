"""Dual-mode personality router loading prompts from local YAML files."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import re

import yaml

from chomu.errors import ConfigError


class AgentMode(str, Enum):
    NORMAL = "normal"
    CUSTOM_MODE = "custom_mode"


@dataclass(frozen=True)
class ModeDecision:
    mode: AgentMode
    tts_style: str
    system_prompt: str
    switched: bool


_FORCE_NORMAL_RE = re.compile(r"(?i)\b(normal\s*mode|be\s+normal|নরমাল\s*মোড|স্বাভাবিক)\b")
_FORCE_CUSTOM_RE = re.compile(r"(?i)\b(custom\s*mode|intimate\s*mode|flirt\s*mode)\b")
_DEFAULT_INTIMATE_CUES = frozenset(
    {"babe", "baby", "darling", "sweetheart", "kiss", "cuddle", "intimate", "বেবি", "জানু", "সোহাগ"}
)
_TASK_OR_CASUAL_RE = re.compile(
    r"(?i)\b(open|run|file|folder|install|status|check|terminal|code|bug|weather|time|remind|save|खोलो|চালু|ফাইল|সময়|কাজ)\b"
)


def _load_prompt_yaml(path: Path) -> tuple[str, set[str]]:
    if not path.exists():
        raise ConfigError(f"Prompt file missing: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or not str(data.get("system_prompt", "")).strip():
        raise ConfigError(f"Prompt file must define non-empty 'system_prompt': {path}")
    triggers = {str(item).strip().lower() for item in data.get("triggers", []) if str(item).strip()}
    return str(data["system_prompt"]).strip(), triggers


class ModeRouter:
    """Detects conversational tone and switches smoothly between Normal and Mode 2."""

    def __init__(self, prompts_dir: Path) -> None:
        self._normal_prompt, _ = _load_prompt_yaml(prompts_dir / "normal.yaml")
        self._custom_prompt, custom_triggers = _load_prompt_yaml(prompts_dir / "custom_mode.yaml")
        self._mode2_cues = _DEFAULT_INTIMATE_CUES | custom_triggers
        self._current_mode = AgentMode.NORMAL

    @property
    def current_mode(self) -> AgentMode:
        return self._current_mode

    def reset(self) -> None:
        self._current_mode = AgentMode.NORMAL

    def route(self, user_text: str) -> ModeDecision:
        """Select mode with hysteresis and smooth return to normal on casual/task talk."""
        previous = self._current_mode
        lower = user_text.lower()
        tokens = set(re.findall(r"[\w\u0980-\u09FF]+", lower))

        if _FORCE_NORMAL_RE.search(user_text):
            target = AgentMode.NORMAL
        elif _FORCE_CUSTOM_RE.search(user_text) or bool(tokens & self._mode2_cues) or any(
            cue in lower for cue in self._mode2_cues if " " in cue
        ):
            target = AgentMode.CUSTOM_MODE
        elif _TASK_OR_CASUAL_RE.search(user_text):
            target = AgentMode.NORMAL
        else:
            # Smoothly return to normal if a casual turn has no Mode 2 cues.
            target = AgentMode.NORMAL

        self._current_mode = target
        if target == AgentMode.CUSTOM_MODE:
            return ModeDecision(
                mode=target,
                tts_style="soft",
                system_prompt=self._custom_prompt,
                switched=target != previous,
            )
        return ModeDecision(
            mode=target,
            tts_style="normal",
            system_prompt=self._normal_prompt,
            switched=target != previous,
        )
