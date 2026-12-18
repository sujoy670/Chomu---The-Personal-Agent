"""Permission-gated tool execution coordinator."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Callable

from chomu.brain.mode_router import AgentMode
from chomu.config import ChomuConfig
from chomu.security import ActionRisk, PendingAction, PermissionGate, create_permission_gate
from chomu.tools.intent_parser import ToolIntent
from chomu.tools.system_tools import SystemTools


@dataclass(frozen=True)
class ToolExecutionResult:
    action_id: str
    risk: ActionRisk
    result: dict[str, Any]
    confirmation_message: str


def _format_completion_message(action_id: str, mode: AgentMode) -> str:
    if mode == AgentMode.CUSTOM_MODE:
        return f"Done baby… {action_id} হয়ে গেছে।"
    return f"Completed {action_id}."


class ToolRunner:
    """Binds allowlisted SystemTools strictly behind PermissionGate and fail-closed auth."""

    def __init__(
        self,
        gate: PermissionGate,
        tools: SystemTools,
        logger: logging.Logger | None = None,
    ) -> None:
        self.gate = gate
        self.tools = tools
        self._logger = logger

    def request(
        self,
        intent: ToolIntent,
        mode: AgentMode = AgentMode.NORMAL,
    ) -> PendingAction:
        """Validate intent and produce a single-use time-bounded confirmation prompt."""
        return self.gate.prepare(intent.action_id, intent.args, mode=mode)

    def confirm_and_run(
        self,
        pending: PendingAction,
        *,
        response_text: str,
        owner_voice_verified: bool,
        pin: str | None = None,
        mode: AgentMode = AgentMode.NORMAL,
    ) -> ToolExecutionResult:
        """Execute pending action ONLY after voice auth + explicit approval (+ PIN if sensitive)."""
        output = self.gate.authorize_and_execute(
            pending,
            response_text=response_text,
            owner_voice_verified=owner_voice_verified,
            pin=pin,
            executor=self.tools.execute,
            expected_action_id=pending.action_id,
        )
        return ToolExecutionResult(
            action_id=pending.action_id,
            risk=pending.risk,
            result=output,
            confirmation_message=_format_completion_message(pending.action_id, mode),
        )

    def run_interactive(
        self,
        intent: ToolIntent,
        *,
        owner_voice_verified: bool,
        prompt_confirmation: Callable[[PendingAction], str],
        prompt_pin: Callable[[PendingAction], str | None] | None = None,
        mode: AgentMode = AgentMode.NORMAL,
    ) -> ToolExecutionResult:
        """Interactive helper: prepare -> ask exact confirmation -> ask PIN if needed -> run."""
        pending = self.request(intent, mode=mode)
        response_text = prompt_confirmation(pending)
        pin: str | None = None
        if (
            self.gate.pin_enabled_for_sensitive
            and pending.risk in {ActionRisk.SENSITIVE, ActionRisk.DESTRUCTIVE}
            and prompt_pin is not None
        ):
            pin = prompt_pin(pending)
        return self.confirm_and_run(
            pending,
            response_text=response_text,
            owner_voice_verified=owner_voice_verified,
            pin=pin,
            mode=mode,
        )


def create_tool_runner(cfg: ChomuConfig, logger: logging.Logger | None = None) -> ToolRunner:
    """Create configured ToolRunner with PermissionGate and SystemTools."""
    gate = create_permission_gate(cfg, logger=logger)
    tools = SystemTools(cfg)
    return ToolRunner(gate=gate, tools=tools, logger=logger)
