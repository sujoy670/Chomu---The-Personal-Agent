"""Hybrid LLM client: local-first Ollama with strict permission-gated cloud fallback."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import logging
import urllib.error
import urllib.request

from chomu.config import ChomuConfig
from chomu.errors import CloudPermissionError, LLMUnavailableError
from chomu.telemetry import redact_text

_PII_RE = (
    r"(?i)([a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}|\+?\d[\d\-\s]{8,}\d)"
)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    backend: str
    model: str


class LLMBackend(ABC):
    """Abstract chat completion backend."""

    @abstractmethod
    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        """Send chat messages and return assistant text."""

    def unload(self) -> None:
        """Release model weights from RAM when supported."""


def _post_json(
    url: str,
    payload: dict,
    timeout: int,
    headers: dict[str, str] | None = None,
) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class OllamaBackend(LLMBackend):
    """Local Ollama client with lazy loading and idle keep_alive unloading."""

    def __init__(
        self,
        base_url: str,
        model: str,
        cpu_threads: int = 4,
        keep_alive_seconds: int = 60,
        timeout_seconds: int = 30,
        logger: logging.Logger | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.cpu_threads = cpu_threads
        self.keep_alive_seconds = keep_alive_seconds
        self.timeout_seconds = timeout_seconds
        self._logger = logger

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": f"{self.keep_alive_seconds}s",
            "options": {"num_thread": self.cpu_threads},
        }
        try:
            data = _post_json(f"{self.base_url}/api/chat", payload, timeout=self.timeout_seconds)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code == 404 or "not found" in detail.lower():
                raise LLMUnavailableError(
                    f"Local Ollama model '{self.model}' not found. Run: ollama pull {self.model}"
                ) from exc
            raise LLMUnavailableError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise LLMUnavailableError(
                f"Local Ollama is unavailable at {self.base_url}: {exc}"
            ) from exc

        text = str(data.get("message", {}).get("content", "")).strip()
        if not text:
            raise LLMUnavailableError("Ollama returned an empty response.")
        if self._logger:
            self._logger.info("llm_response", extra={"extra_data": {"backend": "ollama", "model": self.model}})
        return LLMResponse(text=text, backend="ollama", model=self.model)

    def unload(self) -> None:
        """Ask Ollama to immediately evict the model from RAM."""
        try:
            _post_json(
                f"{self.base_url}/api/chat",
                {"model": self.model, "messages": [], "keep_alive": 0, "stream": False},
                timeout=3,
            )
            if self._logger:
                self._logger.info("llm_unloaded", extra={"extra_data": {"model": self.model}})
        except Exception:
            # Non-fatal if Ollama is already stopped.
            pass


class CloudLLMBackend(LLMBackend):
    """OpenAI-compatible optional cloud fallback (minimal text, permission-gated)."""

    def __init__(
        self,
        api_url: str,
        model: str,
        api_key: str | None,
        timeout_seconds: int = 30,
        logger: logging.Logger | None = None,
    ) -> None:
        self.api_url = api_url
        self.model = model
        self._api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._logger = logger

    def chat(
        self,
        messages: list[dict[str, str]],
        allow_sensitive_cloud: bool = False,
    ) -> LLMResponse:
        if not self._api_key:
            raise CloudPermissionError("Cloud API key environment variable is not set.")
        import re

        for msg in messages:
            content = str(msg.get("content", ""))
            if "[REDACTED]" in redact_text(content):
                raise CloudPermissionError(
                    "Refusing to send message containing secrets, tokens, or PINs to Cloud LLM."
                )
            if not allow_sensitive_cloud and re.search(_PII_RE, content):
                raise CloudPermissionError(
                    "Message may contain personal contact info; explicit permission required for Cloud LLM."
                )
        payload = {"model": self.model, "messages": messages}
        try:
            data = _post_json(
                self.api_url,
                payload,
                timeout=self.timeout_seconds,
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise LLMUnavailableError(f"Cloud LLM request failed: {exc}") from exc

        choices = data.get("choices") or []
        text = str(choices[0].get("message", {}).get("content", "")).strip() if choices else ""
        if not text:
            raise LLMUnavailableError("Cloud LLM returned an empty response.")
        if self._logger:
            self._logger.info("llm_response", extra={"extra_data": {"backend": "cloud", "model": self.model}})
        return LLMResponse(text=text, backend="cloud", model=self.model)


class HybridLLM:
    """Local-first coordinator that never switches to cloud without explicit user permission."""

    def __init__(
        self,
        local_backend: LLMBackend,
        cloud_backend: LLMBackend | None = None,
        local_only: bool = True,
        cloud_fallback_enabled: bool = False,
        require_permission_for_cloud: bool = True,
        logger: logging.Logger | None = None,
    ) -> None:
        self.local_backend = local_backend
        self.cloud_backend = cloud_backend
        self.local_only = local_only
        self.cloud_fallback_enabled = cloud_fallback_enabled
        self.require_permission_for_cloud = require_permission_for_cloud
        self._logger = logger

    def chat(
        self,
        messages: list[dict[str, str]],
        cloud_permission_granted: bool = False,
        allow_sensitive_cloud: bool = False,
    ) -> LLMResponse:
        try:
            return self.local_backend.chat(messages)
        except LLMUnavailableError as local_err:
            if self.local_only or not self.cloud_fallback_enabled or self.cloud_backend is None:
                raise local_err
            if self.require_permission_for_cloud and not cloud_permission_granted:
                raise CloudPermissionError(
                    f"{local_err} Cloud fallback is available but requires explicit user permission."
                ) from local_err
            if self._logger:
                self._logger.info("llm_cloud_fallback_approved")
            if isinstance(self.cloud_backend, CloudLLMBackend):
                return self.cloud_backend.chat(messages, allow_sensitive_cloud=allow_sensitive_cloud)
            return self.cloud_backend.chat(messages)

    def unload(self) -> None:
        self.local_backend.unload()


def create_llm(cfg: ChomuConfig, logger: logging.Logger | None = None) -> HybridLLM:
    """Build HybridLLM from validated configuration."""
    profile = cfg.current_profile
    local = OllamaBackend(
        base_url=cfg.llm.ollama_url,
        model=profile.llm_model,
        cpu_threads=profile.cpu_threads,
        keep_alive_seconds=profile.unload_idle_seconds,
        timeout_seconds=cfg.llm.request_timeout_seconds,
        logger=logger,
    )
    cloud = None
    if not cfg.llm.local_only and cfg.llm.cloud_fallback_enabled:
        cloud = CloudLLMBackend(
            api_url=cfg.llm.cloud_api_url,
            model=cfg.llm.cloud_model,
            api_key=cfg.get_cloud_api_key(),
            timeout_seconds=cfg.llm.request_timeout_seconds,
            logger=logger,
        )
    return HybridLLM(
        local_backend=local,
        cloud_backend=cloud,
        local_only=cfg.llm.local_only,
        cloud_fallback_enabled=cfg.llm.cloud_fallback_enabled,
        require_permission_for_cloud=cfg.llm.require_permission_for_cloud,
        logger=logger,
    )
