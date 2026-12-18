"""Integration tests for HybridLLM (Ollama HTTP, cloud permission gate) and ChomuAgent."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import threading

import pytest

from chomu.brain import (
    AgentMode,
    ChomuAgent,
    CloudLLMBackend,
    HybridLLM,
    MemoryManager,
    ModeRouter,
    OllamaBackend,
)
from chomu.errors import CloudPermissionError, LLMUnavailableError


def _start_mock_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def test_ollama_backend_chat_and_unload_via_local_http() -> None:
    seen_payloads: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_payloads.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"message": {"content": "সব ঠিক আছে!"}}).encode("utf-8"))

        def log_message(self, *args) -> None:
            pass

    server, url = _start_mock_server(Handler)
    try:
        ollama = OllamaBackend(base_url=url, model="qwen2.5:1.5b-instruct-q4_K_M", cpu_threads=4, keep_alive_seconds=45)
        resp = ollama.chat([{"role": "user", "content": "hi"}])
        assert resp.text == "সব ঠিক আছে!"
        assert resp.backend == "ollama"
        assert seen_payloads[0]["keep_alive"] == "45s"
        assert seen_payloads[0]["options"]["num_thread"] == 4

        ollama.unload()
        assert seen_payloads[1]["keep_alive"] == 0
    finally:
        server.shutdown()
        server.server_close()


def test_hybrid_llm_never_switches_to_cloud_without_permission() -> None:
    bad_local = OllamaBackend(base_url="http://127.0.0.1:9", model="qwen2.5:1.5b-instruct-q4_K_M", timeout_seconds=1)
    cloud = CloudLLMBackend(api_url="http://127.0.0.1:9", model="gpt-4o-mini", api_key="sk-test")

    # local_only=True -> raises LLMUnavailableError directly
    strict_local = HybridLLM(local_backend=bad_local, cloud_backend=cloud, local_only=True)
    with pytest.raises(LLMUnavailableError):
        strict_local.chat([{"role": "user", "content": "hello"}])

    # local_only=False + fallback enabled, but no user permission -> raises CloudPermissionError
    hybrid = HybridLLM(
        local_backend=bad_local,
        cloud_backend=cloud,
        local_only=False,
        cloud_fallback_enabled=True,
        require_permission_for_cloud=True,
    )
    with pytest.raises(CloudPermissionError):
        hybrid.chat([{"role": "user", "content": "hello"}], cloud_permission_granted=False)


def test_agent_opt_in_memory_and_recalled_context(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    prompts_dir = tmp_path / "prompts"
    shutil.copytree(repo_root / "config" / "prompts", prompts_dir)

    seen_messages: list[list[dict[str, str]]] = []

    class FakeLLM(HybridLLM):
        def __init__(self) -> None:
            pass

        def chat(
            self,
            messages: list[dict[str, str]],
            cloud_permission_granted: bool = False,
            allow_sensitive_cloud: bool = False,
        ):
            seen_messages.append(messages)
            from chomu.brain import LLMResponse

            return LLMResponse(text="Got it!", backend="fake", model="test")

        def unload(self) -> None:
            pass

    memory = MemoryManager(db_path=tmp_path / "memory.sqlite3")
    agent = ChomuAgent(router=ModeRouter(prompts_dir=prompts_dir), memory=memory, llm=FakeLLM())

    # Normal turn does NOT write to SQLite
    r1 = agent.handle_turn("Hello Chomu")
    assert r1.memory_saved is None
    assert r1.mode == AgentMode.NORMAL
    assert memory.list_facts() == []

    # Explicit remember command saves and confirms briefly
    r2 = agent.handle_turn("Remember that my favorite IDE is Neovim")
    assert r2.memory_saved is not None
    assert "Neovim" in r2.text
    assert len(memory.list_facts()) == 1

    # Subsequent query injects recalled fact
    agent.handle_turn("What is my favorite IDE?")
    assert "Neovim" in seen_messages[-1][0]["content"]
