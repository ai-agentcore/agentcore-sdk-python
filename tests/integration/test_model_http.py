"""Exercise installed model providers over HTTP, including optional LiteLLM."""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agentcore import AgentCore
from agentcore.auth import AccessKeyCredential
from agentcore.controlplane import AgentCoreControlPlane
from agentcore.errors import InvocationError
from agentcore.model import AsyncModelClient
from agentcore.runtime.config import parse_agent_config


@pytest.fixture
def model_service():
    state = {"calls": [], "status": 200, "wait": False}
    started, release = threading.Event(), threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["calls"].append((self.path, self.headers, body))
            started.set()
            if state["wait"]:
                release.wait(5)
            if state["status"] != 200:
                response = {"error": {"message": "not allowed", "code": "Forbidden"}}
            elif self.path.endswith("/messages"):
                response = {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": body["model"],
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                }
            elif self.path.endswith("/embeddings"):
                response = {
                    "object": "list",
                    "model": "m",
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                }
            elif self.path.endswith("/responses"):
                response = {
                    "id": "resp_1",
                    "object": "response",
                    "created_at": 0,
                    "status": "completed",
                    "model": "m",
                    "output": [],
                }
            else:
                response = {
                    "id": "chat_1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "m",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "ok"},
                        }
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
            streaming = body.get("stream") and state["status"] == 200
            if streaming and self.path.endswith("/messages"):
                events = [
                    {
                        "type": "message_start",
                        "message": {
                            **response,
                            "content": [],
                            "stop_reason": None,
                            "usage": {"input_tokens": 1, "output_tokens": 0},
                        },
                    },
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    },
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "ok"},
                    },
                    {"type": "content_block_stop", "index": 0},
                    {
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": "end_turn",
                            "stop_sequence": None,
                        },
                        "usage": {"output_tokens": 1},
                    },
                    {"type": "message_stop"},
                ]
                payload = "".join(
                    f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
                ).encode()
            elif streaming:
                if self.path.endswith("/responses"):
                    event = {
                        "type": "response.output_text.delta",
                        "delta": "ok",
                        "item_id": "msg_1",
                        "output_index": 0,
                        "content_index": 0,
                        "sequence_number": 0,
                    }
                else:
                    event = {
                        "id": "chat_1",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "m",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": "ok"},
                                "finish_reason": None,
                            }
                        ],
                    }
                payload = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()
            else:
                payload = json.dumps(response).encode()
            self.send_response(state["status"])
            self.send_header(
                "Content-Type", "text/event-stream" if streaming else "application/json"
            )
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("x-request-id", "req-model-http")
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass  # The cancellation test closes the client before the server responds.

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.update(url=f"http://127.0.0.1:{server.server_port}", started=started, release=release)
    try:
        yield state
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join()


def model_client(service, mode, model_descriptor, agent_config_text):
    if mode == "direct":
        pytest.importorskip("litellm")
        return AsyncModelClient.direct(
            model="gpt-4.1",
            base_url=service["url"] + "/v1",
            api_key="gateway-secret",
            headers_provider=lambda: {"x-business": "test"},
        )
    config = parse_agent_config(
        agent_config_text.replace("https://gateway.example.com/v1", service["url"] + "/v1").encode()
    )
    return AsyncModelClient(config, model_descriptor)


@pytest.mark.parametrize("mode", ["managed", "direct"])
@pytest.mark.parametrize("operation", ["completion", "stream", "responses", "responses_stream"])
async def test_model_http_operations(
    mode, operation, model_service, model_descriptor, agent_config_text
):
    client = model_client(model_service, mode, model_descriptor, agent_config_text)
    try:
        if operation == "completion":
            result = await client.completion([{"role": "user", "content": "hello"}])
            assert result["choices"][0]["message"]["content"] == "ok"
        elif operation == "responses":
            result = await client.responses("hello")
            assert result["id"]
            assert result["status"] == "completed"
        elif operation == "stream":
            chunks = [item async for item in client.stream([{"role": "user", "content": "hello"}])]
            assert chunks[0]["choices"][0]["delta"]["content"] == "ok"
        else:
            events = [item async for item in client.responses_stream("hello")]
            assert any(event.get("delta") == "ok" for event in events)
    finally:
        await client.aclose()
    assert len(model_service["calls"]) == 1
    path, headers, body = model_service["calls"][0]
    route = "responses" if operation.startswith("responses") else "chat/completions"
    prefix = "/v1/" if mode == "direct" else "/model-connection/model-1/v1/"
    assert path == prefix + route
    assert headers["Authorization"] == "Bearer gateway-secret"
    assert body["model"] == ("gpt-4.1" if mode == "direct" else model_descriptor.model_name)
    if operation in {"stream", "responses_stream"}:
        assert body["stream"] is True
    if mode == "direct":
        assert headers["x-business"] == "test"


async def test_direct_embeddings_over_http(model_service, model_descriptor, agent_config_text):
    client = model_client(model_service, "direct", model_descriptor, agent_config_text)
    try:
        result = await client.embedding(["hello"])
        assert result["data"][0]["embedding"] == [0.1, 0.2]
    finally:
        await client.aclose()
    assert model_service["calls"][0][0] == "/v1/embeddings"


@pytest.mark.parametrize("mode", ["managed", "direct"])
async def test_model_http_error_is_not_retried(
    mode, model_service, model_descriptor, agent_config_text, caplog
):
    model_service["status"] = 403
    client = model_client(model_service, mode, model_descriptor, agent_config_text)
    try:
        with pytest.raises(InvocationError):
            await client.completion([])
    finally:
        await client.aclose()
    assert len(model_service["calls"]) == 1
    assert "403" in caplog.text
    assert "gateway-secret" not in caplog.text


async def test_managed_http_request_can_be_cancelled(
    model_service, model_descriptor, agent_config_text
):
    model_service["wait"] = True
    client = model_client(model_service, "managed", model_descriptor, agent_config_text)
    task = asyncio.create_task(client.completion([]))
    try:
        assert await asyncio.to_thread(model_service["started"].wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
    finally:
        model_service["release"].set()
        task.cancel()
        await client.aclose()
    assert len(model_service["calls"]) == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_managed_anthropic_over_http(
    stream, model_service, model_descriptor, agent_config_text
):
    descriptor = replace(model_descriptor, protocol="Anthropic", model_name="claude-sonnet")
    client = model_client(model_service, "managed", descriptor, agent_config_text)
    try:
        if stream:
            events = [event async for event in client.stream([{"role": "user", "content": "hi"}])]
            assert [event["type"] for event in events] == [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
            assert events[2]["delta"]["text"] == "ok"
        else:
            response = await client.completion([{"role": "user", "content": "hi"}])
            assert response["content"][0]["text"] == "ok"
    finally:
        await client.aclose()
    path, headers, body = model_service["calls"][0]
    assert path == "/model-connection/model-1/v1/messages"
    assert headers["Authorization"] == "Bearer gateway-secret"
    assert "x-api-key" not in headers
    assert body["model"] == "claude-sonnet"
    assert body["stream"] is stream
    assert body["max_tokens"] == model_descriptor.max_tokens


@pytest.mark.parametrize("mode", ["managed", "direct"])
def test_sync_public_model_apis_over_http(
    mode, model_service, model_descriptor, agent_config_path, monkeypatch
):
    if mode == "direct":
        pytest.importorskip("litellm")
    agent_config_path.write_text(
        agent_config_path.read_text().replace(
            "https://gateway.example.com/v1", model_service["url"] + "/v1"
        )
    )

    async def resolve_model(self, resource_name, model_name=None):
        return model_descriptor

    monkeypatch.setattr(AgentCoreControlPlane, "resolve_model", resolve_model)
    with AgentCore(
        agent_config_path, access_key_credential=AccessKeyCredential("ak", "sk")
    ) as core:
        client = (
            core.direct_model(
                model="gpt-4.1", base_url=model_service["url"] + "/v1", api_key="gateway-secret"
            )
            if mode == "direct"
            else core.model("test-model")
        )
        assert client.invoke([])["choices"][0]["message"]["content"] == "ok"
        assert list(client.stream([]))[0]["choices"][0]["delta"]["content"] == "ok"
        assert client.responses("hello")["status"] == "completed"
        assert any(event.get("delta") == "ok" for event in client.responses_stream("hello"))
    assert len(model_service["calls"]) == 4
    assert all(
        headers["Authorization"] == "Bearer gateway-secret"
        for _, headers, _ in model_service["calls"]
    )
