"""Exercise managed fixed headers through the official MCP HTTP transport."""

import asyncio
import socket
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import anyio
import httpx
import pytest
from packaging.version import Version

from agentcore.controlplane import MCPDescriptor
from agentcore.mcp import AsyncMCPClient
from agentcore.runtime.config import load_agent_config
from agentcore.runtime.context import RequestContext, use_context


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["direct", "managed", "managed-without-wat"])
@pytest.mark.parametrize("cross_origin", [False, True])
async def test_mcp_redirects_preserve_compatibility_and_accessor_boundary(
    agent_config_path: Path,
    mcp_descriptor: MCPDescriptor,
    mcp_app,
    mode: str,
    cross_origin: bool,
) -> None:
    pytest.importorskip("mcp")
    uvicorn = pytest.importorskip("uvicorn")

    mcp_version = Version(version("mcp"))
    rejects_cross_origin = cross_origin and mcp_version >= Version("1.30.0")

    async def echo(value: str) -> str:
        return value

    app = mcp_app(echo, "/canonical/mcp")
    received: list[tuple[str, dict[str, str]]] = []

    async def redirect(scope, receive, send):  # type: ignore[no-untyped-def]
        if scope["type"] == "http":
            received.append(
                (scope["path"], {key.decode(): value.decode() for key, value in scope["headers"]})
            )
            if scope["path"] == "/mcp-servers/search-id":
                await send(
                    {
                        "type": "http.response.start",
                        "status": 307,
                        "headers": [(b"location", target.encode())],
                    }
                )
                await send({"type": "http.response.body", "body": b""})
                return
        await app(scope, receive, send)

    with socket.socket() as listener, socket.socket() as other_listener:
        listener.bind(("127.0.0.1", 0))
        other_listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        target_port = (other_listener if cross_origin else listener).getsockname()[1]
        target = f"http://127.0.0.1:{target_port}/canonical/mcp"
        server = uvicorn.Server(uvicorn.Config(redirect, log_config=None))
        serving = asyncio.create_task(server.serve(sockets=[listener, other_listener]))
        config = load_agent_config(agent_config_path)
        config = replace(
            config, spec=replace(config.spec, mcp=replace(config.spec.mcp, gateway_url=url))
        )
        client = (
            AsyncMCPClient.direct(
                url=f"{url}/mcp-servers/search-id",
                headers_provider=lambda: {"Authorization": "Bearer direct-secret"},
            )
            if mode == "direct"
            else AsyncMCPClient.platform(config, mcp_descriptor)
        )
        context = RequestContext(
            {} if mode == "managed-without-wat" else {"X-AgentCore-Accessor-WAT": "user-wat"}
        )
        try:

            async def wait_for_start() -> None:
                while not server.started:
                    if serving.done():
                        await serving
                        raise AssertionError("MCP server exited before startup")
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(wait_for_start(), 5)
            with use_context(context):
                if cross_origin and mcp_version.major == 2:
                    from mcp import MCPError

                    with pytest.raises(MCPError, match="Redirect.*not followed"):
                        await asyncio.wait_for(client.list_tools(), 5)
                elif rejects_cross_origin:
                    with pytest.raises(
                        httpx.HTTPStatusError, match="Redirect.*not followed"
                    ) as error:
                        await asyncio.wait_for(client.list_tools(), 5)
                    assert error.value.response.status_code == 307
                else:
                    tools = await asyncio.wait_for(client.list_tools(), 5)
                    assert [tool.name for tool in tools] == ["echo"]
                    for value in ("first", "second"):
                        result = await asyncio.wait_for(
                            client.call_tool("echo", {"value": value}, headers={"X-Call": value}), 5
                        )
                        assert result.content[0].text == value
        finally:
            try:
                await context.aclose()
                await client.aclose()
            finally:
                server.should_exit = True
                await asyncio.wait_for(serving, 5)

    original = [headers for path, headers in received if path == "/mcp-servers/search-id"]
    redirected = [headers for path, headers in received if path == "/canonical/mcp"]
    authorization = "Bearer direct-secret" if mode == "direct" else "Bearer gateway-secret"
    wat = "user-wat" if mode == "managed" else None
    assert original
    assert all(headers.get("authorization") == authorization for headers in original)
    assert all(headers.get("x-agentcore-accessor-wat") == wat for headers in original)
    if rejects_cross_origin:
        assert not redirected, "The transport must not contact the cross-origin destination"
        return
    assert redirected
    assert all(
        headers.get("authorization") == (None if cross_origin else authorization)
        for headers in redirected
    )
    assert all(
        headers.get("x-agentcore-accessor-wat") == (None if cross_origin else wat)
        for headers in redirected
    )
    sessions = {headers["mcp-session-id"] for headers in redirected if "mcp-session-id" in headers}
    assert len(sessions) == 1
    assert sorted(headers["x-call"] for headers in redirected if "x-call" in headers) == [
        "first",
        "second",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_credential", [False, True])
async def test_managed_mcp_headers_over_http(
    agent_config_path: Path,
    mcp_descriptor: MCPDescriptor,
    mcp_app,
    use_credential: bool,
) -> None:
    pytest.importorskip("mcp")
    uvicorn = pytest.importorskip("uvicorn")
    import mcp

    McpError = mcp.MCPError if hasattr(mcp, "Client") else mcp.McpError

    async def echo(value: str) -> str:
        return value

    app = mcp_app(echo, "/mcp-servers/search-id")
    received: list[dict[str, str]] = []
    reject_sessions = False

    async def capture(scope, receive, send):  # type: ignore[no-untyped-def]
        if scope["type"] == "http":
            headers = {name.decode(): value.decode() for name, value in scope["headers"]}
            received.append(headers)
            if reject_sessions and "mcp-session-id" in headers:
                await send({"type": "http.response.start", "status": 404, "headers": []})
                await send({"type": "http.response.body", "body": b"session missing"})
                return
        await app(scope, receive, send)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(capture, log_config=None))
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        config = load_agent_config(agent_config_path)
        config = replace(
            config,
            spec=replace(config.spec, mcp=replace(config.spec.mcp, gateway_url=url)),
        )
        fetches = {"a": 0, "b": 0}

        def provider(key):
            async def get():
                fetches[key] += 1
                return {"X-API-Key": key}

            return get

        clients = [
            AsyncMCPClient.platform(
                config,
                mcp_descriptor,
                headers=None if use_credential or key is None else {"X-API-Key": key},
                credential_headers_provider=provider(key) if use_credential and key else None,
            )
            for key in ("a", "b", None)
        ]
        try:

            async def wait_for_start() -> None:
                while not server.started:
                    if serving.done():
                        await serving
                        raise AssertionError("MCP server exited before startup")
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(wait_for_start(), 5)
            await asyncio.gather(*(client.list_tools() for client in clients))
            results = await asyncio.gather(
                *(
                    client.call_tool("echo", {"value": str(index)})
                    for index, client in enumerate(clients)
                )
            )
            assert [result.content[0].text for result in results] == ["0", "1", "2"]
            assert {headers.get("x-api-key") for headers in received} == {"a", "b", None}
            sessions: dict[str, set[str | None]] = {}
            for headers in received:
                assert headers["authorization"] == "Bearer gateway-secret"
                if session_id := headers.get("mcp-session-id"):
                    sessions.setdefault(session_id, set()).add(headers.get("x-api-key"))
            assert len(sessions) == 3
            assert all(len(values) == 1 for values in sessions.values())
            if use_credential:
                assert fetches["a"] > 1 and fetches["b"] > 1
                before = dict(fetches)
                reject_sessions = True
                with pytest.raises(McpError, match="Session terminated"):
                    await clients[0].call_tool("echo", {"value": "lost-session"})
                reject_sessions = False
                await clients[0].call_tool("echo", {"value": "reconnected"})
                assert fetches["a"] > before["a"] and fetches["b"] == before["b"]
            start = len(received)

            async def call_as(wat: str) -> None:
                context = RequestContext({"X-AgentCore-Accessor-WAT": wat})
                try:
                    with use_context(context):
                        await clients[2].list_tools()
                        results = await asyncio.gather(
                            *(
                                clients[2].call_tool(
                                    "echo", {"value": value}, headers={"X-Call": value}
                                )
                                for value in ("first", "second")
                            )
                        )
                        assert [result.content[0].text for result in results] == ["first", "second"]
                        await clients[2].call_tool("echo", {"value": "no-header"})
                        with pytest.raises(Exception, match="protected"):
                            await clients[2].call_tool(
                                "echo", {}, headers={"X-AgentCore-Accessor-WAT": "forged"}
                            )
                finally:
                    await context.aclose()

            await asyncio.gather(call_as("wat-a"), call_as("wat-b"))
            scoped = received[start:]
            assert {headers.get("x-agentcore-accessor-wat") for headers in scoped} == {
                "wat-a",
                "wat-b",
            }
            assert all(headers["authorization"] == "Bearer gateway-secret" for headers in scoped)
            identity_by_session: dict[str, set[str]] = {}
            for headers in scoped:
                if session_id := headers.get("mcp-session-id"):
                    identity_by_session.setdefault(session_id, set()).add(
                        headers["x-agentcore-accessor-wat"]
                    )
            assert len(identity_by_session) == 2
            assert all(len(values) == 1 for values in identity_by_session.values())
            for wat in ("wat-a", "wat-b"):
                wire = [
                    headers for headers in scoped if headers.get("x-agentcore-accessor-wat") == wat
                ]
                assert (
                    len(
                        {
                            headers["mcp-session-id"]
                            for headers in wire
                            if "mcp-session-id" in headers
                        }
                    )
                    == 1
                )
                assert sorted(headers["x-call"] for headers in wire if "x-call" in headers) == [
                    "first",
                    "second",
                ]
                assert "x-call" not in wire[-1], (
                    "Per-call headers must not leak into later calls or DELETE"
                )
            await clients[2].call_tool("echo", {"value": "no-user"})
            assert "x-agentcore-accessor-wat" not in received[-1]
        finally:
            await asyncio.gather(*(client.aclose() for client in clients))
            server.should_exit = True
            await asyncio.wait_for(serving, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["DIRECT_PROXY", "CODE_PACKAGE"])
async def test_managed_modern_mcp_without_legacy_handshake(
    agent_config_path: Path,
    source: str,
) -> None:
    pytest.importorskip("mcp")
    uvicorn = pytest.importorskip("uvicorn")
    pytest.importorskip("fastapi")
    import mcp
    from fastapi import FastAPI, Request

    from agentcore import AsyncAgentCore
    from agentcore.auth import AccessKeyCredential
    from agentcore.errors import ConfigError

    app = FastAPI()
    received = []

    @app.get("/workspaces/workspace-a/mcp-servers")
    async def list_mcps():
        item = {
            "mcpServerId": "search-id",
            "name": "search",
            "type": source,
            "protocol": "StreamableHTTP",
            "backendMcpProtocol": "modern",
            "originProtocolVersion": "2025-03-26",
        }
        if source == "CODE_PACKAGE":
            item["backendMcpProtocol"] = "legacy"
            item["originProbe"] = {
                "lastResult": {
                    "status": "SUCCESS",
                    "actualConfiguration": {"backendMcpProtocol": "modern"},
                }
            }
        return {"items": [item]}

    @app.post("/mcp-servers/search-id")
    async def gateway(request: Request):
        body = await request.json()
        method = body["method"]
        params = body["params"]
        received.append((method, params, request.headers))
        response = {"jsonrpc": "2.0", "id": body["id"]}
        if method == "tools/list":
            name = "second" if params.get("cursor") else "echo"
            schema = {
                "type": "object",
                "properties": {"value": {"type": "string", "x-mcp-header": "City"}},
            }
            result = {
                "tools": [{"name": name, "inputSchema": schema}],
                "resultType": "complete",
                "ttlMs": 0,
                "cacheScope": "private",
            }
            if name == "echo":
                result["nextCursor"] = "page2"
        elif method == "tools/call" and params["name"] == "echo":
            if "mcp-param-city" not in request.headers:
                return {**response, "error": {"code": -32020, "message": "header mismatch"}}
            result = {
                "content": [{"type": "text", "text": params["arguments"]["value"]}],
                "resultType": "complete",
            }
        else:
            return {**response, "error": {"code": -32601, "message": "unsupported"}}
        return {**response, "result": result}

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_config=None))
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            path = anyio.Path(agent_config_path)
            await path.write_text(
                (await path.read_text()).replace("https://gateway.example.com/mcp", url)
            )
            with anyio.fail_after(5):
                while not server.started:
                    if serving.done():
                        await serving
                        pytest.fail("server did not start")
                    await asyncio.sleep(0.01)
            async with AsyncAgentCore(
                config_path=agent_config_path,
                control_plane_endpoint=url,
                access_key_credential=AccessKeyCredential("test-key", "test-secret"),
            ) as core:
                client = await core.mcp("search")
                assert client.descriptor.backend_mcp_protocol == "modern"
                assert client.descriptor.origin_protocol_version == "2025-03-26"
                if not hasattr(mcp, "Client"):
                    with pytest.raises(ConfigError, match="mcp>=2.3"):
                        await client.list_tools()
                    with pytest.raises(ConfigError, match="mcp>=2.3"):
                        await client.call_tool("echo", {"value": "test"})
                    assert not received
                    return
                tools = await client.list_tools()
                assert [tool.name for tool in tools] == ["echo", "second"]
                assert tools[0].parameters["properties"]["value"]["x-mcp-header"] == "City"
                result = await client.call_tool("echo", {"value": "listed"})
                assert result.content[0].text == "listed"
                context = RequestContext({"X-AgentCore-Accessor-WAT": "wat"})
                try:
                    with use_context(context):
                        result = await client.call_tool(
                            "echo", {"value": "ok"}, headers={"X-Call": "one"}
                        )
                        assert result.content[0].text == "ok"
                finally:
                    await context.aclose()
                with pytest.raises(mcp.MCPError, match="unsupported"):
                    await client.call_tool("missing", {})
        finally:
            server.should_exit = True
            await asyncio.wait_for(serving, 5)

    calls = [headers for method, _, headers in received if method == "tools/call"]
    assert [h.get("mcp-param-city") for h in calls] == ["listed", None, "ok", None]
    for method, params, headers in received:
        assert method in {"tools/list", "tools/call"}
        assert headers["authorization"] == "Bearer gateway-secret"
        assert headers["mcp-method"] == method
        assert headers.get("mcp-name") == params.get("name")
        assert headers["mcp-protocol-version"] == "2026-07-28"
        assert params["_meta"]["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
        assert "io.modelcontextprotocol/clientCapabilities" in params["_meta"]
        if method == "tools/call":
            scoped = params["arguments"].get("value") == "ok"
            assert headers.get("x-call") == ("one" if scoped else None)
            assert headers.get("x-agentcore-accessor-wat") == ("wat" if scoped else None)


@pytest.mark.asyncio
async def test_direct_sse_keeps_call_headers_scoped(mcp_app) -> None:
    pytest.importorskip("mcp")
    uvicorn = pytest.importorskip("uvicorn")

    def echo(value: str) -> str:
        return value

    app = mcp_app(echo, sse=True)
    received = []

    async def capture(scope, receive, send):
        if scope["type"] == "http":
            received.append(dict(scope["headers"]))
        await app(scope, receive, send)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/sse"
        server = uvicorn.Server(uvicorn.Config(capture, log_config=None))
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            with anyio.fail_after(5):
                while not server.started:
                    if serving.done():
                        await serving
                        raise AssertionError("MCP server exited before startup")
                    await asyncio.sleep(0.01)
                async with AsyncMCPClient.direct(
                    url=url, transport="sse", headers_provider=lambda: {"X-App": "demo"}
                ) as client:
                    tools = await client.list_tools(headers={"X-Call": "list"})
                    assert [tool.name for tool in tools] == ["echo"]
                    result = await client.call_tool("echo", {"value": "ok"})
                    assert result.content[0].text == "ok"
        finally:
            server.should_exit = True
            await asyncio.wait_for(serving, 5)

    assert all(h.get(b"x-app") == b"demo" for h in received)
    assert [h[b"x-call"] for h in received if b"x-call" in h] == [b"list"]
    assert b"x-call" not in received[-1]
