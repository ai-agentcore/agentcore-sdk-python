"""Serve test tools using the installed MCP SDK's HTTP server."""

import pytest


@pytest.fixture
def mcp_app():
    mcp = pytest.importorskip("mcp")

    def build(tool, path="/mcp", *, sse=False):
        if hasattr(mcp, "Client"):
            from mcp.server import MCPServer

            server = MCPServer("test")
            server.tool()(tool)
            if sse:
                return server.sse_app()
            return server.streamable_http_app(streamable_http_path=path, json_response=True)

        from mcp.server.fastmcp import FastMCP

        server = FastMCP("test", streamable_http_path=path, json_response=True)
        server.tool()(tool)
        return server.sse_app() if sse else server.streamable_http_app()

    return build
