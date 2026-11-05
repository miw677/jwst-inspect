"""Expose a pinned native session through MCP with explicit verified reconnection."""

import argparse
import json
from contextlib import asynccontextmanager
from pathlib import Path

from control import SessionClient, response_failed
from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent


def tool_result(callback):
    try:
        response = callback()
    except Exception as exc:
        response = {"status": "error", "error_type": type(exc).__name__, "message": str(exc)}
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(response))], structuredContent=response, isError=response_failed(response))


def create_server(connection):
    client = SessionClient(connection)

    @asynccontextmanager
    async def lifespan(server):
        try:
            yield {}
        finally:
            client.close()

    server = FastMCP("Digital Twin Solar System Observatory", lifespan=lifespan)

    @server.tool()
    def observatory_state() -> CallToolResult:
        """Read the pinned native scene, physical epoch, focus and solver state."""
        return tool_result(lambda: client.command("observatory.state"))

    @server.tool()
    def observatory_capabilities() -> CallToolResult:
        """Discover commands, controls, targets, reference frames and camera presets."""
        return tool_result(lambda: client.command("observatory.capabilities"))

    @server.tool()
    def observatory_action(action: str, arguments: dict) -> CallToolResult:
        """Invoke an instrumented director action and retain structured failure evidence."""

        def invoke():
            if "action" in arguments or "source" in arguments:
                raise ValueError("arguments cannot replace the action identifier or its MCP source")
            return client.action(action, arguments)

        return tool_result(invoke)

    @server.tool()
    def observatory_command(command: str, parameters: dict) -> CallToolResult:
        """Execute a pinned native command; observatory.alerts pages the actual Isaac console."""
        return tool_result(lambda: client.command(command, parameters))

    @server.tool()
    def observatory_connection() -> CallToolResult:
        """Read the bound and configured session identities without retargeting any command."""
        return tool_result(client.binding)

    @server.tool()
    def observatory_reconnect(expected_session: str, expected_pid: int, expected_stage: str, expected_host: str, expected_port: int) -> CallToolResult:
        """Explicitly bind the selected live process only after stage and endpoint identity verification."""
        return tool_result(lambda: client.reconnect(expected_session, expected_pid, expected_stage, expected_host, expected_port))

    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--connection", required=True, type=Path)
    args = parser.parse_args()
    create_server(args.connection).run()
