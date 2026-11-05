"""Verify MCP SDK lifespan releases its persistent native connection."""

import asyncio
import importlib.util
import json
import os
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import tempfile
import unittest
from pathlib import Path

from test_control_transport import Endpoint


@unittest.skipUnless(importlib.util.find_spec("mcp") is not None, "requires the recorded MCP SDK interpreter")
class MCPServerLifecycleTests(unittest.TestCase):
    def run_lifespan(self, fail=False):
        from mcp_server import create_server

        with tempfile.TemporaryDirectory() as directory:
            endpoint = Endpoint(lambda request: {"status": "success", "result": {"session": request["session"]}})
            try:
                path = Path(directory) / "connection.json"
                path.write_text(
                    json.dumps(
                        {
                            "session": "owned",
                            "host": endpoint.server_address[0],
                            "port": endpoint.server_address[1],
                            "stage": "/fixture.usdc",
                            "log_directory": directory,
                        }
                    )
                )
                server = create_server(path)

                async def run():
                    async with server.settings.lifespan(server):
                        await server.call_tool("observatory_state", {})
                        await server.call_tool("observatory_capabilities", {})
                        if fail:
                            raise RuntimeError("test lifespan interruption")

                if fail:
                    with self.assertRaisesRegex(RuntimeError, "lifespan interruption"):
                        asyncio.run(run())
                else:
                    asyncio.run(run())
                self.assertEqual(len(endpoint.accepted), 1)
                self.assertEqual(len(endpoint.requests), 2)
                self.assertTrue(endpoint.closed_event.wait(float(os.environ.get("OBS_TEST_CLIENT_STALL_S", 5.0))))
                self.assertEqual(len((Path(directory) / "connector.jsonl").read_text().splitlines()), 2)
            finally:
                endpoint.close()

    def test_normal_lifespan_closes_connection(self):
        self.run_lifespan()

    def test_failed_lifespan_closes_connection(self):
        self.run_lifespan(fail=True)


if __name__ == "__main__":
    unittest.main()
