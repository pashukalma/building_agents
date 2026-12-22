"""Tests for framework.tools.mcp.provider."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from framework.errors import MCPWarning, MissingMCPServerParamsError
from framework.tools.mcp.provider import MCPToolProvider
from framework.tools.mcp.tool import MCPTool


class TestMCPToolProviderInit:
    def test_missing_both_params_raises(self) -> None:
        with pytest.raises(MissingMCPServerParamsError):
            MCPToolProvider(name="srv")

    def test_both_params_warns_and_prefers_stdio(self) -> None:
        stdio = MagicMock()
        with pytest.warns(MCPWarning, match="stdio_params"):
            provider = MCPToolProvider(
                name="srv",
                stdio_params=stdio,
                streamable_http_url="http://localhost:8000/mcp",
            )
        assert provider.stdio_params is stdio


class TestMCPToolProviderSessionAndTools:
    @pytest.mark.asyncio
    async def test_stdio_session_lifecycle_and_get_tools(self) -> None:
        mock_session = AsyncMock()
        mock_session.initialize = AsyncMock()
        mock_session.list_tools = AsyncMock(
            return_value=SimpleNamespace(
                tools=[
                    SimpleNamespace(
                        name="echo",
                        description="Echoes text",
                        inputSchema={
                            "type": "object",
                            "properties": {"msg": {"type": "string"}},
                        },
                        annotations=None,
                    ),
                ],
            ),
        )

        @asynccontextmanager
        async def _fake_stdio_client(params):
            yield MagicMock(), MagicMock()

        @asynccontextmanager
        async def _fake_client_session(read, write):
            yield mock_session

        provider = MCPToolProvider(name="demo", stdio_params=MagicMock())
        with (
            patch(
                "framework.tools.mcp.provider.stdio_client",
                side_effect=_fake_stdio_client,
            ),
            patch(
                "framework.tools.mcp.provider.ClientSession",
                side_effect=_fake_client_session,
            ),
        ):
            # Concurrent callers should share a single session creation task
            s1, s2 = await asyncio.gather(provider.session(), provider.session())
            assert s1 is mock_session
            assert s2 is mock_session
            mock_session.initialize.assert_awaited_once()

            tools = await provider.get_tools()
            assert len(tools) == 1
            assert isinstance(tools[0], MCPTool)
            assert tools[0].name == "mcp__demo__echo"
            assert tools[0].description == "Echoes text"

            await provider.close()
            assert provider._session is None
            assert provider._session_task is None
            assert not provider._session_ready.is_set()
            assert not provider._shutdown_event.is_set()

    @pytest.mark.asyncio
    async def test_streamable_http_session_passes_headers(self) -> None:
        mock_session = AsyncMock()
        mock_session.initialize = AsyncMock()
        captured_headers: dict[str, str] | None = None

        @asynccontextmanager
        async def _fake_async_client(headers=None, timeout=None, follow_redirects=True):
            nonlocal captured_headers
            captured_headers = headers
            yield MagicMock()

        @asynccontextmanager
        async def _fake_http_client(url, http_client=None):
            yield MagicMock(), MagicMock()

        @asynccontextmanager
        async def _fake_client_session(read, write):
            yield mock_session

        provider = MCPToolProvider(
            name="remote",
            streamable_http_url="http://localhost:9000/mcp",
            streamable_http_headers={"Authorization": "Bearer token"},
        )
        with (
            patch(
                "framework.tools.mcp.provider.httpx2.AsyncClient",
                side_effect=_fake_async_client,
            ),
            patch(
                "framework.tools.mcp.provider.streamable_http_client",
                side_effect=_fake_http_client,
            ),
            patch(
                "framework.tools.mcp.provider.ClientSession",
                side_effect=_fake_client_session,
            ),
        ):
            session = await provider.session()
            assert session is mock_session
            assert captured_headers == {"Authorization": "Bearer token"}
            await provider.close()

    @pytest.mark.asyncio
    async def test_session_failure_propagates_to_waiter(self) -> None:
        @asynccontextmanager
        async def _failing_stdio(params):
            raise RuntimeError("connect failed")
            yield  # pragma: no cover

        provider = MCPToolProvider(name="broken", stdio_params=MagicMock())
        with patch(
            "framework.tools.mcp.provider.stdio_client",
            side_effect=_failing_stdio,
        ):
            with pytest.raises(RuntimeError, match="connect failed"):
                await provider.session()