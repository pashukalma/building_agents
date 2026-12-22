"""MCP Tool Provider."""
import asyncio
import warnings
from typing import TYPE_CHECKING

import httpx2
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from framework.errors import (
    MCPWarning,
    MissingMCPServerParamsError,
)

if TYPE_CHECKING:
    from .tool import MCPTool

# The same timeouts mcp's own default HTTP client uses: short for ordinary
# requests, long reads so a server-sent-event stream can stay open.
HTTP_TIMEOUT = httpx2.Timeout(30.0, read=300.0)


class MCPToolProvider:
    """MCP Tool Provider class."""

    def __init__(
        self,
        name: str,
        stdio_params: StdioServerParameters | None = None,
        streamable_http_url: str | None = None,
        streamable_http_headers: dict[str, str] | None = None,
    ) -> None:
        """Initialize an MCPToolProvider."""
        if (stdio_params is None) and (streamable_http_url is None):
            msg = (
                "You must supply at least one of `stdio_params` or "
                "`streamable_http_url` to connect to an MCP server."
            )
            raise MissingMCPServerParamsError(msg)

        if stdio_params and streamable_http_url:
            msg = (
                "Both `stdio_params` and `streamable_http_url` were provided; "
                "`stdio_params` will be used and `streamable_http_url` ignored."
            )
            warnings.warn(msg, MCPWarning, stacklevel=2)

        self.name = name
        self.stdio_params = stdio_params
        self.streamable_http_url = streamable_http_url
        self.streamable_http_headers = streamable_http_headers
        # initialize session management attributes
        self._shutdown_event = asyncio.Event()
        self._session_ready = asyncio.Event()
        self._session_task: asyncio.Task | None = None
        self._session: ClientSession | None = None

    async def _create_session(self) -> None:
        """Create and maintain persistent session until shutdown signal."""
        if self.stdio_params:
            async with stdio_client(self.stdio_params) as (read, write):  # noqa: SIM117
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self._session = session
                    self._session_ready.set()

                    # Wait for shutdown signal
                    await self._shutdown_event.wait()
        else:
            # Headers go on the HTTP client, which this provider creates and
            # therefore closes; streamable_http_client only manages a client
            # it created itself.
            async with (  # noqa: SIM117
                httpx2.AsyncClient(
                    headers=self.streamable_http_headers,
                    timeout=HTTP_TIMEOUT,
                    follow_redirects=True,
                ) as http_client,
                streamable_http_client(
                    str(self.streamable_http_url),
                    http_client=http_client,
                ) as (read_stream, write_stream),
            ):
                async with ClientSession(
                    read_stream,
                    write_stream,
                ) as session:
                    await session.initialize()
                    self._session = session
                    self._session_ready.set()

                    # Wait for shutdown signal
                    await self._shutdown_event.wait()

    async def session(self) -> ClientSession:
        """Get the persistent session."""
        if not self._session_ready.is_set():
            # Reuse an in-flight creation task so that concurrent first-time
            # callers share one session instead of each starting their own.
            if self._session_task is None or self._session_task.done():
                self._session_task = asyncio.create_task(self._create_session())
            # Hold our own reference: a retry after a failed attempt can
            # replace self._session_task before this waiter resumes.
            session_task = self._session_task
            session_ready_task = asyncio.create_task(self._session_ready.wait())

            try:
                # Wait for the first of these two tasks to complete.
                # If session_ready_task completes first, then everything is good
                # and the session created successfully. Otherwise, the
                # session_ready event was never set, meaning an error occurred.
                done, _pending = await asyncio.wait(
                    [session_task, session_ready_task],
                    return_when=asyncio.FIRST_COMPLETED,
                )
            except asyncio.CancelledError:
                session_ready_task.cancel()
                raise

            if session_task in done:
                session_ready_task.cancel()  # clean-up session ready task
                session_task.result()  # re-raises the encountered error
        return self._session  # type: ignore[return-value]

    async def get_tools(self) -> list["MCPTool"]:
        """Fetch tools from the MCP server and create MCPTool instances."""
        from .tool import MCPTool  # noqa: PLC0415

        session = await self.session()
        response = await session.list_tools()

        return [
            MCPTool(
                provider=self,
                name=f"mcp__{self.name}__{tool.name}",
                desc=tool.description or "",
                params_json_schema=tool.inputSchema,
                additional_annotations=tool.annotations,
            )
            for tool in response.tools
        ]

    async def close(self) -> None:
        """Close the persistent session and clean up resources."""
        if self._session_task:
            self._shutdown_event.set()
            try:
                await self._session_task
            finally:
                self._session = None
                self._session_task = None
                self._shutdown_event.clear()
                self._session_ready.clear()