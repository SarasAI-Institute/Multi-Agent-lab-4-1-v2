"""
Lab 3.1 — solution/mcp_server.py
=================================
Reference implementation of the MCP server (MCP protocol 2026-07-28,
MCP Python SDK v2).

Exposes one tool (read_file) and one resource (project directory listing).
The read_file tool is the shared file layer of the Module 3 pipeline: the
Coder writes files with its own write_file function, and the QA agent reads
them back through this server, so QA never imports the Coder's code.

What changed in protocol 2026-07-28
-----------------------------------
* MCP is stateless: there is no initialize / notifications/initialized
  handshake and no session. Every request carries the protocol version and
  client capabilities in its `_meta`.
* The server answers `server/discover` (the SDK implements it for you from
  the name, version and the handlers you register).
* List and read results carry cache hints (`ttlMs`, `cacheScope`).
* Every result carries `resultType` ("complete" here).
"""

import asyncio
import pathlib

import mcp.server.stdio
import mcp.types as types
from mcp.server import Server
from mcp.server.caching import CacheHint
from mcp.shared.exceptions import MCPError

# ---------------------------------------------------------------------------
# Constants — do not change
# ---------------------------------------------------------------------------

import os as _os
_here = pathlib.Path(__file__).resolve().parent
_candidate = _here / "project_files"
if not _candidate.exists():
    _candidate = _here.parent / "project_files"
PROJECT_DIR = pathlib.Path(_os.environ.get("LAB31_PROJECT_DIR", str(_candidate)))

LISTING_URI = "file://project/listing"

READ_FILE_TOOL = types.Tool(
    name="read_file",
    description=(
        "Reads a file from the project_files/ directory. "
        "Path must be a relative filename with no traversal."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative filename inside project_files/, e.g. 'utils.py'",
            }
        },
        "required": ["path"],
    },
)

LISTING_RESOURCE = types.Resource(
    uri=LISTING_URI,
    name="Project Directory Listing",
    description="Lists all files in the project_files/ directory.",
    mime_type="text/plain",
)


# ---------------------------------------------------------------------------
# Request handlers — each takes (ctx, params) and returns a full result type
# ---------------------------------------------------------------------------

async def list_tools(ctx, params) -> types.ListToolsResult:
    # Always the same order: lets clients (and LLM prompt caches) reuse the list.
    return types.ListToolsResult(tools=[READ_FILE_TOOL])


async def call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
    if params.name == "read_file":
        path = (params.arguments or {}).get("path", "")
        return await _read_file(path)
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=f"ERROR: unknown tool '{params.name}'")],
        is_error=True,
    )


async def list_resources(ctx, params) -> types.ListResourcesResult:
    return types.ListResourcesResult(resources=[LISTING_RESOURCE])


async def read_resource(ctx, params: types.ReadResourceRequestParams) -> types.ReadResourceResult:
    if str(params.uri) == LISTING_URI:
        files = sorted(f.name for f in PROJECT_DIR.iterdir() if f.is_file())
        return types.ReadResourceResult(
            contents=[types.TextResourceContents(uri=LISTING_URI, mime_type="text/plain", text="\n".join(files))]
        )
    # 2026-07-28: "resource not found" is JSON-RPC Invalid Params (-32602).
    raise MCPError(types.INVALID_PARAMS, f"Unknown resource URI: {params.uri}")


# ---------------------------------------------------------------------------
# Server instance
# ---------------------------------------------------------------------------

server = Server(
    "lab3-mcp-server",
    version="1.0.0",
    on_list_tools=list_tools,
    on_call_tool=call_tool,
    on_list_resources=list_resources,
    on_read_resource=read_resource,
    cache_hints={
        "tools/list": CacheHint(ttl_ms=60_000),      # the tool list never changes
        "resources/list": CacheHint(ttl_ms=60_000),
        "resources/read": CacheHint(ttl_ms=0),       # the listing can change at any time
    },
)


# ---------------------------------------------------------------------------
# Private tool helper
# ---------------------------------------------------------------------------

def _error(text: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=True)


async def _read_file(path: str) -> types.CallToolResult:
    """Read a file from PROJECT_DIR with path traversal protection."""
    if ".." in path or path.startswith("/"):
        return _error(f"ERROR: path traversal denied — '{path}' is not allowed.")

    resolved = (PROJECT_DIR / path).resolve()

    try:
        resolved.relative_to(PROJECT_DIR.resolve())
    except ValueError:
        return _error(f"ERROR: path traversal denied — '{path}' resolves outside project_files/.")

    if not resolved.exists():
        return _error(f"ERROR: file not found — '{path}' does not exist in project_files/.")

    if not resolved.is_file():
        return _error(f"ERROR: '{path}' is not a file.")

    return types.CallToolResult(
        content=[types.TextContent(type="text", text=resolved.read_text(encoding="utf-8"))]
    )


# ---------------------------------------------------------------------------
# Entry point — serves 2026-07-28 clients (and older clients) over stdio
# ---------------------------------------------------------------------------

async def main() -> None:
    options = server.create_initialization_options()  # only used if an older client sends initialize
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, options)


if __name__ == "__main__":
    asyncio.run(main())
