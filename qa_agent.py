"""
Lab 3.2 — solution/qa_agent.py
================================
Reference implementation of the QA agent.
"""

import asyncio
import os
from dotenv import load_dotenv
load_dotenv()
import pathlib
import sys
from typing import Literal

from mcp import Client, StdioServerParameters
from openai import AsyncOpenAI
from pydantic import BaseModel, model_validator

# ---------------------------------------------------------------------------
# OpenRouter-routed OpenAI client — lazy-initialised to avoid import-time errors
# ---------------------------------------------------------------------------
_client: AsyncOpenAI | None = None
MODEL = "openai/gpt-6-luna"


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            api_key=os.environ.get("OPENROUTER_API_KEY", "test-key"),
            base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        )
    return _client

LAB31_SERVER = str(pathlib.Path(__file__).parent / "mcp_server.py")

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

class Issue(BaseModel):
    severity: Literal["High", "Medium", "Low"]
    location: str
    description: str


class IssueList(BaseModel):
    issues: list[Issue]
    approved: bool

    @model_validator(mode="after")
    def validate_approved(self) -> "IssueList":
        """approved must be False if any High-severity issue exists."""
        has_high = any(i.severity == "High" for i in self.issues)
        if has_high and self.approved:
            self.approved = False
        return self


# ---------------------------------------------------------------------------
# Review prompt
# ---------------------------------------------------------------------------

REVIEW_PROMPT = """\
You are a senior Python code reviewer. Review the code below carefully.

For every bug, style issue, or missing edge case you find, produce one Issue:
- severity:    "High" (logic error, wrong output, crash) |
               "Medium" (wrong behaviour on edge cases, incorrect algorithm) |
               "Low" (missing type annotations, style, docstring gaps)
- location:    the function name and a brief line description
- description: specific and actionable — what is wrong and why

Set approved=True only if there are ZERO High-severity issues.

Code to review:
```python
{code}
```
"""


# ---------------------------------------------------------------------------
# Implementation
# ---------------------------------------------------------------------------

async def _read_file_via_mcp(server_script_path: str, filename: str) -> str:
    """Read a file from the MCP server and return its contents."""
    params = StdioServerParameters(
        command=sys.executable,
        args=[server_script_path],
    )
    # MCP 2026-07-28: no handshake, no session. Client sends server/discover,
    # then stamps the protocol version into the _meta of every request.
    async with Client(params) as client:
        result = await client.call_tool("read_file", {"path": filename})
        return result.content[0].text


async def _review_code(code: str) -> IssueList:
    """Send code to the LLM for structured review."""
    response = await _get_client().chat.completions.parse(
        model=MODEL,
        messages=[{"role": "user", "content": REVIEW_PROMPT.format(code=code)}],
        response_format=IssueList,
    )
    return response.choices[0].message.parsed


async def run_qa_agent(
    server_script_path: str = LAB31_SERVER,
    filename: str = "word_counter.py",
) -> IssueList:
    """Run the QA agent: read file via MCP, review with LLM, return IssueList."""
    code = await _read_file_via_mcp(server_script_path, filename)
    return await _review_code(code)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def _main() -> None:
    print(f"QA Agent reviewing: word_counter.py\n")
    result = await run_qa_agent()

    print(f"Approved: {result.approved}")
    print(f"Issues found: {len(result.issues)}\n")
    for issue in result.issues:
        print(f"  [{issue.severity}] {issue.location}")
        print(f"    {issue.description}\n")


if __name__ == "__main__":
    asyncio.run(_main())


# ---------------------------------------------------------------------------
# A2A wrapper — used by main.py and the test suite
# Pre-built: do not modify.
# ---------------------------------------------------------------------------

async def run_qa_agent_a2a(broker: "Broker", server_script_path: str) -> None:  # type: ignore[name-defined]  # noqa: F821
    """QA agent A2A loop: receive review_request, respond with result.

    Loops until it sends an 'approved' message, or until no review_request
    arrives for 60 seconds (for example, after the Coder reaches its cap).
    Imported lazily to avoid circular import with a2a module.
    """
    from a2a import Broker, Message  # noqa: F811

    while True:
        try:
            request = await asyncio.wait_for(broker.receive("qa"), timeout=60.0)
        except asyncio.TimeoutError:
            break

        if request.intent != "review_request":
            # Ignore unknown intents — trust verification
            continue

        filename = request.payload["filename"]
        result = await run_qa_agent(
            server_script_path=server_script_path,
            filename=filename,
        )

        if result.approved:
            response = Message(
                sender="qa",
                receiver="coder",
                intent="approved",
                payload={"approved": True},
                correlation_id=request.correlation_id,
            )
        else:
            response = Message(
                sender="qa",
                receiver="coder",
                intent="fix_instruction",
                payload={
                    "issues": [
                        {
                            "severity": i.severity,
                            "location": i.location,
                            "description": i.description,
                        }
                        for i in result.issues
                    ],
                    "approved": False,
                },
                correlation_id=request.correlation_id,
            )

        await broker.send(response)

        print(
            f"[QA] Reviewed '{filename}' — "
            f"{'approved' if result.approved else f'{len(result.issues)} issues found'}"
        )

        if result.approved:
            break
