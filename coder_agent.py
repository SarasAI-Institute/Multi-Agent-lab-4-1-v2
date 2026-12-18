"""
Lab 3.3 — solution/coder_agent.py
===================================
Reference implementation of the Coder agent A2A loop.
"""

import asyncio
import os
from dotenv import load_dotenv
load_dotenv()
import pathlib

from openai import AsyncOpenAI

from a2a import Broker, Message

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MAX_ITERATIONS = 3
FILENAME = "word_counter.py"
PROJECT_DIR = pathlib.Path(__file__).parent / "project_files"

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


def _read_original_code() -> str:
    return (PROJECT_DIR / FILENAME).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Implementation
# ---------------------------------------------------------------------------

def write_file(filename: str, code: str) -> None:
    """Write code to project_files/<filename>."""
    (PROJECT_DIR / filename).write_text(code, encoding="utf-8")


async def _generate_initial_code(original_code: str) -> str:
    """Ask the LLM to produce a corrected version of the original code."""
    prompt = (
        "You are a Python expert. The following code has bugs. "
        "Fix all bugs you can identify. Preserve function signatures and docstrings. "
        "Return ONLY the corrected Python code with no explanation or markdown fences.\n\n"
        f"```python\n{original_code}\n```"
    )
    response = await _get_client().chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


async def _apply_fixes(code: str, issues: list[dict]) -> str:
    """Ask the LLM to fix the specific issues identified by QA."""
    issue_lines = "\n".join(
        f"Issue {i + 1} [{iss['severity']}] {iss['location']}: {iss['description']}"
        for i, iss in enumerate(issues)
    )
    prompt = (
        "You are a Python expert. Fix the following specific issues in the code below.\n\n"
        f"Issues to fix:\n{issue_lines}\n\n"
        "Return ONLY the corrected Python code with no explanation or markdown fences.\n\n"
        f"```python\n{code}\n```"
    )
    response = await _get_client().chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


async def run_coder_agent(
    broker: Broker,
    server_script_path: str,
) -> str:
    """Run the Coder agent A2A loop."""
    original_code = _read_original_code()
    code = ""
    issues: list[dict] = []

    for iteration in range(MAX_ITERATIONS):
        print(f"[Coder] Iteration {iteration + 1}/{MAX_ITERATIONS}: generating code...")

        # Generate or fix code
        if iteration == 0:
            code = await _generate_initial_code(original_code)
        else:
            code = await _apply_fixes(code, issues)

        # Write to project_files/
        write_file(FILENAME, code)

        # Send review_request to QA
        request = Message(
            sender="coder",
            receiver="qa",
            intent="review_request",
            payload={"filename": FILENAME},
        )
        await broker.send(request)
        print(f"[Coder] Sent review_request (correlation_id={request.correlation_id[:8]}...)")

        # Wait for QA's response
        response = await broker.receive("coder")

        # Verify correlation
        if response.correlation_id != request.correlation_id:
            print(
                f"[Coder] WARNING: correlation_id mismatch. "
                f"Expected {request.correlation_id[:8]}, "
                f"got {response.correlation_id[:8]}"
            )

        if response.intent == "approved":
            print(f"[Coder] QA approved on iteration {iteration + 1}.")
            return code

        if response.intent == "fix_instruction":
            issues = response.payload["issues"]
            print(f"[Coder] Received {len(issues)} fix instructions from QA.")

    print(f"[Coder] Reached MAX_ITERATIONS ({MAX_ITERATIONS}). Returning last attempt.")
    return code
