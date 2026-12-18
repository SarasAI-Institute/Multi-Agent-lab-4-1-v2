"""
Lab 3.4 — solution/pm_agent.py
================================
Reference implementation of the PM agent.
"""

import os
from dotenv import load_dotenv
load_dotenv()

from openai import AsyncOpenAI
from pydantic import BaseModel

TARGET_FILE = "word_counter.py"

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


class Spec(BaseModel):
    goal:        str
    constraints: list[str]
    filename:    str


PROMPT = """\
You are a product manager. Analyse the following requirement and produce a
structured spec for the engineering team.

Requirement:
{requirement}

Instructions:
- goal: restate what needs to be done in one clear sentence
- constraints: list every specific requirement the code must satisfy
  (be concrete — "words must be lowercased before counting", not "improve quality")
- filename: always set to "{filename}"
"""


async def run_pm_agent(requirement: str) -> Spec:
    """Analyse a user requirement and return a structured Spec."""
    response = await _get_client().chat.completions.parse(
        model=MODEL,
        messages=[{
            "role": "user",
            "content": PROMPT.format(requirement=requirement, filename=TARGET_FILE),
        }],
        response_format=Spec,
    )
    return response.choices[0].message.parsed
