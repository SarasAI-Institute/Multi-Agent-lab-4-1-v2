"""
Shared LLM client — routes through the OpenRouter API.
API key and proxy URL are injected via GitHub Codespaces org-level secrets.
Students do not interact with this file directly.
"""

import os
from dotenv import load_dotenv
load_dotenv()
from openai import AsyncOpenAI

_client: AsyncOpenAI | None = None


def get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url=os.environ.get(
                "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
            ),
        )
    return _client
