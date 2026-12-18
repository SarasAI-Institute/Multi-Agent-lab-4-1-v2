"""
Lab 4.1 — Distributed Tracing Across All Three Agents
======================================================
Your job: instrument every agent node so that a single pipeline run
produces ONE end-to-end trace in LangSmith (or Phoenix/Arize).

Tasks
-----
1. Wrap each agent node with @traceable (LangSmith).
2. Propagate a shared run_id through PipelineState so every node links
   to the same root trace.
3. Attach custom metadata to each span:
       agent_name   – "pm" | "coder" | "qa"
       token_count  – total tokens used by this node
       tool_calls   – number of tool / MCP calls made
4. After a test run, open the LangSmith dashboard and verify:
       • One trace with three child spans (PM → Coder → QA).
       • Custom metadata visible on each span.
5. Identify the slowest span and the highest-token span from the trace
   and record them in TRACE_FINDINGS at the bottom of this file.

Constraints
-----------
- Do NOT modify pipeline.py, coder_agent.py, qa_agent.py, or a2a.py.
- All tracing instrumentation lives in THIS file and in the node
  wrappers you create in instrumented_pipeline.py.
- LangSmith SDK is already installed; LANGCHAIN_API_KEY is injected
  as a Codespaces secret (the SDK also accepts LANGSMITH_API_KEY).

Imports you will need (uncomment as required)
---------------------------------------------
"""

# from langsmith import traceable, Client
# from langsmith.run_helpers import get_current_run_tree
# import opentelemetry  # if using Phoenix instead
# from openinference.instrumentation.langchain import LangChainInstrumentor

import uuid
from typing import Any


# ---------------------------------------------------------------------------
# 1. Tracing configuration
# ---------------------------------------------------------------------------

def configure_tracing() -> None:
    """
    Initialise the tracing backend.

    For LangSmith: set LANGCHAIN_TRACING_V2=true and LANGCHAIN_PROJECT
    via environment variables, or call the LangSmith client directly.

    For Phoenix: call LangChainInstrumentor().instrument() here.

    This function is called once at startup in main.py.
    """
    raise NotImplementedError("Implement configure_tracing()")


# ---------------------------------------------------------------------------
# 2. Span metadata helpers
# ---------------------------------------------------------------------------

def make_span_metadata(
    agent_name: str,
    token_count: int,
    tool_calls: int,
) -> dict[str, Any]:
    """
    Return a metadata dict that will be attached to a LangSmith span.

    Parameters
    ----------
    agent_name  : one of "pm", "coder", "qa"
    token_count : total tokens (prompt + completion) consumed by this node
    tool_calls  : number of tool / MCP calls issued by this node
    """
    raise NotImplementedError("Implement make_span_metadata()")


# ---------------------------------------------------------------------------
# 3. Run-ID factory
# ---------------------------------------------------------------------------

def new_run_id() -> str:
    """
    Return a fresh UUID4 string to use as the root trace run_id.
    This is called once per pipeline invocation in run_pipeline().
    """
    raise NotImplementedError("Implement new_run_id()")


# ---------------------------------------------------------------------------
# Pre-built — no task: make the agents' model calls visible in the trace
# ---------------------------------------------------------------------------

def wrap_agent_clients() -> None:
    """
    Wrap the Lab 3.4 agents' OpenAI clients with LangSmith's wrap_openai,
    so every model call appears as a ChatOpenAI child span with its prompt,
    output and token counts. Each agent keeps its client in a module-level
    _client, so this needs no change to the agent files.

    Call it once, right after configure_tracing().
    """
    from langsmith.wrappers import wrap_openai
    import coder_agent
    import pm_agent
    import qa_agent

    for module in (pm_agent, coder_agent, qa_agent):
        client = module._get_client()
        if not getattr(client, "_lab41_wrapped", False):
            module._client = wrap_openai(client)
            module._client._lab41_wrapped = True


# ---------------------------------------------------------------------------
# 4. TRACE_FINDINGS  (fill in after your first successful traced run)
# ---------------------------------------------------------------------------

TRACE_FINDINGS: dict[str, str] = {
    "slowest_span": "",          # e.g. "coder — 14.2 s"
    "highest_token_span": "",    # e.g. "pm — 1 840 tokens"
    "notes": "",                 # any other observations
}
