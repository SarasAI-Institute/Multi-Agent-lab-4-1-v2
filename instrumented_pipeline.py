"""
Lab 4.1 — Instrumented Pipeline
================================
Wrap the three agent nodes from Lab 3.4 with tracing decorators so that
a single pipeline run produces one end-to-end trace with three named spans:
pm_node, coder_node, and qa_review (nested inside coder_node).

Dependencies from Lab 3.4
--------------------------
The following files must be present in this directory (copied from your
Lab 3.4 submission or pre-populated by GitHub Classroom):

    pm_agent.py      ← Spec model + run_pm_agent()
    pipeline.py      ← PipelineState, pm_node, coder_node, build_pipeline
    coder_agent.py   ← run_coder_agent()
    qa_agent.py      ← run_qa_agent(), run_qa_agent_a2a()
    mcp_server.py    ← MCP server
    a2a.py           ← Message schema + Broker

Do NOT modify any of the above files.
All instrumentation lives in THIS file and tracing.py.

Trace topology you must produce
---------------------------------
    run_pipeline                 (root — the graph, compiled with name="run_pipeline")
      ├── pm_node                @traceable — wraps _original_pm_node
      └── coder_node             @traceable — re-runs the Coder + QA gather
            └── qa_review        @traceable — wraps the QA agent's A2A loop

(LangGraph also adds a span per graph node, "pm" and "coder", around these.)

The qa_review span is a NESTED span inside coder_node, not a peer of it.
This reflects the real execution structure: QA runs inside the A2A loop
that lives inside coder_node.

To create the qa_review span you will implement traced_qa_review(), a
wrapper around run_qa_agent_a2a() that you pass into coder_node via the
state (see Task 3 below).

token_log entries
-----------------
traced_pm_node and traced_coder_node each append one entry:

    {
        "agent_name": "pm" | "coder",
        "token_count": int,
        "tool_calls":  int,
        "node":        "pm_node" | "coder_node",
    }

traced_qa_review has no access to the state, so it adds no entry; its
metadata goes on its span only. By the time run_instrumented_pipeline()
returns, token_log holds two entries. The Lab 3.4 agents don't report
token usage, so token_count and tool_calls are 0 in this lab.
"""

import asyncio
from typing import Any

# -- Lab 3.4 imports (do not modify these files) ----------------------------
from pipeline import (
    PipelineState,
    pm_node as _original_pm_node,
    coder_node as _original_coder_node,
)
from qa_agent import run_qa_agent_a2a as _original_qa_review
from coder_agent import run_coder_agent   # used by traced_coder_node (tests patch it here)
from a2a import Broker                    # used by traced_coder_node (tests patch it here)
from tracing import configure_tracing, make_span_metadata, new_run_id, wrap_agent_clients

# Uncomment once you implement tracing.py:
# from langsmith import traceable
# from langsmith.run_helpers import get_current_run_tree   # to attach span metadata
# from langchain_core.tracers.context import tracing_v2_enabled


# ---------------------------------------------------------------------------
# Task 1 — Extended state
# ---------------------------------------------------------------------------

# TODO: define TracedPipelineState (TypedDict) that contains all fields
#       from PipelineState plus:
#           run_id    : str          — UUID4 set once at pipeline start
#           token_log : list[dict]   — one entry per traced node (pm_node, coder_node)
#           qa_fn     : Any | None   — the QA callable, injected at startup


# ---------------------------------------------------------------------------
# Task 2 — traced_pm_node
# ---------------------------------------------------------------------------

# TODO: implement traced_pm_node(state: TracedPipelineState) -> dict
#
#   • Decorate with @traceable(name="pm_node", run_type="chain")
#   • Call _original_pm_node(state) — handle both sync and async
#   • Attach make_span_metadata("pm", ...) to the span:
#       run_tree = get_current_run_tree(); if run_tree: run_tree.add_metadata(...)
#   • Append a token_log entry:
#       {"agent_name": "pm", "token_count": <int>, "tool_calls": 0, "node": "pm_node"}
#   • Return the merged result dict including the updated token_log


# ---------------------------------------------------------------------------
# Task 3 — traced_qa_review
# ---------------------------------------------------------------------------

# TODO: implement traced_qa_review(broker, server_script_path) -> Any
#
#   This function wraps _original_qa_review so that each QA A2A call
#   produces a named child span inside the active coder_node span.
#
#   • Decorate with @traceable(name="qa_review", run_type="chain")
#   • Call _original_qa_review(broker, server_script_path)
#   • Attach make_span_metadata("qa", token_count=0, tool_calls=0)
#     as span metadata (get_current_run_tree().add_metadata(...))
#   • Return the result unchanged
#
#   Note: traced_qa_review is NOT a LangGraph node. It is passed to
#   traced_coder_node via state["qa_fn"] so the coder_node can call it
#   instead of calling _original_qa_review directly.
#   See traced_coder_node below for how qa_fn is used.


# ---------------------------------------------------------------------------
# Task 4 — traced_coder_node
# ---------------------------------------------------------------------------

# TODO: implement traced_coder_node(state: TracedPipelineState) -> dict
#
#   • Decorate with @traceable(name="coder_node", run_type="chain")
#   • Create broker = Broker() and run
#       asyncio.gather(run_coder_agent(broker, "mcp_server.py"), qa_fn(broker, "mcp_server.py"))
#   • For the qa call inside asyncio.gather, use state.get("qa_fn")
#     (which will be traced_qa_review when instrumented, or
#      _original_qa_review in the mocked test environment).
#     Default to _original_qa_review if "qa_fn" is not in state.
#   • Append a token_log entry:
#       {"agent_name": "coder", "token_count": <int>, "tool_calls": <int>,
#        "node": "coder_node"}
#   • Attach make_span_metadata("coder", ...) to the span, as in Task 2
#   • Return the merged result dict including the updated token_log


# ---------------------------------------------------------------------------
# Task 5 — build_instrumented_pipeline
# ---------------------------------------------------------------------------

def build_instrumented_pipeline():
    """
    Build a LangGraph StateGraph identical to Lab 3.4's build_pipeline()
    but with traced_pm_node and traced_coder_node substituted in.

    Also inject traced_qa_review into the initial state under "qa_fn"
    so that traced_coder_node picks it up at runtime.

    Hint: copy build_pipeline() from pipeline.py, swap the node
    functions, and add "qa_fn" to the initial state in run_instrumented_pipeline.
    Do not import build_pipeline() and try to patch it.
    Compile with graph.compile(name="run_pipeline") so the root span
    has that name in LangSmith.
    """
    raise NotImplementedError("Implement build_instrumented_pipeline()")


# ---------------------------------------------------------------------------
# Task 6 — run_instrumented_pipeline
# ---------------------------------------------------------------------------

async def run_instrumented_pipeline(requirement: str) -> dict[str, Any]:
    """
    Entry point called by main.py.

    Steps
    -----
    1. Call configure_tracing() to initialise LangSmith, then
       wrap_agent_clients() (pre-built) so model calls become spans.
    2. Generate a root run_id with new_run_id().
    3. Build the instrumented pipeline.
    4. Set initial state — include "qa_fn": traced_qa_review so
       traced_coder_node uses the instrumented QA wrapper.
    5. Invoke the pipeline inside tracing_v2_enabled() so all child
       spans share one root trace.
    6. Return the final state dict.
    """
    raise NotImplementedError("Implement run_instrumented_pipeline()")
