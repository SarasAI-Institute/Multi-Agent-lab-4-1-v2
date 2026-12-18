"""
Lab 3.4 — solution/pipeline.py
================================
Reference implementation of the LangGraph pipeline.
"""

import asyncio
import pathlib
from typing import TypedDict

from langgraph.graph import StateGraph, END

from a2a import Broker
from coder_agent import run_coder_agent
from pm_agent import Spec, run_pm_agent
from qa_agent import run_qa_agent_a2a

MCP_SERVER = str(pathlib.Path(__file__).parent.parent / "mcp_server.py")


class PipelineState(TypedDict):
    requirement: str
    spec:        Spec | None
    final_code:  str


async def pm_node(state: PipelineState) -> dict:
    """LangGraph node: run PM agent."""
    print(f"[PM] Analysing requirement...")
    spec = await run_pm_agent(state["requirement"])
    print(f"[PM] Spec ready — goal: {spec.goal}")
    print(f"[PM] Constraints: {len(spec.constraints)} items")
    return {"spec": spec}


async def coder_node(state: PipelineState) -> dict:
    """LangGraph node: run Coder + QA concurrently."""
    spec = state["spec"]
    print(f"[Pipeline] Starting Coder ↔ QA loop for: {spec.filename}")

    broker = Broker()

    final_code, _ = await asyncio.gather(
        run_coder_agent(broker, MCP_SERVER),
        run_qa_agent_a2a(broker, MCP_SERVER),
    )

    return {"final_code": final_code}


def build_pipeline():
    """Assemble and compile the LangGraph StateGraph."""
    graph = StateGraph(PipelineState)
    graph.add_node("pm",    pm_node)
    graph.add_node("coder", coder_node)
    graph.set_entry_point("pm")
    graph.add_edge("pm", "coder")
    graph.add_edge("coder", END)
    return graph.compile()


async def run_pipeline(requirement: str) -> PipelineState:
    """Run the full three-agent pipeline."""
    pipeline = build_pipeline()
    initial_state: PipelineState = {
        "requirement": requirement,
        "spec":        None,
        "final_code":  "",
    }
    return await pipeline.ainvoke(initial_state)
