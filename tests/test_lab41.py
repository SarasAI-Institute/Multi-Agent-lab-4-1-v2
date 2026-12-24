"""
Lab 4.1 — test suite
=====================
All tests in this file run with mocked LLM/MCP calls (fast, no API cost).
Tests marked @pytest.mark.llm only run when you pass --run-llm.

Run mocked suite:   pytest
Run live suite:     pytest --run-llm
"""

import asyncio
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_requirement() -> str:
    return "Write a Python function that reverses a string."


@pytest.fixture
def mock_spec():
    return MagicMock(
        goal="Write a string-reversal function.",
        constraints=["Use type annotations", "Include docstring"],
        filename="solution.py",
    )


@pytest.fixture
def mock_pm_output(mock_spec) -> dict:
    return {"spec": mock_spec}


@pytest.fixture
def mock_coder_output() -> dict:
    return {
        "final_code": (
            "def reverse_string(s: str) -> str:\n"
            "    \"\"\"Reverse a string.\"\"\"\n"
            "    return s[::-1]\n"
        )
    }


@pytest.fixture
def base_state(mock_spec) -> dict:
    return {
        "requirement": "test",
        "spec": mock_spec,
        "final_code": "",
        "run_id": str(uuid.uuid4()),
        "token_log": [],
        "qa_fn": None,
    }


# ---------------------------------------------------------------------------
# tracing.py unit tests
# ---------------------------------------------------------------------------

class TestTracingHelpers:

    def test_new_run_id_is_valid_uuid(self):
        from tracing import new_run_id
        run_id = new_run_id()
        parsed = uuid.UUID(run_id, version=4)
        assert str(parsed) == run_id

    def test_new_run_id_unique(self):
        from tracing import new_run_id
        ids = {new_run_id() for _ in range(10)}
        assert len(ids) == 10

    def test_make_span_metadata_keys(self):
        from tracing import make_span_metadata
        meta = make_span_metadata("pm", 1234, 3)
        assert meta["agent_name"] == "pm"
        assert meta["token_count"] == 1234
        assert meta["tool_calls"] == 3

    def test_make_span_metadata_all_agent_names(self):
        from tracing import make_span_metadata
        for name in ("pm", "coder", "qa"):
            meta = make_span_metadata(name, 0, 0)
            assert meta["agent_name"] == name

    def test_make_span_metadata_zero_values(self):
        from tracing import make_span_metadata
        meta = make_span_metadata("qa", 0, 0)
        assert meta["token_count"] == 0
        assert meta["tool_calls"] == 0


# ---------------------------------------------------------------------------
# TracedPipelineState
# ---------------------------------------------------------------------------

class TestTracedPipelineState:

    def test_has_run_id_field(self):
        from instrumented_pipeline import TracedPipelineState
        assert "run_id" in TracedPipelineState.__annotations__

    def test_has_token_log_field(self):
        from instrumented_pipeline import TracedPipelineState
        assert "token_log" in TracedPipelineState.__annotations__

    def test_has_qa_fn_field(self):
        from instrumented_pipeline import TracedPipelineState
        assert "qa_fn" in TracedPipelineState.__annotations__

    def test_inherits_requirement(self):
        from instrumented_pipeline import TracedPipelineState
        assert "requirement" in TracedPipelineState.__annotations__

    def test_inherits_spec(self):
        from instrumented_pipeline import TracedPipelineState
        assert "spec" in TracedPipelineState.__annotations__

    def test_inherits_final_code(self):
        from instrumented_pipeline import TracedPipelineState
        assert "final_code" in TracedPipelineState.__annotations__


# ---------------------------------------------------------------------------
# traced_pm_node
# ---------------------------------------------------------------------------

class TestTracedPmNode:

    @patch("instrumented_pipeline._original_pm_node")
    def test_calls_original_once(self, mock_orig, mock_pm_output, base_state):
        from instrumented_pipeline import traced_pm_node
        mock_orig.return_value = mock_pm_output
        run(traced_pm_node(base_state)) if asyncio.iscoroutinefunction(
            traced_pm_node) else traced_pm_node(base_state)
        mock_orig.assert_called_once()

    @patch("instrumented_pipeline._original_pm_node")
    def test_appends_token_log_entry(self, mock_orig, mock_pm_output, base_state):
        from instrumented_pipeline import traced_pm_node
        mock_orig.return_value = mock_pm_output
        result = run(traced_pm_node(base_state)) if asyncio.iscoroutinefunction(
            traced_pm_node) else traced_pm_node(base_state)
        log = result.get("token_log") or base_state.get("token_log")
        assert len(log) >= 1

    @patch("instrumented_pipeline._original_pm_node")
    def test_log_entry_agent_name_is_pm(self, mock_orig, mock_pm_output, base_state):
        from instrumented_pipeline import traced_pm_node
        mock_orig.return_value = mock_pm_output
        result = run(traced_pm_node(base_state)) if asyncio.iscoroutinefunction(
            traced_pm_node) else traced_pm_node(base_state)
        log = result.get("token_log") or base_state.get("token_log")
        assert log[0].get("agent_name") == "pm"

    @patch("instrumented_pipeline._original_pm_node")
    def test_log_entry_node_is_pm_node(self, mock_orig, mock_pm_output, base_state):
        from instrumented_pipeline import traced_pm_node
        mock_orig.return_value = mock_pm_output
        result = run(traced_pm_node(base_state)) if asyncio.iscoroutinefunction(
            traced_pm_node) else traced_pm_node(base_state)
        log = result.get("token_log") or base_state.get("token_log")
        assert log[0].get("node") == "pm_node"

    @patch("instrumented_pipeline._original_pm_node")
    def test_returns_spec_from_original(self, mock_orig, mock_pm_output, base_state):
        from instrumented_pipeline import traced_pm_node
        mock_orig.return_value = mock_pm_output
        result = run(traced_pm_node(base_state)) if asyncio.iscoroutinefunction(
            traced_pm_node) else traced_pm_node(base_state)
        assert "spec" in result


# ---------------------------------------------------------------------------
# traced_qa_review
# ---------------------------------------------------------------------------

class TestTracedQaReview:

    @patch("instrumented_pipeline._original_qa_review")
    def test_calls_original_once(self, mock_orig):
        from instrumented_pipeline import traced_qa_review
        mock_orig.return_value = None
        broker = MagicMock()
        run(traced_qa_review(broker, "mcp_server.py"))
        mock_orig.assert_called_once_with(broker, "mcp_server.py")

    @patch("instrumented_pipeline._original_qa_review")
    def test_returns_original_result(self, mock_orig):
        from instrumented_pipeline import traced_qa_review
        mock_orig.return_value = "qa_result"
        broker = MagicMock()
        result = run(traced_qa_review(broker, "mcp_server.py"))
        assert result == "qa_result"

    @patch("instrumented_pipeline._original_qa_review")
    def test_passes_broker_and_server_path(self, mock_orig):
        from instrumented_pipeline import traced_qa_review
        mock_orig.return_value = None
        broker = MagicMock()
        server_path = "path/to/mcp_server.py"
        run(traced_qa_review(broker, server_path))
        mock_orig.assert_called_once_with(broker, server_path)


# ---------------------------------------------------------------------------
# traced_coder_node
# ---------------------------------------------------------------------------

class TestTracedCoderNode:

    def _make_state(self, mock_spec, qa_fn=None) -> dict:
        return {
            "requirement": "test",
            "spec": mock_spec,
            "final_code": "",
            "run_id": str(uuid.uuid4()),
            "token_log": [],
            "qa_fn": qa_fn,
        }

    def test_uses_qa_fn_from_state_not_original(self, mock_spec):
        """
        traced_coder_node must call state["qa_fn"] rather than
        _original_qa_review directly.
        """
        from instrumented_pipeline import traced_coder_node
        mock_qa = AsyncMock(return_value=None)
        with patch("instrumented_pipeline.run_coder_agent", new_callable=AsyncMock,
                   return_value="def foo(): pass"), \
             patch("instrumented_pipeline.Broker"):
            state = self._make_state(mock_spec, qa_fn=mock_qa)
            run(traced_coder_node(state))
        mock_qa.assert_called_once()

    def test_does_not_call_original_qa_when_qa_fn_provided(self, mock_spec):
        from instrumented_pipeline import traced_coder_node
        mock_qa = AsyncMock(return_value=None)
        with patch("instrumented_pipeline._original_qa_review") as mock_orig, \
             patch("instrumented_pipeline.run_coder_agent", new_callable=AsyncMock,
                   return_value="def foo(): pass"), \
             patch("instrumented_pipeline.Broker"):
            state = self._make_state(mock_spec, qa_fn=mock_qa)
            run(traced_coder_node(state))
        mock_orig.assert_not_called()

    def test_falls_back_to_original_qa_when_qa_fn_is_none(self, mock_spec):
        from instrumented_pipeline import traced_coder_node
        with patch("instrumented_pipeline._original_qa_review",
                   new_callable=AsyncMock, return_value=None) as mock_orig, \
             patch("instrumented_pipeline.run_coder_agent", new_callable=AsyncMock,
                   return_value="def foo(): pass"), \
             patch("instrumented_pipeline.Broker"):
            state = self._make_state(mock_spec, qa_fn=None)
            run(traced_coder_node(state))
        mock_orig.assert_called_once()

    def test_appends_coder_token_log_entry(self, mock_spec):
        from instrumented_pipeline import traced_coder_node
        mock_qa = AsyncMock(return_value=None)
        with patch("instrumented_pipeline.run_coder_agent", new_callable=AsyncMock,
                   return_value="def foo(): pass"), \
             patch("instrumented_pipeline.Broker"):
            state = self._make_state(mock_spec, qa_fn=mock_qa)
            result = run(traced_coder_node(state))
        log = result.get("token_log") or state.get("token_log")
        assert any(e.get("agent_name") == "coder" for e in log)

    def test_log_entry_node_is_coder_node(self, mock_spec):
        from instrumented_pipeline import traced_coder_node
        mock_qa = AsyncMock(return_value=None)
        with patch("instrumented_pipeline.run_coder_agent", new_callable=AsyncMock,
                   return_value="def foo(): pass"), \
             patch("instrumented_pipeline.Broker"):
            state = self._make_state(mock_spec, qa_fn=mock_qa)
            result = run(traced_coder_node(state))
        log = result.get("token_log") or state.get("token_log")
        coder_entries = [e for e in log if e.get("agent_name") == "coder"]
        assert coder_entries[0].get("node") == "coder_node"

    def test_returns_final_code(self, mock_spec):
        from instrumented_pipeline import traced_coder_node
        mock_qa = AsyncMock(return_value=None)
        expected = "def foo(): pass"
        with patch("instrumented_pipeline.run_coder_agent", new_callable=AsyncMock,
                   return_value=expected), \
             patch("instrumented_pipeline.Broker"):
            state = self._make_state(mock_spec, qa_fn=mock_qa)
            result = run(traced_coder_node(state))
        assert result.get("final_code") == expected


# ---------------------------------------------------------------------------
# build_instrumented_pipeline
# ---------------------------------------------------------------------------

class TestBuildInstrumentedPipeline:

    def test_returns_compiled_graph(self):
        from instrumented_pipeline import build_instrumented_pipeline
        graph = build_instrumented_pipeline()
        assert hasattr(graph, "ainvoke") or hasattr(graph, "invoke")

    @patch("instrumented_pipeline.traced_pm_node")
    @patch("instrumented_pipeline.traced_coder_node")
    def test_wires_traced_nodes(self, mock_coder, mock_pm, mock_spec):
        from instrumented_pipeline import build_instrumented_pipeline
        mock_pm.return_value = {
            "spec": mock_spec,
            "token_log": [{"agent_name": "pm", "token_count": 0,
                           "tool_calls": 0, "node": "pm_node"}],
            "qa_fn": None,
        }
        mock_coder.return_value = {
            "final_code": "pass",
            "token_log": [{"agent_name": "coder", "token_count": 0,
                           "tool_calls": 0, "node": "coder_node"}],
        }
        graph = build_instrumented_pipeline()
        initial = {
            "requirement": "test", "spec": None, "final_code": "",
            "run_id": str(uuid.uuid4()), "token_log": [], "qa_fn": None,
        }
        run(graph.ainvoke(initial))
        mock_pm.assert_called_once()
        mock_coder.assert_called_once()


# ---------------------------------------------------------------------------
# run_instrumented_pipeline
# ---------------------------------------------------------------------------

class TestRunInstrumentedPipeline:

    @patch("instrumented_pipeline.configure_tracing")
    @patch("instrumented_pipeline.build_instrumented_pipeline")
    def test_calls_configure_tracing_once(self, mock_build, mock_configure, mock_spec):
        from instrumented_pipeline import run_instrumented_pipeline
        mock_graph = AsyncMock()
        mock_graph.ainvoke.return_value = {
            "requirement": "t", "spec": mock_spec, "final_code": "pass",
            "run_id": str(uuid.uuid4()), "token_log": [], "qa_fn": None,
        }
        mock_build.return_value = mock_graph
        run(run_instrumented_pipeline("test"))
        mock_configure.assert_called_once()

    @patch("instrumented_pipeline.configure_tracing")
    @patch("instrumented_pipeline.build_instrumented_pipeline")
    def test_sets_valid_run_id_in_initial_state(self, mock_build, mock_configure):
        from instrumented_pipeline import run_instrumented_pipeline
        captured: dict = {}

        async def capture(state):
            captured.update(state)
            return {**state, "final_code": "pass", "spec": MagicMock()}

        mock_graph = MagicMock()
        mock_graph.ainvoke = capture
        mock_build.return_value = mock_graph
        run(run_instrumented_pipeline("test"))
        assert "run_id" in captured
        uuid.UUID(captured["run_id"], version=4)

    @patch("instrumented_pipeline.configure_tracing")
    @patch("instrumented_pipeline.build_instrumented_pipeline")
    def test_injects_traced_qa_review_as_qa_fn(self, mock_build, mock_configure):
        from instrumented_pipeline import run_instrumented_pipeline, traced_qa_review
        captured: dict = {}

        async def capture(state):
            captured.update(state)
            return {**state, "final_code": "pass", "spec": MagicMock()}

        mock_graph = MagicMock()
        mock_graph.ainvoke = capture
        mock_build.return_value = mock_graph
        run(run_instrumented_pipeline("test"))
        assert captured.get("qa_fn") is traced_qa_review

    @patch("instrumented_pipeline.configure_tracing")
    @patch("instrumented_pipeline.build_instrumented_pipeline")
    def test_initialises_token_log_as_empty_list(self, mock_build, mock_configure):
        from instrumented_pipeline import run_instrumented_pipeline
        captured: dict = {}

        async def capture(state):
            captured.update(state)
            return {**state, "final_code": "pass", "spec": MagicMock()}

        mock_graph = MagicMock()
        mock_graph.ainvoke = capture
        mock_build.return_value = mock_graph
        run(run_instrumented_pipeline("test"))
        assert isinstance(captured.get("token_log"), list)
        assert len(captured["token_log"]) == 0

    @patch("instrumented_pipeline.configure_tracing")
    @patch("instrumented_pipeline.build_instrumented_pipeline")
    def test_returns_final_state(self, mock_build, mock_configure):
        from instrumented_pipeline import run_instrumented_pipeline
        expected = "def foo(): pass"
        mock_graph = AsyncMock()
        mock_graph.ainvoke.return_value = {
            "requirement": "t", "spec": MagicMock(), "final_code": expected,
            "run_id": str(uuid.uuid4()), "token_log": [], "qa_fn": None,
        }
        mock_build.return_value = mock_graph
        result = run(run_instrumented_pipeline("test"))
        assert result["final_code"] == expected


# ---------------------------------------------------------------------------
# Live tests (--run-llm only)
# ---------------------------------------------------------------------------

@pytest.mark.llm
class TestLivePipeline:

    def test_live_pipeline_produces_pm_and_coder_spans(self):
        import os
        from instrumented_pipeline import run_instrumented_pipeline
        from langsmith import Client

        result = run(run_instrumented_pipeline(
            "Write a Python function that returns the factorial of n."
        ))
        run_id = result.get("run_id")
        assert run_id, "run_id missing from final state"

        client = Client()
        client.flush()
        project = os.environ.get("LANGCHAIN_PROJECT") or "lab4-1-distributed-tracing"
        runs = list(client.list_runs(project_name=project, is_root=False, limit=50))
        names = {r.name for r in runs}
        assert "pm_node" in names, f"pm_node not found in {names}"
        assert "coder_node" in names, f"coder_node not found in {names}"

    def test_live_pipeline_produces_qa_review_span(self):
        import os
        from instrumented_pipeline import run_instrumented_pipeline
        from langsmith import Client

        result = run(run_instrumented_pipeline(
            "Write a Python function that checks if a number is prime."
        ))
        run_id = result.get("run_id")
        assert run_id

        client = Client()
        client.flush()
        project = os.environ.get("LANGCHAIN_PROJECT") or "lab4-1-distributed-tracing"
        runs = list(client.list_runs(project_name=project, is_root=False, limit=50))
        names = {r.name for r in runs}
        assert "qa_review" in names, (
            f"qa_review span not found in {names}. "
            "Check that traced_qa_review is called via state['qa_fn'] "
            "inside traced_coder_node."
        )

    def test_live_token_log_has_pm_and_coder_entries(self):
        from instrumented_pipeline import run_instrumented_pipeline

        result = run(run_instrumented_pipeline(
            "Write a Python function that reverses a list."
        ))
        log = result.get("token_log", [])
        agent_names = {e.get("agent_name") for e in log}
        assert "pm" in agent_names, f"pm missing from token_log: {log}"
        assert "coder" in agent_names, f"coder missing from token_log: {log}"
