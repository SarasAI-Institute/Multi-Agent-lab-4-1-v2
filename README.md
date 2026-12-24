# Lab 4.1 — Distributed Tracing Across All Three Agents

**Module 4 · Section 5 · Lab 1**
Build Autonomous Multi-Agent Systems · Saras AI Institute

---

> **Python version:** Use **Python 3.11–3.13** (Python 3.14+ is not yet supported by all dependencies such as `chromadb`/`onnxruntime`).

## Objective

Instrument the three-agent pipeline from Lab 3.4 so that a single
pipeline run produces **one end-to-end trace** in LangSmith spanning the
PM, Coder, and QA agents — each as a named span with custom metadata.

You do **not** modify the Lab 3.4 agents. All instrumentation lives in
two new files: `tracing.py` and `instrumented_pipeline.py`.

---

## What You Will Build

```
tracing.py                ← Tracing helpers (you implement)
instrumented_pipeline.py  ← Traced wrappers + pipeline (you implement)
```

### Pre-built — do not modify

These Lab 3.4 reference files are pre-populated in this directory:

```
pm_agent.py      ← Spec model + run_pm_agent()       [from Lab 3.4]
pipeline.py      ← PipelineState, pm_node, coder_node [from Lab 3.4]
coder_agent.py   ← run_coder_agent()                  [from Lab 3.4]
qa_agent.py      ← run_qa_agent_a2a()                 [from Lab 3.4]
mcp_server.py    ← MCP server                         [from Lab 3.1]
a2a.py           ← Message schema + Broker            [from Lab 3.3]
llm_client.py    ← Shared LLM client (OpenRouter API) [pre-provided]
```

> For local runs outside Codespaces, copy `.env.example` to `.env` and set `OPENROUTER_API_KEY` and `LANGCHAIN_API_KEY` (plus optional `OPENROUTER_BASE_URL`).

---

## Trace Topology

```
run_pipeline                    root span: the graph, compiled with name="run_pipeline"
  │
  ├── pm                        LangGraph's span for the pm node
  │     └── pm_node             @traceable — wraps _original_pm_node
  │           └── ChatOpenAI    PM model call (after wrap_agent_clients)
  │
  └── coder                     LangGraph's span for the coder node
        └── coder_node          @traceable — runs the Coder + QA loop
              ├── ChatOpenAI    Coder model calls, one per iteration
              └── qa_review     @traceable — wraps the QA agent's whole A2A loop
                    └── ChatOpenAI   QA model calls, one per review
```

`qa_review` is a **nested span inside `coder_node`**, not a peer of it.
This matches the real execution structure: QA runs inside the A2A loop
that lives inside `coder_node`. There is one `qa_review` span per run,
because `run_qa_agent_a2a` handles every review in one call; each review
shows up as a QA model call inside it. The Coder and QA run concurrently,
so their model calls interleave in the timeline.

The `ChatOpenAI` spans (with prompts, outputs and token counts) appear
only because `wrap_agent_clients()` in `tracing.py` wraps each Lab 3.4
agent's OpenAI client. It's pre-built: call it right after
`configure_tracing()`. Without it, the agents' model calls are invisible
to LangSmith, because they use the plain OpenAI client.

---

## Architecture

```
run_instrumented_pipeline(requirement)
    │
    ├── configure_tracing()        sets LANGCHAIN_TRACING_V2=true
    ├── run_id = new_run_id()      UUID4 root trace ID
    │
    └── StateGraph(TracedPipelineState)
           │
           ├── traced_pm_node          @traceable(name="pm_node")
           │       └── _original_pm_node(state)
           │
           └── traced_coder_node       @traceable(name="coder_node")
                   └── asyncio.gather(
                           run_coder_agent(broker, server),
                           traced_qa_review(broker, server)  ← injected via state["qa_fn"]
                       )
```

`traced_qa_review` is injected into the initial state under `"qa_fn"`.
`traced_coder_node` reads `state["qa_fn"]` instead of calling
`run_qa_agent_a2a` directly. This lets the test suite swap in a mock
without modifying either node function.

---

## TracedPipelineState

Extends `PipelineState` from Lab 3.4 with three extra fields:

| Field | Type | Description |
|-------|------|-------------|
| `run_id` | `str` | UUID4 set once at pipeline start |
| `token_log` | `list[dict]` | One entry appended per traced span |
| `qa_fn` | `callable \| None` | QA callable injected at startup |

`traced_pm_node` and `traced_coder_node` each append one `token_log` entry.
`traced_qa_review` doesn't: it isn't a LangGraph node and has no access to
the state, so its metadata goes on its span only. Each entry:

```python
{
    "agent_name": "pm" | "coder" | "qa",
    "token_count": int,
    "tool_calls":  int,
    "node":        "pm_node" | "coder_node",
}
```

Attach the same metadata to each span too (pm_node, coder_node and
qa_review), so it shows in the LangSmith metadata panel:

```python
from langsmith.run_helpers import get_current_run_tree

run_tree = get_current_run_tree()
if run_tree is not None:
    run_tree.add_metadata(make_span_metadata("qa", 0, 0))
```

> The Lab 3.4 agents don't report token usage, so `token_count` and
> `tool_calls` are 0 in this lab. Read real token counts from the
> `ChatOpenAI` spans that `wrap_agent_clients()` adds. The Module 4 project asks you
> to record real counts after every model call.

---

## Tasks

### `tracing.py`

| Function | What to implement |
|----------|-------------------|
| `configure_tracing()` | Set `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_PROJECT` via `os.environ` |
| `make_span_metadata(agent_name, token_count, tool_calls)` | Return a `dict` with those three keys |
| `new_run_id()` | Return `str(uuid.uuid4())` |
| `wrap_agent_clients()` | Pre-built — no task. Call it after `configure_tracing()` |

Fill in `TRACE_FINDINGS` after your first successful traced run.

### `instrumented_pipeline.py`

| Task | Symbol | What to implement |
|------|--------|-------------------|
| 1 | `TracedPipelineState` | TypedDict with all Lab 3.4 fields plus `run_id`, `token_log`, `qa_fn` |
| 2 | `traced_pm_node(state)` | `@traceable(name="pm_node")`; calls `_original_pm_node`; appends `pm` log entry |
| 3 | `traced_qa_review(broker, server_script_path)` | `@traceable(name="qa_review")`; calls `_original_qa_review`; creates nested QA span |
| 4 | `traced_coder_node(state)` | `@traceable(name="coder_node")`; creates a `Broker()` and runs `run_coder_agent` and `state["qa_fn"]` inside `asyncio.gather`; appends `coder` log entry |
| 5 | `build_instrumented_pipeline()` | `StateGraph(TracedPipelineState)` wired with traced nodes; `compile(name="run_pipeline")` so the root span has that name |
| 6 | `run_instrumented_pipeline(requirement)` | Calls `configure_tracing()` and `wrap_agent_clients()`, sets `run_id` + `qa_fn`, invokes graph inside `tracing_v2_enabled()` |

---

## Setup

```bash
pip install -r requirements.txt
```

`LANGCHAIN_API_KEY` and `OPENROUTER_API_KEY` are injected automatically
via GitHub Codespaces org-level secrets — no manual setup required.

---

## Running

```bash
python main.py
```

Expected output (your iteration count, ids and issue counts will differ):

```
=== Lab 4.1 — Distributed Tracing ===

[PM] Analysing requirement...
[PM] Spec ready — goal: ...
[PM] Constraints: 3 items
[Coder] Iteration 1/3: generating code...
[Coder] Sent review_request (correlation_id=3c9e01ab...)
[QA] Reviewed 'word_counter.py' — 2 issues found
[Coder] Received 2 fix instructions from QA.
[Coder] Iteration 2/3: generating code...
[Coder] Sent review_request (correlation_id=8d41f7c2...)
[QA] Reviewed 'word_counter.py' — approved
[Coder] QA approved on iteration 2.

--- Pipeline complete ---
run_id      : 3f8a1c2d-...
token_log   : [{'agent_name': 'pm', 'token_count': 0, 'tool_calls': 0, 'node': 'pm_node'}, {'agent_name': 'coder', 'token_count': 0, 'tool_calls': 0, 'node': 'coder_node'}]
final_code  :
...the fixed word_counter.py...
```

Then open your LangSmith dashboard and verify:
- One root trace, `run_pipeline`, with `pm_node` and `coder_node` under it (each inside LangGraph's own `pm` and `coder` node spans).
- One `qa_review` span nested inside `coder_node`, holding one QA model call per review.
- `agent_name`, `token_count` and `tool_calls` in each span's metadata panel.

---

## Tests

```bash
# Mocked suite (fast, no API calls)
pytest

# Full live pipeline + LangSmith verification
pytest --run-llm
```

---

## Success Criteria

- [ ] `pytest` exits with 0 failures (mocked suite).
- [ ] `new_run_id()` returns a valid UUID4 string; each call returns a unique value.
- [ ] `make_span_metadata()` returns a dict with `agent_name`, `token_count`, `tool_calls`.
- [ ] `TracedPipelineState` contains `run_id`, `token_log`, and `qa_fn` in addition to all Lab 3.4 fields.
- [ ] `traced_pm_node` calls `_original_pm_node` exactly once and appends a `pm` entry to `token_log`.
- [ ] `traced_qa_review` calls `_original_qa_review` exactly once.
- [ ] `traced_coder_node` calls `state["qa_fn"]` (not `_original_qa_review` directly) inside `asyncio.gather`.
- [ ] `traced_coder_node` appends a `coder` entry to `token_log`.
- [ ] Each span (`pm_node`, `coder_node`, `qa_review`) carries `agent_name`, `token_count` and `tool_calls` metadata in LangSmith.
- [ ] `build_instrumented_pipeline()` returns a compiled graph that wires the traced nodes.
- [ ] `run_instrumented_pipeline()` calls `configure_tracing()` once, sets a valid `run_id`, and injects `traced_qa_review` as `qa_fn`.
- [ ] `python main.py` completes end-to-end without errors.
- [ ] LangSmith dashboard shows `qa_review` as a child span of `coder_node`.
- [ ] `TRACE_FINDINGS` is filled in with observations from a real traced run.
