# Google ADK Playground

A hands-on collection of agents, tool integrations, MCP servers, and session-management demos built with the **Google Agent Development Kit (ADK)**.

---

## Repository Structure

```text
google-adk/
├── ansh_bot/                  # Basic LiteLLM (OpenAI GPT-4o) agent with generation config
├── google_agent/              # Gemini agent with built-in Google Search
├── tavily_search_agent/       # Third-party Tavily Search wrapped via LangchainTool
├── world_clock_agent/         # Custom Python function tool using zoneinfo
├── code_exec_agent/           # Agent using ADK's BuiltInCodeExecutor
├── combined_tool_agent/       # Built-in search + Tavily + custom function + code execution
├── structured_output_agent/   # Pydantic schema extraction (output_schema & output_key)
├── support_coordinator_agent/ # Coordinator routing via AgentTool + sub_agents
│   ├── run_demo.py
│   └── test_agent.py
├── enquiry_pipeline_agent/    # Multi-agent SequentialAgent + LoopAgent pipeline
│   ├── evals/                 # ADK eval config & test set (adk eval / run_eval.py)
│   ├── plugins.py             # Runner telemetry plugin
│   ├── run_eval.py
│   └── run_pipeline.py
├── mcp_agent/                 # Filesystem MCP (stdio) + GitHub MCP (Streamable HTTP)
├── coding_agent/              # Coding agent with filesystem, custom safe-shell & GitHub MCPs
│   ├── servers/shell_server.py
│   └── workspace/
├── session_runner_demo/       # Runner + InMemorySessionService CLI demo
│   ├── run_agent.py
│   └── session_agent/
└── runner_chatbot_demo/       # Persistent Streamlit chatbot with SQLite DatabaseSessionService
    ├── app.py
    ├── chat_service.py
    └── chatbot_agent/
```

---

## Projects Overview

### 1. Core Agents & Tools

| Directory | Model | Highlights |
| :--- | :--- | :--- |
| [`ansh_bot/`](ansh_bot/agent.py) | `openai/gpt-4o` (via `LiteLlm`) | Multi-provider LLM usage and `GenerateContentConfig` (`max_output_tokens`, `temperature`, `top_p`). |
| [`google_agent/`](google_agent/agent.py) | `gemini-3.5-flash` | Uses ADK's built-in `google_search` tool for live web search. |
| [`tavily_search_agent/`](tavily_search_agent/agent.py) | `gemini-3.5-flash` | Wraps LangChain's `TavilySearch` (`langchain-tavily`) using ADK's `LangchainTool`. |
| [`world_clock_agent/`](world_clock_agent/agent.py) | `gemini-3.5-flash` | Custom function tool (`get_current_time`) converting IANA timezones via `zoneinfo`. |
| [`code_exec_agent/`](code_exec_agent/agent.py) | `gemini-3.5-flash` | Enables server-side Python execution with `BuiltInCodeExecutor`. |
| [`combined_tool_agent/`](combined_tool_agent/agent.py) | `gemini-3.5-flash` | Combines `google_search`, `TavilySearch`, `get_current_time`, and `BuiltInCodeExecutor` in one agent. |

### 2. Structured Outputs & Multi-Agent Pipelines

- **[`structured_output_agent/`](structured_output_agent/agent.py)**: Defines a Pydantic `Enquiry` model (`name`, `email`, `interested_in`, `budget_inr`) and configures `output_schema=Enquiry` and `output_key="enquiry"` to extract structured student enquiry data without guessing missing fields.
- **[`enquiry_pipeline_agent/`](enquiry_pipeline_agent/agent.py)**: Extends `structured_output_agent` into a 4-stage `SequentialAgent` + `ParallelAgent` + `LoopAgent` workflow with lifecycle callbacks and plugin telemetry:
  1. `extractor_agent` extracts the `Enquiry` Pydantic model into `enquiry` session state, guarded by a `before_model_callback` (`sanitize_and_guard_input`) that masks 10–16 digit phone/card numbers and short-circuits blank inputs.
  2. `research_parallel` (`ParallelAgent`) concurrently runs `pricing_agent` (`calculate_pricing_plan` → `pricing_plan`) and `curriculum_agent` (`lookup_curriculum_and_faqs` → `curriculum_notes`), using a `before_tool_callback` (`normalize_course_args`) to normalize course names.
  3. `refinement_loop` (`LoopAgent`, `max_iterations=3`) tracks pass counts via `before_agent_callback` (`track_loop_iteration`) and alternates between `advisor_agent` (`proposal`) and `reviewer_agent` (calls `approve_proposal` with `ToolContext` to set `proposal_approved=True` and exit the loop, or writes `review_feedback`).
  4. `final_formatter_agent` uses a dynamic `InstructionProvider` (`build_formatter_instruction`) to present the approved reply or surface a `NEEDS HUMAN REVIEW` warning if `max_iterations` is hit without approval. Includes [`plugins.py`](enquiry_pipeline_agent/plugins.py) (`PipelineTelemetryPlugin`), [`run_pipeline.py`](enquiry_pipeline_agent/run_pipeline.py), and an ADK evaluation suite in [`evals/`](enquiry_pipeline_agent/evals/enquiry_pipeline.test.json) + [`run_eval.py`](enquiry_pipeline_agent/run_eval.py).

- **[`support_coordinator_agent/`](support_coordinator_agent/agent.py)**: Demonstrates LLM-driven multi-agent routing and delegation with both ADK delegation primitives in one support-desk workflow:
  - **Call-and-return (`AgentTool`)**: `support_coordinator` wraps `policy_lookup_agent` (`lookup_policy`) inside `AgentTool` to answer policy questions (`refunds`, `sla`, `security`, `upgrades`) directly without relinquishing conversation control.
  - **Handoff (`sub_agents` + `transfer_to_agent`)**: Routes order/refund tasks (`get_order_details`, `initiate_refund`) to `billing_specialist` and outages/diagnostics/ticketing (`check_service_status`, `run_diagnostics`, `create_support_ticket`) to `technical_specialist`, with `disallow_transfer_to_peers=True` to enforce hub-and-spoke routing back through `support_coordinator`. Includes [`run_demo.py`](support_coordinator_agent/run_demo.py) and offline tests in [`test_agent.py`](support_coordinator_agent/test_agent.py).

### 3. MCP Integrations

- **[`mcp_agent/`](mcp_agent/agent.py)** (`github_publisher`):
  - Connects to `@modelcontextprotocol/server-filesystem` over stdio, scoped to [`mcp_agent/files/`](mcp_agent/files/).
  - Connects to GitHub's remote MCP server (`https://api.githubcopilot.com/mcp/`) via `StreamableHTTPConnectionParams` using `GITHUB_TOKEN`.

- **[`coding_agent/`](coding_agent/agent.py)**:
  - **Filesystem MCP**: Scoped to `WORKSPACE_DIR` (defaults to `coding_agent/workspace/`) for listing, reading, creating, and editing files.
  - **Safe Shell MCP** ([`coding_agent/servers/shell_server.py`](coding_agent/servers/shell_server.py)): Custom stdio MCP server that runs commands with `shell=False` and strict allowlisting:
    - Allowed programs: `python`, `pytest`, `pip`, `git` (blocks `git push/remote/config/reset/clean/rebase`, `pip uninstall/download`, pipes, redirects, and chaining).
    - Background FastAPI/Uvicorn lifecycle tools (`start_server`, `stop_server`, `server_logs`, `check_url`) serving on `http://127.0.0.1:8001` (leaving port `8000` free for `adk web`).
    - Approval policy (`shell_needs_confirmation`): auto-approves `pytest`, `python -m pytest`, `git status`, `git diff`, and `git log`; prompts for other commands and server starts.
  - **GitHub MCP (optional)**: Enabled when `GITHUB_PAT` is set—splits tools into auto-approved read tools and confirmation-gated write tools (`create_repository`, `create_branch`, `push_files`, `create_pull_request`, `add_issue_comment`).

### 4. ADK Internals: Runners & Sessions

- **[`session_runner_demo/`](session_runner_demo/run_agent.py)**: Demonstrates creating sessions and running turns programmatically with `Runner` and `InMemorySessionService`, illustrating context retention within a session and isolation across separate sessions.
- **[`runner_chatbot_demo/`](runner_chatbot_demo/app.py)**: A multi-chat Streamlit app backed by [`chat_service.py`](runner_chatbot_demo/chat_service.py) using `Runner` + `DatabaseSessionService` (`sqlite+aiosqlite:///./sessions.db`) to persist conversations, auto-generate chat titles from the first message, and switch between past chats.

---

## Prerequisites

- **Python 3.12+**
- **Node.js & `npx`** (required for `@modelcontextprotocol/server-filesystem` in `mcp_agent` and `coding_agent`)

Key Python dependencies used across the modules:

```bash
pip install google-adk python-dotenv litellm langchain-tavily pydantic mcp streamlit aiosqlite fastapi uvicorn
```

---

## Configuration

Each agent directory loads its own `.env` file (automatically handled by `adk web` / `adk run`, or via `load_dotenv(...)` in standalone scripts). Set the keys needed for the agent you want to run:

| Variable | Used By | Purpose |
| :--- | :--- | :--- |
| `GOOGLE_API_KEY` | Gemini-based agents | Google Gemini API authentication |
| `GOOGLE_GENAI_USE_ENTERPRISE` | All agents | Set `FALSE` for Google AI Studio or configure for enterprise/Vertex |
| `OPENAI_API_KEY` | `ansh_bot` | OpenAI access via `LiteLlm` |
| `TAVILY_API_KEY` | `tavily_search_agent`, `combined_tool_agent` | Tavily web search API |
| `GITHUB_TOKEN` | `mcp_agent` | GitHub MCP server bearer token |
| `GITHUB_PAT` | `coding_agent` (optional) | Enables GitHub read/write MCP tools |
| `WORKSPACE_DIR` | `coding_agent` (optional) | Custom workspace path (defaults to `coding_agent/workspace`) |

---

## Running the Projects

Activate your virtual environment first:

```bash
source .venv/bin/activate
```

### Run ADK Agents

From the repository root, launch the ADK web interface and pick any agent from the dropdown:

```bash
adk web
```

Or run a specific agent directly in the terminal:

```bash
adk run google_agent
```

### Run the Support Coordinator Demo & Offline Tests

```bash
python -m unittest -v support_coordinator_agent/test_agent.py
python support_coordinator_agent/run_demo.py
```

### Run the Multi-Agent Enquiry Pipeline

```bash
python enquiry_pipeline_agent/run_pipeline.py
```

Run its evaluation suite (offline schema/callback checks, live `run_eval.py`, or `adk eval` if `google-adk[eval]` is installed):

```bash
python enquiry_pipeline_agent/run_eval.py --offline
python enquiry_pipeline_agent/run_eval.py --case tight_budget_two_courses
python enquiry_pipeline_agent/run_eval.py
```

### Run the Session Runner Demo

```bash
cd session_runner_demo
python run_agent.py
```

### Run the Persistent Streamlit Chatbot

```bash
cd runner_chatbot_demo
streamlit run app.py
```

### Test the Safe-Shell MCP Server Directly

```bash
python coding_agent/servers/shell_server.py --root /absolute/path/to/coding_agent/workspace
```
