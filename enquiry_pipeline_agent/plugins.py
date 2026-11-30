from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext


class PipelineTelemetryPlugin(BasePlugin):
    """Collects agent runs, LLM calls, tool invocations, and token usage via Runner."""

    def __init__(self, name: str = "pipeline_telemetry") -> None:
        super().__init__(name=name)
        self.agent_runs: list[str] = []
        self.llm_calls: int = 0
        self.tool_calls: list[str] = []
        self.prompt_tokens: int = 0
        self.output_tokens: int = 0

    async def before_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> None:
        self.agent_runs.append(agent.name)

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> None:
        self.llm_calls += 1

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> None:
        usage = llm_response.usage_metadata
        if usage:
            self.prompt_tokens += usage.prompt_token_count or 0
            self.output_tokens += usage.candidates_token_count or 0

    async def before_tool_callback(
        self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext
    ) -> None:
        self.tool_calls.append(tool.name)

    def summary(self) -> dict[str, Any]:
        return {
            "agent_runs": self.agent_runs,
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
        }
