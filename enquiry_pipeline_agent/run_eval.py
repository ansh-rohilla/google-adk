import argparse
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv
from google.adk.evaluation import AgentEvaluator
from google.adk.evaluation.eval_case import IntermediateData, Invocation
from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_metrics import EvalMetric, EvalStatus, ToolTrajectoryCriterion
from google.adk.evaluation.eval_set import EvalSet
from google.adk.evaluation.trajectory_evaluator import TrajectoryEvaluator
from google.adk.models.llm_request import LlmRequest
from google.genai import types

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent / "evals"
EVAL_SET_PATH = EVAL_DIR / "enquiry_pipeline.test.json"
EVAL_CONFIG_PATH = EVAL_DIR / "test_config.json"

load_dotenv(Path(__file__).resolve().parent / ".env")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def run_offline_checks() -> None:
    """Validate eval schemas, callbacks, fallback logic, and ADK TrajectoryEvaluator."""
    from enquiry_pipeline_agent.agent import (
        approve_proposal,
        build_formatter_instruction,
        calculate_pricing_plan,
        lookup_curriculum_and_faqs,
        normalize_course_args,
        sanitize_and_guard_input,
        track_loop_iteration,
    )
    from enquiry_pipeline_agent.plugins import PipelineTelemetryPlugin

    # 1. Validate ADK EvalConfig and EvalSet JSON schemas
    eval_config = EvalConfig.model_validate_json(EVAL_CONFIG_PATH.read_text(encoding="utf-8"))
    eval_set = EvalSet.model_validate_json(EVAL_SET_PATH.read_text(encoding="utf-8"))
    assert len(eval_set.eval_cases) == 4
    assert AgentEvaluator.find_config_for_test_file(str(EVAL_SET_PATH)).criteria == eval_config.criteria

    # 2. Verify TrajectoryEvaluator ANY_ORDER matching against parallel tool calls
    criterion = ToolTrajectoryCriterion(threshold=1.0, match_type="ANY_ORDER", ignore_args=True)
    evaluator = TrajectoryEvaluator(
        eval_metric=EvalMetric(
            metric_name="tool_trajectory_avg_score",
            threshold=1.0,
            criterion=criterion,
        )
    )
    actual_inv = Invocation(
        user_content=types.Content(role="user", parts=[types.Part(text="test")]),
        intermediate_data=IntermediateData(
            tool_uses=[
                types.FunctionCall(name="lookup_curriculum_and_faqs", args={"course_name": "MLOps"}),
                types.FunctionCall(name="calculate_pricing_plan", args={"courses": ["GenAI", "MLOps"]}),
                types.FunctionCall(name="lookup_curriculum_and_faqs", args={"course_name": "GenAI"}),
                types.FunctionCall(name="approve_proposal", args={"approval_note": "ok"}),
            ]
        ),
    )
    result = evaluator.evaluate_invocations(
        actual_invocations=[actual_inv],
        expected_invocations=[eval_set.eval_cases[0].conversation[0]],
    )
    assert result.overall_eval_status == EvalStatus.PASSED, f"Trajectory check failed: {result}"

    # 3. Verify callbacks, catalog tools, loop tracking, and human-review fallback
    ctx = SimpleNamespace(state={})
    req = LlmRequest(
        contents=[types.Content(role="user", parts=[types.Part(text="Call 9876543210, budget 20000")])]
    )
    assert sanitize_and_guard_input(ctx, req) is None
    assert req.contents[0].parts[0].text == "Call [REDACTED_NUMBER], budget 20000"
    assert ctx.state["pii_redacted"] is True

    blank_req = LlmRequest(contents=[types.Content(role="user", parts=[types.Part(text="   ")])])
    blank_resp = sanitize_and_guard_input(SimpleNamespace(state={}), blank_req)
    assert blank_resp is not None and '"Other"' in blank_resp.content.parts[0].text

    args = {"courses": ["ds", "genai"]}
    normalize_course_args(None, args, ctx)
    assert args["courses"] == ["Data Science", "GenAI"]

    pricing = calculate_pricing_plan(args["courses"], budget_inr=50000)
    assert pricing["final_total_inr"] == 34200 and pricing["within_budget"] is True
    assert lookup_curriculum_and_faqs("Deep Learning")["duration_weeks"] == 12

    loop_ctx = SimpleNamespace(state={}, actions=SimpleNamespace(escalate=False, skip_summarization=False))
    track_loop_iteration(loop_ctx)
    unapproved = build_formatter_instruction(
        SimpleNamespace(state={**loop_ctx.state, "loop_iteration": 3, "review_feedback": "Fix email", "proposal": "Draft"})
    )
    assert "NEEDS HUMAN REVIEW" in unapproved

    approve_proposal("All criteria met", loop_ctx)
    approved = build_formatter_instruction(SimpleNamespace(state={**loop_ctx.state, "proposal": "Final"}))
    assert "approved after 1 review pass" in approved

    assert PipelineTelemetryPlugin().summary()["llm_calls"] == 0
    print(f"Offline checks passed ({len(eval_set.eval_cases)} eval cases validated).")


async def run_live_eval() -> None:
    """Run ADK AgentEvaluator against the live Gemini model."""
    await AgentEvaluator.evaluate(
        agent_module="enquiry_pipeline_agent",
        eval_dataset_file_path_or_dir=str(EVAL_SET_PATH),
        num_runs=1,
        print_detailed_results=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline or live ADK evaluations.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Validate eval schemas, trajectory matching, callbacks, and fallback logic without API calls.",
    )
    args = parser.parse_args()

    if args.offline:
        run_offline_checks()
    else:
        asyncio.run(run_live_eval())


if __name__ == "__main__":
    main()
