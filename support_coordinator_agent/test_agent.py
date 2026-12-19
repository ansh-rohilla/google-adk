import sys
import unittest
from collections.abc import AsyncGenerator
from pathlib import Path
from types import SimpleNamespace

from google.adk.agents import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.agent_tool import AgentTool
from google.genai import types

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from support_coordinator_agent.agent import (  # noqa: E402
    billing_specialist,
    check_service_status,
    create_support_ticket,
    get_order_details,
    initiate_refund,
    lookup_policy,
    policy_lookup_agent,
    root_agent,
    run_diagnostics,
    technical_specialist,
)


class ScriptedLlm(BaseLlm):
    """Deterministic scripted LLM for testing ADK Runner routing and tools offline."""

    model: str = "scripted-test-model"
    responses: list[types.Content]

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        del llm_request, stream
        content = self.responses.pop(0)
        yield LlmResponse(content=content, partial=False)


def _fn_call(name: str, args: dict) -> types.Content:
    return types.Content(
        role="model",
        parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))],
    )


def _text(text: str) -> types.Content:
    return types.Content(role="model", parts=[types.Part(text=text)])


class SupportToolsTests(unittest.TestCase):
    def test_lookup_policy_exact_partial_and_unknown(self) -> None:
        exact = lookup_policy("refunds")
        self.assertEqual(exact["status"], "success")
        self.assertEqual(exact["topic"], "refunds")

        partial = lookup_policy("Money-Back")
        self.assertEqual(partial["status"], "success")
        self.assertEqual(partial["topic"], "refunds")

        missing = lookup_policy("crypto")
        self.assertEqual(missing["status"], "error")
        self.assertIn("Available topics", missing["error_message"])

    def test_order_details_and_refund_lifecycle(self) -> None:
        ctx = SimpleNamespace(state={})

        eligible = get_order_details("ord-1001", ctx)
        self.assertEqual(eligible["status"], "success")
        self.assertTrue(eligible["order"]["refund_eligible"])

        refund = initiate_refund("ORD-1001", "Switching to annual", ctx)
        self.assertEqual(refund["status"], "success")
        self.assertEqual(refund["refund_reference"], "REF-1001")
        self.assertIn("ORD-1001", ctx.state["refunded_orders"])

        # Re-checking order reflects session-scoped refund without mutating global DB
        after = get_order_details("ORD-1001", ctx)
        self.assertEqual(after["order"]["status"], "refunded")
        self.assertFalse(after["order"]["refund_eligible"])

        duplicate = initiate_refund("ORD-1001", "Retry", ctx)
        self.assertEqual(duplicate["status"], "error")

        # Separate session remains unaffected
        fresh_ctx = SimpleNamespace(state={})
        fresh_check = get_order_details("ORD-1001", fresh_ctx)
        self.assertEqual(fresh_check["order"]["status"], "paid")

        expired = initiate_refund("ORD-1002", "Too late", fresh_ctx)
        self.assertEqual(expired["status"], "error")
        self.assertIn("30-day", expired["error_message"])

    def test_service_diagnostics_and_tickets(self) -> None:
        status = check_service_status("billing-webhooks")
        self.assertEqual(status["status"], "success")
        self.assertEqual(status["health"], "degraded")
        self.assertEqual(status["p95_latency_ms"], 890)

        diag = run_diagnostics("acct-42", "502 webhook failures")
        self.assertEqual(diag["status"], "success")
        self.assertEqual(diag["recommended_service"], "billing-webhooks")

        ctx = SimpleNamespace(state={})
        bad_ticket = create_support_ticket("acct-42", "Webhooks failing", "urgent", ctx)
        self.assertEqual(bad_ticket["status"], "error")

        t1 = create_support_ticket("acct-42", "Webhooks failing", "high", ctx)
        t2 = create_support_ticket("acct-42", "Follow-up", "medium", ctx)
        self.assertEqual(t1["ticket_id"], "TKT-101")
        self.assertEqual(t2["ticket_id"], "TKT-102")
        self.assertEqual(len(ctx.state["support_tickets"]), 2)


class AgentHierarchyAndRunnerTests(unittest.IsolatedAsyncioTestCase):
    def test_agent_wiring_and_transfer_guards(self) -> None:
        self.assertEqual(root_agent.name, "support_coordinator")

        agent_tools = [t for t in root_agent.tools if isinstance(t, AgentTool)]
        self.assertEqual(len(agent_tools), 1)
        self.assertIs(agent_tools[0].agent, policy_lookup_agent)

        sub_names = [a.name for a in root_agent.sub_agents]
        self.assertEqual(sub_names, ["billing_specialist", "technical_specialist"])

        for sub in (billing_specialist, technical_specialist):
            self.assertIs(sub.parent_agent, root_agent)
            self.assertTrue(sub.disallow_transfer_to_peers)
            self.assertFalse(sub.disallow_transfer_to_parent)

    async def test_offline_runner_agent_tool_and_transfer_flow(self) -> None:
        # Build an isolated copy of the agent graph backed by ScriptedLlm instances
        policy_llm = ScriptedLlm(
            responses=[
                _fn_call("lookup_policy", {"topic": "refunds"}),
                _text("Paid plans qualify for a full refund within 30 days."),
            ]
        )
        billing_llm = ScriptedLlm(
            responses=[
                _fn_call("get_order_details", {"order_id": "ORD-1001"}),
                _fn_call("initiate_refund", {"order_id": "ORD-1001", "reason": "Switching plans"}),
                _text("Order ORD-1001 has been refunded (REF-1001)."),
                # Turn 3: user switches to technical issue -> billing transfers back to coordinator
                _fn_call("transfer_to_agent", {"agent_name": "support_coordinator"}),
            ]
        )
        tech_llm = ScriptedLlm(
            responses=[
                _fn_call("run_diagnostics", {"account_id": "ACCT-42", "symptom": "502 webhooks"}),
                _fn_call(
                    "create_support_ticket",
                    {
                        "account_id": "ACCT-42",
                        "summary": "Webhook delivery 502 errors",
                        "severity": "high",
                    },
                ),
                _text("Created ticket TKT-101 for billing-webhooks degradation."),
            ]
        )
        coord_llm = ScriptedLlm(
            responses=[
                # Turn 1: coordinator calls AgentTool(policy_lookup_agent)
                _fn_call("policy_lookup_agent", {"request": "What is the refund policy?"}),
                _text("Our 30-day policy covers full refunds on eligible paid plans."),
                # Turn 2: coordinator transfers control to billing_specialist
                _fn_call("transfer_to_agent", {"agent_name": "billing_specialist"}),
                # Turn 3: coordinator receives control back and transfers to technical_specialist
                _fn_call("transfer_to_agent", {"agent_name": "technical_specialist"}),
            ]
        )

        test_policy = LlmAgent(
            model=policy_llm,
            name="policy_lookup_agent",
            description=policy_lookup_agent.description,
            instruction=policy_lookup_agent.instruction,
            tools=[lookup_policy],
        )
        test_billing = LlmAgent(
            model=billing_llm,
            name="billing_specialist",
            description=billing_specialist.description,
            instruction=billing_specialist.instruction,
            tools=[get_order_details, initiate_refund],
            disallow_transfer_to_peers=True,
        )
        test_tech = LlmAgent(
            model=tech_llm,
            name="technical_specialist",
            description=technical_specialist.description,
            instruction=technical_specialist.instruction,
            tools=[check_service_status, run_diagnostics, create_support_ticket],
            disallow_transfer_to_peers=True,
        )
        test_root = LlmAgent(
            model=coord_llm,
            name="support_coordinator",
            description=root_agent.description,
            instruction=root_agent.instruction,
            tools=[AgentTool(agent=test_policy)],
            sub_agents=[test_billing, test_tech],
        )

        session_service = InMemorySessionService()
        runner = Runner(agent=test_root, app_name="test_app", session_service=session_service)
        session = await session_service.create_session(app_name="test_app", user_id="u1")

        # Turn 1: policy question answered by coordinator via AgentTool
        authors_t1 = []
        final_t1 = ""
        async for event in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=types.Content(role="user", parts=[types.Part(text="Refund policy?")]),
        ):
            authors_t1.append(event.author)
            if event.is_final_response() and event.content and event.content.parts:
                final_t1 = event.content.parts[0].text or ""

        self.assertTrue(all(author == "support_coordinator" for author in authors_t1))
        self.assertIn("30-day", final_t1)

        # Turn 2: refund request transferred to billing_specialist
        authors_t2 = []
        final_t2 = ""
        async for event in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=types.Content(role="user", parts=[types.Part(text="Refund ORD-1001")]),
        ):
            authors_t2.append(event.author)
            if event.is_final_response() and event.content and event.content.parts:
                final_t2 = event.content.parts[0].text or ""

        self.assertIn("billing_specialist", authors_t2)
        self.assertIn("REF-1001", final_t2)

        # Turn 3: billing_specialist hands back to coordinator -> technical_specialist
        authors_t3 = []
        final_t3 = ""
        async for event in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=types.Content(
                role="user", parts=[types.Part(text="Diagnose ACCT-42 webhook errors")]
            ),
        ):
            authors_t3.append(event.author)
            if event.is_final_response() and event.content and event.content.parts:
                final_t3 = event.content.parts[0].text or ""

        self.assertIn("billing_specialist", authors_t3)
        self.assertIn("support_coordinator", authors_t3)
        self.assertIn("technical_specialist", authors_t3)
        self.assertIn("TKT-101", final_t3)

        updated = await session_service.get_session(
            app_name="test_app", user_id="u1", session_id=session.id
        )
        self.assertIn("ORD-1001", updated.state.get("refunded_orders", {}))
        self.assertEqual(len(updated.state.get("support_tickets", [])), 1)
        self.assertEqual(updated.state["support_tickets"][0]["ticket_id"], "TKT-101")


if __name__ == "__main__":
    unittest.main()
