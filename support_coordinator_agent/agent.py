from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.tools import ToolContext
from google.adk.tools.agent_tool import AgentTool

MODEL = "gemini-3.5-flash"

# ---------------------------------------------------------------------------
# Reference Data (In-Memory Demo Stores)
# ---------------------------------------------------------------------------

POLICY_DOCS: dict[str, dict[str, str]] = {
    "refunds": {
        "title": "30-Day Money-Back Refund Policy",
        "summary": (
            "Paid subscriptions are eligible for a full refund within 30 days of purchase "
            "if no prior refund was issued for the same order."
        ),
        "exceptions": "Enterprise custom contracts and purchases older than 30 days require manual review.",
    },
    "sla": {
        "title": "Service Level Agreement (SLA)",
        "summary": (
            "Pro and Enterprise plans carry a 99.9% monthly uptime SLA. "
            "Degraded or down core services qualify for automated incident tickets."
        ),
        "exceptions": "Scheduled maintenance announced 48 hours in advance is excluded from SLA credits.",
    },
    "security": {
        "title": "Data Security & Compliance",
        "summary": (
            "All customer traffic uses TLS 1.3 in transit and AES-256 encryption at rest. "
            "SOC 2 Type II reports are available for Pro and Enterprise accounts."
        ),
        "exceptions": "Self-managed webhook endpoints are secured by HMAC signatures configured by the customer.",
    },
    "upgrades": {
        "title": "Plan Upgrades & Proration",
        "summary": (
            "Upgrades take effect immediately and are prorated to the remaining days in the billing cycle. "
            "Downgrades apply at the start of the next billing cycle."
        ),
        "exceptions": "Annual plan downgrades do not generate mid-cycle cash refunds.",
    },
}

ORDERS_DB: dict[str, dict[str, object]] = {
    "ORD-1001": {
        "order_id": "ORD-1001",
        "account_id": "ACCT-42",
        "customer": "Aarav Mehta",
        "plan": "Pro Monthly",
        "amount_usd": 49,
        "days_since_purchase": 9,
        "status": "paid",
    },
    "ORD-1002": {
        "order_id": "ORD-1002",
        "account_id": "ACCT-77",
        "customer": "Neha Kapoor",
        "plan": "Team Annual",
        "amount_usd": 480,
        "days_since_purchase": 45,
        "status": "paid",
    },
    "ORD-1003": {
        "order_id": "ORD-1003",
        "account_id": "ACCT-19",
        "customer": "Rohan Verma",
        "plan": "Starter Monthly",
        "amount_usd": 19,
        "days_since_purchase": 3,
        "status": "refunded",
    },
}

SERVICE_HEALTH: dict[str, dict[str, object]] = {
    "api-gateway": {
        "health": "operational",
        "p95_latency_ms": 42,
        "region": "us-central1",
        "incident": None,
    },
    "auth-service": {
        "health": "operational",
        "p95_latency_ms": 28,
        "region": "global",
        "incident": None,
    },
    "billing-webhooks": {
        "health": "degraded",
        "p95_latency_ms": 890,
        "region": "eu-west1",
        "incident": "Elevated 502 retry queue on webhook delivery since 09:15 UTC.",
    },
    "edge-cdn": {
        "health": "operational",
        "p95_latency_ms": 14,
        "region": "global",
        "incident": None,
    },
}

ACCOUNT_DIAGNOSTICS: dict[str, dict[str, object]] = {
    "ACCT-42": {
        "tier": "Pro",
        "recent_5xx_count": 0,
        "webhook_failures_last_hour": 14,
        "recommended_service": "billing-webhooks",
    },
    "ACCT-77": {
        "tier": "Team",
        "recent_5xx_count": 2,
        "webhook_failures_last_hour": 0,
        "recommended_service": "api-gateway",
    },
}

VALID_SEVERITIES = ("low", "medium", "high", "critical")


# ---------------------------------------------------------------------------
# Specialist Tools
# ---------------------------------------------------------------------------


def lookup_policy(topic: str) -> dict:
    """Look up official company policy details for a topic.

    Args:
        topic: Policy topic such as "refunds", "sla", "security", or "upgrades".

    Returns:
        A dict with "status" ("success" or "error") and policy details.
    """
    normalized = topic.strip().lower()
    if normalized in POLICY_DOCS:
        return {"status": "success", "topic": normalized, **POLICY_DOCS[normalized]}

    for key, doc in POLICY_DOCS.items():
        if normalized and (normalized in key or key in normalized or normalized in doc["title"].lower()):
            return {"status": "success", "topic": key, **doc}

    return {
        "status": "error",
        "error_message": f"Unknown policy topic '{topic}'. Available topics: {list(POLICY_DOCS)}.",
    }


def get_order_details(order_id: str, tool_context: ToolContext) -> dict:
    """Retrieve order status, plan, amount, and refund eligibility for an order ID.

    Args:
        order_id: Order identifier such as "ORD-1001".

    Returns:
        A dict containing order details and whether it is within the 30-day refund window.
    """
    normalized_id = order_id.strip().upper()
    order = ORDERS_DB.get(normalized_id)
    if not order:
        return {
            "status": "error",
            "error_message": f"Order '{order_id}' not found. Known demo orders: {list(ORDERS_DB)}.",
        }

    refunded_orders = tool_context.state.get("refunded_orders", {})
    effective_status = "refunded" if normalized_id in refunded_orders else order["status"]
    within_window = int(order["days_since_purchase"]) <= 30

    return {
        "status": "success",
        "order": {
            **order,
            "status": effective_status,
            "within_30_day_window": within_window,
            "refund_eligible": effective_status == "paid" and within_window,
        },
    }


def initiate_refund(order_id: str, reason: str, tool_context: ToolContext) -> dict:
    """Process a refund for an eligible paid order within the 30-day window.

    Args:
        order_id: Order identifier such as "ORD-1001".
        reason: Brief explanation provided by the customer.

    Returns:
        A dict confirming the refund or explaining why it cannot be processed automatically.
    """
    normalized_id = order_id.strip().upper()
    order = ORDERS_DB.get(normalized_id)
    if not order:
        return {
            "status": "error",
            "error_message": f"Order '{order_id}' not found. Known demo orders: {list(ORDERS_DB)}.",
        }

    refunded_orders = dict(tool_context.state.get("refunded_orders", {}))
    if order["status"] == "refunded" or normalized_id in refunded_orders:
        return {
            "status": "error",
            "error_message": f"Order '{normalized_id}' has already been refunded.",
        }

    days = int(order["days_since_purchase"])
    if days > 30:
        return {
            "status": "error",
            "error_message": (
                f"Order '{normalized_id}' is {days} days old, which exceeds the 30-day automated "
                "refund window and requires manual billing escalation."
            ),
        }

    record = {
        "order_id": normalized_id,
        "amount_usd": order["amount_usd"],
        "reason": reason.strip() or "Customer requested refund",
        "refund_reference": f"REF-{normalized_id.split('-')[-1]}",
    }
    refunded_orders[normalized_id] = record
    tool_context.state["refunded_orders"] = refunded_orders

    return {
        "status": "success",
        "message": f"Refund approved and queued for {normalized_id}.",
        **record,
    }


def check_service_status(service_name: str) -> dict:
    """Check current health, latency, and active incidents for a platform service.

    Args:
        service_name: Service name such as "api-gateway", "auth-service",
            "billing-webhooks", or "edge-cdn".

    Returns:
        A dict with current health telemetry or an error listing valid services.
    """
    normalized = service_name.strip().lower()
    service = SERVICE_HEALTH.get(normalized)
    if not service:
        return {
            "status": "error",
            "error_message": (
                f"Unknown service '{service_name}'. Known services: {list(SERVICE_HEALTH)}."
            ),
        }

    return {
        "status": "success",
        "service_name": normalized,
        **service,
    }


def run_diagnostics(account_id: str, symptom: str) -> dict:
    """Inspect recent error metrics and identify affected services for an account.

    Args:
        account_id: Customer account ID such as "ACCT-42".
        symptom: Short description of the technical symptom reported by the user.

    Returns:
        A dict with account telemetry and a recommended next diagnostic step.
    """
    normalized_id = account_id.strip().upper()
    telemetry = ACCOUNT_DIAGNOSTICS.get(normalized_id)
    if not telemetry:
        return {
            "status": "error",
            "error_message": (
                f"No diagnostic telemetry found for '{account_id}'. "
                f"Demo accounts: {list(ACCOUNT_DIAGNOSTICS)}."
            ),
        }

    recommended = str(telemetry["recommended_service"])
    return {
        "status": "success",
        "account_id": normalized_id,
        "symptom": symptom.strip(),
        **telemetry,
        "service_health": SERVICE_HEALTH.get(recommended, {}),
    }


def create_support_ticket(
    account_id: str,
    summary: str,
    severity: str,
    tool_context: ToolContext,
) -> dict:
    """Create an engineering support ticket in session state.

    Args:
        account_id: Customer account ID such as "ACCT-42".
        summary: Concise summary of the technical issue.
        severity: One of "low", "medium", "high", or "critical".

    Returns:
        A dict containing the created ticket details.
    """
    normalized_severity = severity.strip().lower()
    if normalized_severity not in VALID_SEVERITIES:
        return {
            "status": "error",
            "error_message": f"Invalid severity '{severity}'. Use one of: {list(VALID_SEVERITIES)}.",
        }

    tickets = list(tool_context.state.get("support_tickets", []))
    ticket = {
        "ticket_id": f"TKT-{101 + len(tickets)}",
        "account_id": account_id.strip().upper(),
        "summary": summary.strip(),
        "severity": normalized_severity,
        "status": "open",
    }
    tickets.append(ticket)
    tool_context.state["support_tickets"] = tickets

    return {"status": "success", **ticket}


# ---------------------------------------------------------------------------
# Agents: AgentTool Specialist + Transferable Sub-Agents + Coordinator
# ---------------------------------------------------------------------------

# Pattern 1: AgentTool (call-and-return specialist; coordinator retains control)
policy_lookup_agent = LlmAgent(
    model=MODEL,
    name="policy_lookup_agent",
    description=(
        "Answers general questions about company refund policies, SLAs, data security, "
        "and plan upgrades."
    ),
    instruction=(
        "You are a concise policy specialist. Always call `lookup_policy` to verify "
        "official policy terms before answering, and summarize the policy and any "
        "exceptions clearly in 2-4 sentences."
    ),
    tools=[lookup_policy],
)

# Pattern 2: sub_agents (LLM-driven delegation via transfer_to_agent)
billing_specialist = LlmAgent(
    model=MODEL,
    name="billing_specialist",
    description=(
        "Handles order lookups, billing status, and refund processing for specific order IDs."
    ),
    instruction=(
        "You are a billing and refunds specialist.\n"
        "- Use `get_order_details` to inspect an order before taking action.\n"
        "- Use `initiate_refund` when the customer requests a refund for an eligible order.\n"
        "- If an order is outside the 30-day window or already refunded, explain why clearly.\n"
        "- If the user asks about technical outages, diagnostics, or general non-billing topics, "
        "transfer back to `support_coordinator` so they can be routed properly."
    ),
    tools=[get_order_details, initiate_refund],
    disallow_transfer_to_peers=True,
)

technical_specialist = LlmAgent(
    model=MODEL,
    name="technical_specialist",
    description=(
        "Handles service outages, latency diagnostics, webhook/API errors, and support tickets."
    ),
    instruction=(
        "You are a technical support specialist.\n"
        "- Use `check_service_status` for service health questions and `run_diagnostics` when an "
        "account ID (e.g., ACCT-42) is provided.\n"
        "- Use `create_support_ticket` when you confirm a degraded service or ongoing account issue "
        "that needs engineering follow-up.\n"
        "- If the user switches to billing, orders, or refunds, transfer back to "
        "`support_coordinator`."
    ),
    tools=[check_service_status, run_diagnostics, create_support_ticket],
    disallow_transfer_to_peers=True,
)

root_agent = LlmAgent(
    model=MODEL,
    name="support_coordinator",
    description=(
        "Frontline support coordinator that answers general policy questions via AgentTool "
        "and transfers billing or technical requests to dedicated specialist sub-agents."
    ),
    instruction=(
        "You are the frontline support coordinator for a cloud SaaS platform.\n"
        "Route each request using the right delegation pattern:\n"
        "1. General policy questions (refund rules, SLA terms, security, upgrades): call the "
        "`policy_lookup_agent` tool yourself and answer the user directly.\n"
        "2. Specific orders, charges, or refund requests: transfer to `billing_specialist`.\n"
        "3. Service outages, latency, webhook/API errors, diagnostics, or support tickets: "
        "transfer to `technical_specialist`.\n"
        "Do not guess order statuses, policies, or service health from memory."
    ),
    tools=[AgentTool(agent=policy_lookup_agent)],
    sub_agents=[billing_specialist, technical_specialist],
)
