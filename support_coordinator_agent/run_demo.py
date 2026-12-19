import asyncio
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agent import root_agent

APP_NAME = "support_coordinator_demo"
USER_ID = "demo_user"

DEMO_TURNS = [
    # Turn 1: General policy question -> coordinator uses AgentTool(policy_lookup_agent)
    "What is your refund policy before I ask about a specific order?",
    # Turn 2: Order refund request -> coordinator transfers to billing_specialist
    "Great, please check order ORD-1001 and refund it because we switched plans.",
    # Turn 3: Technical outage -> billing_specialist hands back to coordinator -> technical_specialist
    "Also, my account ACCT-42 is seeing webhook delivery errors. Can you diagnose it and open a high-severity ticket?",
]


async def main() -> None:
    """Run a multi-turn support session demonstrating AgentTool and sub-agent transfers."""
    session_service = InMemorySessionService()
    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service,
    )
    session = await session_service.create_session(app_name=APP_NAME, user_id=USER_ID)

    for turn_idx, message in enumerate(DEMO_TURNS, start=1):
        print(f"\n=== Turn {turn_idx} User ===\n{message}", flush=True)
        content = types.Content(role="user", parts=[types.Part(text=message)])

        async for event in runner.run_async(
            user_id=USER_ID,
            session_id=session.id,
            new_message=content,
        ):
            if not (event.content and event.content.parts):
                continue
            for part in event.content.parts:
                if part.function_call:
                    print(
                        f"  [{event.author}] -> call: {part.function_call.name}({part.function_call.args})",
                        flush=True,
                    )
                elif part.function_response:
                    print(
                        f"  [{event.author}] <- result: {part.function_response.name}",
                        flush=True,
                    )
                elif part.text and part.text.strip():
                    print(f"\n[{event.author}]:\n{part.text.strip()}", flush=True)

    final_session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session.id,
    )
    print("\n=== Final Session State ===", flush=True)
    for key, value in final_session.state.items():
        print(f"- {key}: {value}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
