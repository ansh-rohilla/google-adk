import asyncio
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agent import root_agent
from plugins import PipelineTelemetryPlugin

APP_NAME = "enquiry_pipeline"
USER_ID = "student_demo"


async def main() -> None:
    session_service = InMemorySessionService()
    telemetry = PipelineTelemetryPlugin()
    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service,
        plugins=[telemetry],
    )

    session = await session_service.create_session(app_name=APP_NAME, user_id=USER_ID)

    sample_message = (
        "Hi, I am Priya Sharma (call me on 9876543210). I want to learn GenAI and MLOps. "
        "My total budget is around 20k right now."
    )
    print(f"User: {sample_message}\n", flush=True)

    content = types.Content(role="user", parts=[types.Part(text=sample_message)])

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session.id,
        new_message=content,
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.function_call:
                    print(
                        f"[{event.author}] -> tool call: {part.function_call.name}({part.function_call.args})",
                        flush=True,
                    )
                elif part.text and part.text.strip():
                    print(f"\n--- [{event.author}] ---\n{part.text.strip()}", flush=True)

    updated_session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session.id,
    )
    print("\n=== Final Session State Keys ===", flush=True)
    for key, value in updated_session.state.items():
        print(f"- {key}: {repr(value)[:140]}", flush=True)

    print("\n=== Pipeline Telemetry ===", flush=True)
    for key, value in telemetry.summary().items():
        print(f"- {key}: {value}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
