''' 
Google Search

Create and use a basic agent by Google ADK. The agent is designed for question answering utilizing Google Search as a tool. Google Search tool is a pre-built tool provided by ADK. An InMemorySessionService is initialized to manage sessions for the agent.
''' 

import os
from google.colab import userdata

# Configure Gemini API Key globally for the ADK components
try:
    google_api_key = userdata.get('GOOGLE_API_KEY')
    os.environ["GEMINI_API_KEY"] = google_api_key
    os.environ["GOOGLE_API_KEY"] = google_api_key
except Exception as e:
    print(f"Warning: Could not set API key from secrets: {e}")

from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import google_search
from google.genai import types
import nest_asyncio
import asyncio

# Define variables required for Session setup and Agent execution
APP_NAME="Google Search_agent"
USER_ID="user1234"
SESSION_ID="1234"

# Define Agent with access to search tool using a stable production model
root_agent = Agent(
    name="basic_search_agent",
    model="gemini-2.5-flash",
    description="Agent to answer questions using Google Search.",
    instruction="I can answer your questions by searching the internet. Just ask me anything!",
    tools=[google_search]
)

# Agent Interaction async (declared with async def)
async def call_agent(query):
    """ Helper function to call the agent with a query. """
    # Session and Runner
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID)

    runner = Runner(
        agent=root_agent, app_name=APP_NAME, session_service=session_service)

    content = types.Content(role='user', parts=[types.Part(text=query)])

    # Use run_async and async for because this is an async function
    async for event in runner.run_async(
        user_id=USER_ID, session_id=SESSION_ID, new_message=content):
        if event.is_final_response() and event.content is not None:
            if event.content.parts:
                final_response = event.content.parts[0].text
                print("Agent Response: ", final_response)
            else:
                print("Agent Response: No text parts returned.")

# Run the agent in Jupyter/Colab environment using nest_asyncio
nest_asyncio.apply()
if os.environ.get("GEMINI_API_KEY"):
    await call_agent("what is the latest ai news?")
else:
    print("Please set GOOGLE_API_KEY in your Colab Secrets to run the Google Search agent.")


import os, getpass
import asyncio
import nest_asyncio
from typing import List
from dotenv import load_dotenv
import logging
from google.adk.agents import Agent as ADKAgent, LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import google_search
from google.adk.code_executors import BuiltInCodeExecutor
from google.genai import types

# Define variables required for Session setup and Agent execution
APP_NAME="calculator"
USER_ID="user1234"
SESSION_ID="session_code_exec_async"

# Agent Definition - Updated model to gemini-2.5-flash to avoid 404 deprecation error
code_agent = LlmAgent(
    name="calculator_agent",
    model="gemini-2.5-flash",
    code_executor=BuiltInCodeExecutor(),
    instruction="""
        You are a calculator agent.
        When given a mathematical expression, write and execute Python code to calculate the result.
        Return only the final numerical result as plain text, without markdown or code blocks. """,
    description="Executes Python code to perform calculations.",
)

# Agent Interaction (Async)
async def call_agent_async(query):
    # Session and Runner
    session_service = InMemorySessionService()
    session = await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID)
    runner = Runner(agent=code_agent, app_name=APP_NAME, session_service=session_service)

    content = types.Content(role='user', parts=[types.Part(text=query)])
    print(f"\n--- Running Query: {query} ---")
    final_response_text = "No final text response captured."

    try:
        # Use run_async
        async for event in runner.run_async(user_id=USER_ID, session_id=SESSION_ID, new_message=content):
            print(f"Event ID: {event.id}, Author: {event.author}")

            # --- Check for specific parts FIRST ---
            if (event.content and event.content.parts
                    and event.is_final_response()):
                for part in event.content.parts:
                    # Iterate through all parts
                    if part.executable_code:
                        # Access the actual code string via.code
                        print(f"  Debug: Agent generated code:\n```python\n{part.executable_code.code}\n```")
                    elif part.code_execution_result:
                        # Access outcome and output correctly
                        print(f"  Debug: Code Execution Result: {part.code_execution_result.outcome} - Output:\n{part.code_execution_result.output}")
                    elif part.text and not part.text.isspace():
                        print(f"  Text: '{part.text.strip()}'")

            #--- Check for final response AFTER specific parts ---
            if event.content and event.content.parts:
                text_parts = [part.text for part in event.content.parts if part.text]
                final_result = "".join(text_parts)
                print(f"==> Final Agent Response: {final_result}")

    except Exception as e:
        print(f"ERROR during agent run: {e}")
        print("-" * 30)


 # Main async function to run the examples
async def main():
    await call_agent_async("Calculate the value of (5 + 7) * 3")
    await call_agent_async("What is 10 factorial?")

# Execute the main async function using the active event loop directly
if __name__ == "__main__":
    import nest_asyncio
    nest_asyncio.apply()
    await main()