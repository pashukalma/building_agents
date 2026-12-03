''' 
Enterprise Search

The code defines Google ADK application using the Google ADK library. It specifically uses a VSearchAgent which is designed to answer questions by searching a specified Vertex AI Search datastore. Code initializes a VSearchAgent, model to use gemini-2.5-flash and the Vertex AI Search datastore. It then sets up a Runner for the agent, using an InMemorySessionService to manage conversation history. An asynchronous function call is defined to interact with the agent. The function takes a query, constructs a message content object, and calls the runner’s async method to send the query to the agent. 
'''
import asyncio
from google.genai import types
from google.adk import agents
from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import google_search
import os

# Configuration 
# os.environ["GOOGLE_API_KEY"] = "YOUR_API_KEY"
os.environ["DATASTORE_ID"] = "YOUR_DATASTORE_ID"
DATASTORE_ID = os.environ.get("DATASTORE_ID")

# Application Constants 
APP_NAME = "vsearch_app"
USER_ID = "user_123"  # Example User ID
SESSION_ID = "session_456" # Example Session ID

# Define the agent with vertex AI Search capabilities using the LlmAgent class
vsearch_agent = LlmAgent(
    name="q2_strategy_vsearch_agent",
    description="Answers questions about Q2 strategy documents using Vertex AI Search.",
    model="gemini-2.5-flash-exp",
    instruction="Use your search tools to answer questions about the strategy documents.",
    # Note: Depending on the ADK version, you pass datastore_id or bind vertex_ai_search tool
    tools=[google_search] # Fallback to google_search or direct tool usage
)

# Runner and Session Initialization 
runner = Runner(
    agent=vsearch_agent,
    app_name=APP_NAME,
    session_service=InMemorySessionService(),
)

# Agent Invocation Logic 
async def call_vsearch_agent_async(query: str):
    """Initializes a session and streams the agent’s response."""
    print(f"User: {query}")
    print("Agent: ", end="", flush=True)

    try:
        # Construct the message content correctly
        content = types.Content(role='user', parts=[types.Part(text=query)])

        # Process events as they arrive from the asynchronous runner
        async for event in runner.run_async(user_id=USER_ID, session_id=SESSION_ID, new_message=content):
            # For token-by-token streaming of the response text
            if hasattr(event, 'content_part_delta') and event.content_part_delta:
                print(event.content_part_delta.text, end="", flush=True)

            # Process the final response and its associated metadata
            if event.is_final_response():
                print() # Newline after the streaming response
            if hasattr(event, 'grounding_metadata') and event.grounding_metadata:
                print(f" (Source Attributions: {len(event.grounding_metadata.grounding_attributions)} sources found)")
            else:
                print(" (No grounding metadata found)")
                print("-" * 30)

    except Exception as e:
        print(f"\nAn error occurred: {e}")
        print("Please ensure your datastore ID is correct and that the service account has the necessary permissions.")
        print("-" * 30)


async def run_vsearch_example():
    # Replace with a question relevant to YOUR datastore content
    await call_vsearch_agent_async("Summarize the main points about the Q2 strategy document.")
    await call_vsearch_agent_async("What safety procedures are mentioned for lab X?")

if __name__ == "__main__":
    if not DATASTORE_ID or DATASTORE_ID == "YOUR_DATASTORE_ID":
        print("Warning: DATASTORE_ID environment variable is not set to a valid ID. Please configure it to test Grounding.")
    else:
        import nest_asyncio
        nest_asyncio.apply()
        await run_vsearch_example()