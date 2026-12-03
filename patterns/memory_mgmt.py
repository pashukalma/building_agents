''' 
Memory Management 

Session Object in ADK
''' 
# Using InMemorySessionService
# This is suitable for local development and testing where data
# persistence across application restarts are not required.
from google.adk.sessions import InMemorySessionService
session_service = InMemorySessionService()

# Using DatabaseSessionService
# This is suitable for production or dev requiring persistent storage.
# Need to configure a database URL (e.g., for SQLite, PostgreSQL, etc.).
# Requires: pip install google-adk[sqlalchemy] and a database driver (e.g., psycopg2 for PostgreSQL)
from google.adk.sessions import DatabaseSessionService
# Using a local SQLite file: db_url = "sqlite:///./my_agent_data.db"
session_service = DatabaseSessionService(db_url=db_url)


# Using VertexAiSessionService is suitable for scalable production on GCP leveraging Vertex AI infrastructure for session management.
# Requires: pip install google-adk[vertexai] and GCP authentication
from google.adk.sessions import VertexAiSessionService

PROJECT_ID = "gcp-project-id" # Replace with your GCP project ID
LOCATION = "us-central1"

# The app_name used with this service should correspond to the Reasoning Engine ID or name
REASONING_ENGINE_APP_NAME = "projects/gcp-project-id/locations/us-central1/reasoningEngines/engine-id"

session_service = VertexAiSessionService(project=PROJECT_ID, location=LOCATION)
# When using this service, pass REASONING_ENGINE_APP_NAME to service methods:
# session_service.create_session(app_name=REASONING_ENGINE_APP_NAME, …)
# session_service.get_session(app_name=REASONING_ENGINE_APP_NAME, …)
# session_service.append_event(session, event, app_name=REASONING_ENGINE_APP_NAME)
# session_service.delete_session(app_name=REASONING_ENGINE_APP_NAME, …)


''' State ''' 
import time
import uuid
from google.adk.tools.tool_context import ToolContext
from google.adk.sessions import InMemorySessionService
from google.adk.agents.invocation_context import InvocationContext

# Define the Recommended Tool-Based Approach 
def log_user_login(tool_context: ToolContext) -> dict:
    """
    Updates the session state upon a user login event.
    This tool encapsulates all state changes related to a user login.
    Args:
        tool_context: Automatically provided by ADK, gives access to session state.
    Returns:
        A dictionary confirming the action was successful.
    """
    # Access the state directly through the provided context.
    state = tool_context.state

    # Get current values or defaults, then update the state.
    login_count = state.get("user:login_count", 0) + 1
    state["user:login_count"] = login_count
    state["task_status"] = "active"
    state["user:last_login_ts"] = time.time()
    state["temp:validation_needed"] = True

    print("State updated from within the `log_user_login` tool.")
    return {
        "status": "success",
        "message": f"User login tracked. Total logins: {login_count}."
    }

# Demonstration of Usage 
# Setup session
session_service = InMemorySessionService()
app_name = "state_app_tool"
user_id = "user3"
session_id = "session3"

session = await session_service.create_session(
    app_name=app_name,
    user_id=user_id,
    session_id=session_id,
    state={"user:login_count": 0, "task_status": "idle"}
)

print(f"Initial state: {session.state}")

# Simulate a tool call by creating a ToolContext manually with correct InvocationContext params
mock_context = ToolContext(
    invocation_context=InvocationContext(
        invocation_id=str(uuid.uuid4()),
        session=session,
        session_service=session_service
    )
)

# Execute the tool
log_user_login(mock_context)

# Check the updated state
# Pass the required keyword-only arguments to match the signature
updated_session = await session_service.get_session(
    app_name=app_name,
    user_id=user_id,
    session_id=session_id
)
print(f"State after tool execution: {updated_session.state}")


import time
import uuid
from google.adk.events import Event, EventActions
from google.adk.sessions import InMemorySessionService
from google.genai import types

# Corrected Approach using session_service.append_event 
async def log_user_login_correct(session_service, app_name, user_id, session_id):
    # 1. Retrieve the existing session to read values safely
    session = await session_service.get_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id
    )

    current_login_count = session.state.get("user:login_count", 0) + 1

    # 2. Build the explicit state_delta dictionary
    delta = {
        "user:login_count": current_login_count,
        "task_status": "active",
        "user:last_login_ts": time.time(),
        "temp:validation_needed": True
    }

    # 3. Encapsulate updates in an Event with EventActions and valid Content object
    state_event = Event(
        author="System",
        content=types.Content(parts=[types.Part(text="User login tracked via state delta event.")]),
        actions=EventActions(state_delta=delta)
    )

    # 4. Append the event to trigger safe state merging and service persistence
    await session_service.append_event(
        session=session,
        event=state_event
    )

    print("✅ State successfully updated and persisted via `append_event`!")

# Test Execution 
session_service = InMemorySessionService()
app_name = "state_app_corrected"
user_id = "user_correct_123"
session_id = str(uuid.uuid4())

# Create initial session
session = await session_service.create_session(
    app_name=app_name,
    user_id=user_id,
    session_id=session_id,
    state={"user:login_count": 0, "task_status": "idle"}
)

print(f"Initial state: {session.state}")

# Execute corrected login function
await log_user_login_correct(session_service, app_name, user_id, session_id)

# Fetch updated session from service to verify persistence
updated_session = await session_service.get_session(
    app_name=app_name,
    user_id=user_id,
    session_id=session_id
)
print(f"State after correct execution: {updated_session.state}")

''' 
Memory - Long-Term Knowledge with MemoryService
''' 
# Example: Using InMemoryMemoryService
# This is suitable for local development and testing where data
# persistence across application restarts is not required.
# Memory content is lost when the app stops.
from google.adk.memory import InMemoryMemoryService
memory_service = InMemoryMemoryService()

# Using VertexAiRAGMemoryService
from google.adk.memory import VertexAiRagMemoryService
