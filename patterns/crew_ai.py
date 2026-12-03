''' 
Planning (Crew AI)

Demonstrate and implementation of the Planner Pattern using Crew AI framework.
The pattern invloves an agent that first formulates a multi-step plan to address a complex query and then executes the plan sequentially
'''
import os
from crewai import Agent, Task, Crew, Process, LLM
from google.colab import userdata
import nest_asyncio

# Apply nest_asyncio to support asynchronous kickoff inside Colab
nest_asyncio.apply()

# Configure Gemini API Key and Version globally for CrewAI
try:
    google_api_key = userdata.get('GOOGLE_API_KEY')
    os.environ["GEMINI_API_KEY"] = google_api_key
    os.environ["GOOGLE_API_KEY"] = google_api_key
    os.environ["GEMINI_API_VERSION"] = "v1beta"
    os.environ["GOOGLE_API_VERSION"] = "v1beta"

    # Initialize Gemini LLM natively through CrewAI targeting the v1beta endpoint
    llm = LLM(
        model="gemini/gemini-2.5-flash",
        api_key=google_api_key,
        temperature=0,
        api_version="v1beta"
    )
    print("Gemini Model initialized natively for CrewAI.")
except Exception as e:
    print(f"Error initializing Gemini LLM: {e}")
    llm = None

# Define the planning & writing agent with Gemini
planner_writer_agent = Agent(
    role='Article Planner and Writer',
    goal='Plan and then write a concise, engaging summary on a specified topic.',
    backstory=(
        'You are an expert technical writer and content strategist. '
        'Your strength lies in creating a clear, actionable plan before writing, '
        'ensuring the final summary is both informative and easy to digest.'
    ),
    verbose=True,
    allow_delegation=False,
    llm=llm
)

topic = "The importance of Reinforcement Learning in AI"
high_level_task = Task(
    description=(
        f"1. Create a bullet-point plan for a summary on the topic: '{topic}'.\n"
        f"2. Write the summary based on your plan, keeping it around 200 words."
    ),
    expected_output=(
        "A final report containing two distinct sections:\n\n"
        "### Plan\n"
        "- A bulleted list outlining the main points of the summary.\n\n"
        "### Summary\n"
        "- A concise and well-structured summary of the topic."
    ),
    agent=planner_writer_agent,
)

# Create the crew
crew = Crew(
    agents=[planner_writer_agent],
    tasks=[high_level_task],
    process=Process.sequential,
)

# Execute the task asynchronously inside Colab's event loop
async def run_crew():
    if not llm:
        print("LLM is not initialized. Please verify your API key.")
        return
    print("## Running the planning and writing task with Gemini ##")
    result = await crew.kickoff_async()
    print("\n\n---\n## Task Result ##\n---")
    print(result)

await run_crew()