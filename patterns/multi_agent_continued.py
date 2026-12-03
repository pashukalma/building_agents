''' 
Multi-Agent Systems
AI-powered crew using the CrewAI framework to generate a blog post about AI trends.
''' 
!pip install -qU crewai langchain-google-genai

import os
import asyncio
import nest_asyncio
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from langchain_google_genai import ChatGoogleGenerativeAI
from google.colab import userdata

nest_asyncio.apply()

def setup_environment_local():
    """Loads env variables and securely retrieves the API key from Colab Secrets if not present."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        try:
            api_key = userdata.get("GOOGLE_API_KEY")
            os.environ["GOOGLE_API_KEY"] = api_key
        except Exception:
            pass
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not found in environment or Colab secrets.")

async def run_blog_crew_async():
    setup_environment_local()

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    researcher = Agent(
        role='Senior Research Analyst',
        goal='Find and summarize the latest trends in AI.',
        backstory="You are an experienced research analyst with a knack for identifying key trends and synthesizing information.",
        verbose=True,
        allow_delegation=False,
    )

    writer = Agent(
        role='Technical Content Writer',
        goal='Write a clear and engaging blog post based on research findings.',
        backstory="You are a skilled writer who can translate complex technical topics into accessible content.",
        verbose=True,
        allow_delegation=False,
    )

    research_task = Task(
        description="Research the top 3 emerging trends in Artificial Intelligence in 2024-2025. Focus on practical applications and potential impact.",
        expected_output="A detailed summary of the top 3 AI trends, including key points and sources.",
        agent=researcher,
    )

    writing_task = Task(
        description="Write a 500-word blog post based on the research findings. The post should be engaging and easy for a general audience to understand.",
        expected_output="A complete 500-word blog post about the latest AI trends.",
        agent=writer,
        context=[research_task],
    )

    blog_creation_crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, writing_task],
        process=Process.sequential,
        llm=llm,
        verbose=True
    )

    print("## Running the blog creation crew asynchronously with Gemini 2.5 Flash... ##")
    try:
        result = await blog_creation_crew.kickoff_async()
        print("\n \n")
        print("## Crew Final Output ##")
        print(result)
    except Exception as e:
        print(f"\nAn unexpected error occurred during async kickoff: {e}")

await run_blog_crew_async()