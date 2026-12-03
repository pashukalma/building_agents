''' 
Automated Periodic Deep Research Loop
Automates the grounded deep research pipeline to run concurrently for a list of topics and demonstrates how to schedule it periodically.
''' 

import asyncio
from google import genai
from google.genai import types
from google.colab import userdata
import datetime

async def conduct_deep_research(client: genai.Client, topic: str) -> dict:
    """
    Performs a single grounded deep research execution for a given topic.
    Returns a dictionary with the report and extracted sources.
    """
    print(f"[Starting Research] {topic} at {datetime.datetime.now().strftime('%H:%M:%S')}")
    system_message = "You are a professional researcher preparing a structured, data-driven report. Focus on data-rich insights and use reliable sources."

    try:
        response = await asyncio.to_thread(
            client.models.generate_content,
            model='gemini-2.5-flash',
            contents=f"Research the following topic in depth: {topic}",
            config=types.GenerateContentConfig(
                system_instruction=system_message,
                tools=[{"google_search": {}}]
            )
        )

        # Extract report text
        report = response.text

        # Extract sources from grounding metadata
        sources = []
        metadata = response.candidates[0].grounding_metadata
        if metadata and hasattr(metadata, 'grounding_chunks'):
            for chunk in metadata.grounding_chunks:
                if hasattr(chunk, 'web') and chunk.web:
                    sources.append({
                        "title": chunk.web.title,
                        "url": chunk.web.uri
                    })

        return {
            "topic": topic,
            "report": report,
            "sources": sources,
            "status": "Success"
        }
    except Exception as e:
        return {
            "topic": topic,
            "report": f"Error generating report: {str(e)}",
            "sources": [],
            "status": "Failed"
        }

async def run_batch_research(topics: list):
    """Runs research concurrently for a batch of topics."""
    google_api_key = userdata.get('GOOGLE_API_KEY')
    client = genai.Client(api_key=google_api_key)

    tasks = [conduct_deep_research(client, topic) for topic in topics]
    results = await asyncio.gather(*tasks)

    print(f"\n--- BATCH COMPLETED ({len(results)} topics) ---")
    for result in results:
        print(f"\n{'='*20} Topic: {result['topic']} ({result['status']}) {'='*20}")
        print(result['report'][:500] + "... [Truncated for preview]" if len(result['report']) > 500 else result['report'])
        print(f"Sources utilized: {len(result['sources'])} unique web links.")
    return results

async def periodic_research_scheduler(topics: list, interval_seconds: int = 10, max_runs: int = 1):
    """
    Simulates a periodic scheduler (e.g. running daily/weekly).
    For demonstration purposes, we run it with a brief interval and a max_runs cap.
    """
    for iteration in range(max_runs):
        print(f"\n[Scheduler] Triggering periodic run #{iteration+1} at {datetime.datetime.now()}")
        await run_batch_research(topics)
        if iteration < max_runs - 1:
            print(f"[Scheduler] Sleeping for {interval_seconds} seconds until next periodic check...")
            await asyncio.sleep(interval_seconds)

# Test Execution 
research_topics = [
    "Latest innovations in Solid State Batteries for EVs",
    "The deployment of Agentic Workflows in software testing"
]

import nest_asyncio
nest_asyncio.apply()
# Simulates a scheduled run (1 execution of the batch list)
await periodic_research_scheduler(research_topics, interval_seconds=5, max_runs=1)