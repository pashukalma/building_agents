''' 
Deep Research API
''' 
from google import genai
from google.genai import types
from google.colab import userdata

# Retrieve API key securely from Google Colab Secrets
try:
    google_api_key = userdata.get('GOOGLE_API_KEY')
    client = genai.Client(api_key=google_api_key)
except Exception as e:
    print(f"Error initializing Gemini Client: {e}")
    client = None

system_message = "You are a professional researcher preparing a structured, data-driven report. Focus on data-rich insights, use reliable sources, and include inline citations."
user_query = "Research the economic impact of semaglutide on global healthcare systems."

# Execute the grounded research call using Gemini
if client:
    print("## Running Grounded Deep Research with Gemini ##")
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=user_query,
        config=types.GenerateContentConfig(
            system_instruction=system_message,
            # Enable Google Search Grounding to simulate deep research
            tools=[{"google_search": {}}]
        )
    )

    final_report = response.text
    print("\n--- Final Grounded Report ---")
    print(final_report)
else:
    print("Please configure GOOGLE_API_KEY to run.")

# ACCESS GOOGLE SEARCH GROUNDING CITATIONS AND METADATA 
try:
    grounding_metadata = response.candidates[0].grounding_metadata

    if not grounding_metadata or not hasattr(grounding_metadata, 'grounding_chunks'):
        print("\nNo search grounding annotations found in the report.")
    else:
        print("\n" + "="*20 + " CITATIONS & SOURCES " + "="*20)
        # List all web sources used during the research
        for i, chunk in enumerate(grounding_metadata.grounding_chunks):
            if hasattr(chunk, 'web') and chunk.web:
                print(f"Source {i+1}:")
                print(f"  Title: {chunk.web.title}")
                print(f"  URL: {chunk.web.uri}")
                print("-" * 30)

        # Access grounded supporting metadata entries
        if hasattr(grounding_metadata, 'web_search_queries') and grounding_metadata.web_search_queries:
            print("\n--- INTERMEDIATE WEB SEARCH QUERIES ---")
            for query in grounding_metadata.web_search_queries:
                print(f" - Query Executed: '{query}'")
except NameError:
    print("Please run the previous research cell successfully first.")
except Exception as e:
    print(f"Could not parse grounding metadata: {e}")