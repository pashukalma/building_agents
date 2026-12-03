''' 
Prompting Code

Two step prompt chain that functions as a data processing pipeline. The initial stage parses unstructured text and extract specific information. The subsequent stage receives the extracted output and transforms into a structured data format
''' 
from google import genai
from google.colab import userdata
import json

# Retrieve API key securely from Google Colab Secrets
try:
    google_api_key = userdata.get('GOOGLE_API_KEY')
    client = genai.Client(api_key=google_api_key)
except Exception as e:
    print(f"Error initializing Gemini Client: {e}")
    client = None

if client:
    # Input text containing technical specs
    input_text = "The new laptop model features a 3.5 GHz octa-core processor, 16GB of RAM, and a 1TB NVMe SSD."

    # Step 1: Extract Information 
    prompt_extract = f"Extract the technical specifications from the following text:\n\n{input_text}"
    response_extract = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt_extract,
    )
    specifications = response_extract.text
    print(" Step 1: Extracted Specifications")
    print(specifications)

    # Step 2: Transform to JSON
    prompt_transform = f"Transform the following specifications into a raw JSON object with 'cpu', 'memory', and 'storage' as keys. Output ONLY the JSON block, do not include markdown formatting or backticks:\n\n{specifications}"
    response_transform = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt_transform,
    )

    print("\n Final JSON Output")
    print(response_transform.text)
else:
    print("Please set your GOOGLE_API_KEY in the Colab secrets tab to execute the Gemini model.")
