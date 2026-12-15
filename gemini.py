import os
from dotenv import load_dotenv
from google import genai

# Load GEMINI_API_KEY from .env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found! Check your .env file.")

# Connect to Google's API
client = genai.Client(api_key=api_key)

# Ask Gemini something
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="hi bro"
)

print("Gemini replied:", response.text)