from dotenv import load_dotenv
import os
from groq import Groq

# Load .env
load_dotenv()

# Get API key
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Simple test
response = client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[
        {"role": "user", "content": "Say hello in one line"}
    ]
)

print(response.choices[0].message.content)