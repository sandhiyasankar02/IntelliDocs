
import os
import requests
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("API key missing!")
    exit()

url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"

headers = {
    "Content-Type": "application/json",
    "x-goog-api-key": api_key
}

data = {
    "contents": [
        {
            "parts": [
                {
                    "text": "Explain machine learning in two sentences."
                }
            ]
        }
    ]
}

print("Connecting directly to Gemini API...", flush=True)

try:
    response = requests.post(
        url,
        headers=headers,
        json=data,
        timeout=(10, 60)
    )

    print("HTTP Status:", response.status_code)
    print("Response:", response.text)

except requests.exceptions.Timeout:
    print("ERROR: Gemini API request timed out.")

except requests.exceptions.ConnectionError as e:
    print("CONNECTION ERROR:", str(e))

except Exception as e:
    print("OTHER ERROR:", repr(e))
