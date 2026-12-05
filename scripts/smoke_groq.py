import json
import os

from urllib.request import Request, urlopen
from urllib.error import HTTPError
from dotenv import load_dotenv

load_dotenv()

prompt = input("You: ")

payload = {
        "model": os.environ["GROQ_MODEL"],
        "messages": [{"role": "user", "content": prompt}],
        }

request = Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}",
            "Content-Type": "application/json",
            "User-Agent": "forge-agent/0.1.0",
            },
        )
try:
    with urlopen(request) as response:
        result = json.load(response)

except HTTPError as e:
    print("HTTP status:", e.code)
    print(e.code().decode())
    raise

print("LLM:", result["choices"][0]["message"]["content"])
