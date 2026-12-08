
# ask.py - Send a question to the local LLM using a system prompt

import os
import sys
import time
import requests

URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434") + "/api/chat"
MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# Read prompt file and user question
prompt_file, question = sys.argv[1], sys.argv[2]

with open(prompt_file, encoding="utf-8") as file:
    system_prompt = file.read()

# Start measuring response time
start = time.time()

# Send request to Ollama API
response = requests.post(URL, json={
    "model": MODEL,
    "messages": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ],
    "stream": False,
    "options": {"temperature": 0},
})

# Convert API response into Python dictionary
response.raise_for_status()
data = response.json()

# Print AI answer
print(data["message"]["content"])

# Print performance information
print(
    f"\n--- prompt: {prompt_file} "
    f"| tokens in: {data['prompt_eval_count']} "
    f"| tokens out: {data['eval_count']} "
    f"| {time.time() - start:.1f}s"
)
