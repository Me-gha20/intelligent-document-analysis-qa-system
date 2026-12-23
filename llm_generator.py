
import json
import urllib.request
import urllib.error


def generate_answer(query, context):

    prompt = f"""
You are a helpful assistant that answers questions
from provided documents.

Follow these rules carefully:

1. Use ONLY the information in DOCUMENT CONTEXT.
2. Read all the context before answering.
3. The context may contain information from different PDF documents.
4. Match the user's question with the relevant information.
5. Answer directly using the facts found in the context.
6. Do not say information is missing if the answer is clearly present.
7. Do not add outside knowledge or invent information.
8. If the answer is not present, say:
   The information is not available in the provided documents.
9. Keep the answer simple and concise.

DOCUMENT CONTEXT:
{context}

QUESTION:
{query}

Write the answer using the document context:

ANSWER:
"""

    data = {
        "model": "llama3.2:1b",
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    request = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(data).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        }
    )

    try:

        with urllib.request.urlopen(request) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

        return result["response"].strip()

    except urllib.error.URLError as error:

        return f"Error connecting to Ollama: {error}"
