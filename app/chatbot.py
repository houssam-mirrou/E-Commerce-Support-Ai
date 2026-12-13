"""Send a support conversation to the local OpenAI-compatible server."""
import argparse

import httpx

API_URL = "http://127.0.0.1:8000"
SYSTEM_MESSAGE = {
    "role": "system",
    "content": (
        "You are an e-commerce customer support assistant. "
        "Answer the customer's question clearly and helpfully."
    ),
}


def ask_model(messages, url=API_URL, max_tokens=512):
    response = httpx.post(
        url.rstrip("/") + "/v1/chat/completions",
        json={
            "model": "customer-support",
            "messages": [SYSTEM_MESSAGE, *messages],
            "temperature": 0,
            "max_tokens": max_tokens,
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--url", default=API_URL)
    args = parser.parse_args()
    print(ask_model([{"role": "user", "content": args.question}], url=args.url))
