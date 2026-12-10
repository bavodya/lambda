import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError
from google.genai.types import HttpOptions, HttpRetryOptions
from httpx import TransportError

load_dotenv()

_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=HttpOptions(timeout=20_000, retry_options=HttpRetryOptions(attempts=1)),
)

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
MODEL_FAST = os.getenv("GEMINI_MODEL_FAST", "gemini-3.5-flash-lite")


def call_llm(prompt, fast=False, retries=3):
    model = MODEL_FAST if fast else MODEL
    if retries < 1:
        raise ValueError("Нужна хотя бы одна попытка запроса.")

    for attempt in range(retries):
        try:
            response = _client.models.generate_content(model=model, contents=prompt)
            return response.text
        except (APIError, TransportError) as error:
            if isinstance(error, APIError) and error.code not in {408, 429, 500, 502, 503, 504}:
                raise
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
